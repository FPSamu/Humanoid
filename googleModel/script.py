import argparse
import math
import os
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Confirmado con hardware real 2026-10-19: el backend MKLDNN/oneDNN de esta
# wheel genérica de torch (aarch64, no la build de NVIDIA para esta JetPack)
# produce un segfault directo en _conv_forward al correr YOLO en la Jetson
# Orin NX — reproducido incluso con una inferencia aislada, sin nada de
# unitree_sdk2py/DDS en el proceso. Desactivarlo lo arregla por completo.
torch.backends.mkldnn.enabled = False

# Ruta absoluta al propio script, no al directorio de trabajo actual — así
# "yolov8s-pose.pt" se encuentra sin importar desde dónde se invoque esto
# (systemd, cron, una terminal parada en ~, etc.). Si falta el archivo acá,
# ultralytics intenta descargarlo de GitHub — y el robot no tiene internet.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "yolov8s-pose.pt")

# --- VARIABLES DE DISTANCIA (Adelante/Atras) ---
UMBRAL_2M = 0.16
MARGEN_DISTANCIA = 0.04

# --- VARIABLES DE ROTACIÓN (Izquierda/Derecha) ---
# 0.10 significa que hay un 10% de tolerancia hacia la izquierda y
# 10% hacia la derecha donde el robot considerará que estás "CENTRADO".
MARGEN_CENTRO = 0.10

# --- VELOCIDADES DE COMANDO ---
VX_ADELANTE = 0.4    # m/s
VX_ATRAS = 0.15      # m/s, más lento hacia atrás: el robot no ve lo que tiene detrás
VYAW_GIRO = 0.35      # rad/s
# Signo CONFIRMADO con hardware real 2026-11-05: la convención asumida
# (+yaw = izquierda) estaba al revés — el robot giraba hacia el lado
# contrario al que debía. Los signos de abajo (en la lógica de rotación)
# ya están invertidos para compensarlo.

# --- LÍMITES DE ACELERACIÓN (sección 05 del documento de arquitectura) ---
DVX_MAX_ACCEL = 0.3      # m/s^2 — subido de 0.15: con eso llegar a VX_ADELANTE
                         # tardaba casi un segundo completo, se sentía lento
DVYAW_MAX_ACCEL = 0.3    # rad/s^2, valor de arranque, ajustar en pruebas

# --- WATCHDOG: si no se ve a la persona, parar sin importar el último comando ---
TIEMPO_SIN_PERSONA_PARA_PARAR = 0.4  # segundos


class DryRunBackend:
    """Backend de desarrollo: no mueve nada, solo imprime el comando. Default en el Mac."""

    def move(self, vx, vy, vyaw):
        print(f"[DRYRUN] Move(vx={vx:+.2f}, vy={vy:+.2f}, vyaw={vyaw:+.2f})")

    def close(self):
        print("[DRYRUN] Move(0, 0, 0) + Damp()")


class UnitreeBackend:
    """
    Backend real: manda comandos al G1 vía LocoClient. Solo tiene sentido
    corriendo en el propio computador de a bordo del robot — no hay forma
    de mandar esto por red desde otra máquina. Asume que ChannelFactoryInitialize
    ya se llamó (una sola vez por proceso, en main()) antes de construir esto.
    """

    def __init__(self):
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

        self.client = LocoClient()
        self.client.SetTimeout(10.0)
        self.client.Init()
        # Confirmado 2026-09-28 contra el SDK real en la PC2
        # (unitree_sdk2_python/example/g1/high_level/g1_loco_client_example.py):
        # Move(vx, vy, vyaw) llama a SetVelocity(..., duration=1.0) por
        # default. Cada comando solo es válido 1s salvo continous_move=True,
        # que dejamos en False a propósito — así, si este proceso se cuelga
        # sin llegar a close(), el robot se detiene solo al segundo
        # siguiente en vez de seguir indefinidamente con el último comando.

        # Secuencia de arranque del FSM — CONFIRMADA con hardware real
        # 2026-11-05: sin esto, LocoClient acepta los comandos (código 0,
        # sin error) pero el robot no se mueve. Hay que subir el FSM a mano,
        # paso por paso, antes de que Move() tenga efecto físico:
        #   1 (Damp) -> 4 (Lock Stand, el robot se para solo, es una
        #   maniobra física real, toma varios segundos) -> 200 (modo de
        #   locomoción, recién aquí responde Move()). Probado desde Zero
        #   Torque Mode (arranque normal del robot, FSM 0) — NO probar desde
        #   Debug Mode (brazos a 90°, L2+R2 en el control): en ese modo el
        #   servicio de locomoción está apagado y toda llamada falla a nivel
        #   de transporte (framework_error ~3102), no es un problema del FSM.
        self.client.SetFsmId(1)
        time.sleep(2)
        self.client.SetFsmId(4)
        time.sleep(8)
        self.client.SetFsmId(200)
        time.sleep(2)

    def move(self, vx, vy, vyaw):
        self.client.Move(vx, vy, vyaw)

    def close(self):
        self.client.StopMove()
        try:
            self.client.Damp()
        except Exception:
            pass


def rate_limit(objetivo, actual, max_delta):
    delta = max(-max_delta, min(max_delta, objetivo - actual))
    return actual + delta


class WebcamSource:
    """Cualquier cámara V4L2/UVC genérica. Default en el Mac."""

    def __init__(self, camera):
        # Acepta índice numérico ("0") o ruta de dispositivo ("/dev/video4").
        # Con varios nodos /dev/video* del mismo sensor (típico en la D435i:
        # color, profundidad e infrarrojo exponen cada uno el suyo), el
        # índice entero de OpenCV no coincide con el número real del
        # dispositivo — de hecho para cámaras tipo RealSense, OpenCV lo
        # interpreta con un backend especial ("obsensor") en vez de abrir
        # /dev/videoN tal cual. Pasar la ruta evita esa ambigüedad.
        try:
            camera = int(camera)
        except ValueError:
            pass
        self.cap = cv2.VideoCapture(camera)

    def read(self):
        return self.cap.read()

    def release(self):
        self.cap.release()


class RealSenseSource:
    """
    Stream de color de la D435i vía pyrealsense2. Usar esto en vez de
    WebcamSource en el robot — con un índice de /dev/video* genérico no hay
    garantía de agarrar el nodo RGB correcto (la D435i expone varios: color,
    profundidad, IR). No usa el canal de profundidad todavía: la distancia
    sigue viniendo del ancho de hombros, no de esta cámara.
    """

    def __init__(self, width=640, height=480, fps=30):
        import pyrealsense2 as rs

        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.pipeline.start(config)

    def read(self):
        frames = self.pipeline.wait_for_frames()
        color = frames.get_color_frame()
        if not color:
            return False, None
        return True, np.asanyarray(color.get_data())

    def release(self):
        self.pipeline.stop()


class VideoHubSource:
    """
    Frames de color vía el servicio "videohub" del propio robot (DDS/RPC) —
    confirmado con hardware real 2026-10-07. NO usar WebcamSource con un
    /dev/video* de la D435i: ese dispositivo está permanentemente ocupado
    por /unitree/module/video_hub_pc4/videohub_pc4, un servicio de fábrica
    que arranca solo y nunca lo suelta. Este es el camino correcto, y no
    toca el dispositivo crudo en absoluto.

    GetImageSample() es un poll por RPC (pedir-y-recibir), no una
    suscripción a stream continuo — se llama una vez por fotograma, igual
    que cap.read() en las otras fuentes. Devuelve JPEG como lista de
    enteros (no bytes), de ahí el np.asarray antes de cv2.imdecode.

    Asume que ChannelFactoryInitialize ya se llamó en main().
    """

    def __init__(self, timeout=3.0):
        from unitree_sdk2py.go2.video.video_client import VideoClient

        self.client = VideoClient()
        self.client.SetTimeout(timeout)
        self.client.Init()

    def read(self):
        code, data = self.client.GetImageSample()
        if code != 0 or not data:
            return False, None
        arr = np.asarray(data, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame is not None, frame

    def release(self):
        pass


class RemoteHTTPSource:
    """
    Frames de una cámara servida por HTTP desde otra máquina (ver
    camera_server.py) — para probar la hipótesis de una cámara externa
    nivelada (en vez de la D435i, inclinada hacia abajo sin DOF de cuello)
    sin tener todavía una cámara física montada al pecho del robot. Mismo
    patrón de "pedir y recibir" por pull que VideoHubSource, pero por HTTP
    en vez de DDS.
    """

    def __init__(self, url, timeout=2.0):
        self.url = url
        self.timeout = timeout

    def read(self):
        import urllib.request

        try:
            with urllib.request.urlopen(self.url, timeout=self.timeout) as resp:
                data = resp.read()
        except Exception:
            return False, None
        arr = np.frombuffer(data, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame is not None, frame

    def release(self):
        pass


def anotar_frame(frame, results, estado_distancia, estado_giro):
    annotated = results[0].plot()
    cv2.putText(annotated, f"Distancia: {estado_distancia}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(annotated, f"Rotacion: {estado_giro}", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
    return annotated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backend", choices=["dryrun", "robot"], default="dryrun",
        help="dryrun (default): solo imprime. robot: manda comandos reales al "
             "G1 — usar solo corriendo en el propio robot.",
    )
    parser.add_argument(
        "--iface", default=None,
        help="Interfaz de red DDS del robot (requerido con --backend robot). Ej: eth0",
    )
    parser.add_argument("--camera", default="0",
                         help="Índice ('0') o ruta de dispositivo ('/dev/video4') — "
                              "solo con --camera-backend webcam. En Linux con varios "
                              "/dev/video* del mismo sensor, usar la ruta es más confiable.")
    parser.add_argument(
        "--camera-backend", choices=["webcam", "realsense", "videohub", "http"], default="webcam",
        help="webcam (default): cv2.VideoCapture por índice, para probar en el Mac. "
             "realsense: D435i vía pyrealsense2 (sin confirmar en este robot). "
             "videohub: vía el servicio DDS del propio robot — la forma que "
             "sí funciona en la PC2, confirmada con hardware real. "
             "http: cámara remota servida por camera_server.py (ej. la webcam "
             "del Mac), para probar con una cámara externa nivelada sin tener "
             "una física montada al robot todavía — requiere --camera-url.",
    )
    parser.add_argument(
        "--camera-url", default=None,
        help="URL de la cámara remota (solo con --camera-backend http). "
             "Ej: http://192.168.123.162:8765/frame.jpg",
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="No abrir ventana de video (para correr por ssh sin pantalla).",
    )
    parser.add_argument(
        "--save-frames", default=None,
        help="Directorio donde guardar capturas anotadas (cajas de YOLO + "
             "estado) cada ~0.5s, para ver qué ve el robot cuando no hay "
             "pantalla disponible (ej. corriendo por ssh). Ej: recordings/debug",
    )
    args = parser.parse_args()

    needs_dds = args.backend == "robot" or args.camera_backend == "videohub"
    if needs_dds and not args.iface:
        parser.error("--backend robot y --camera-backend videohub necesitan "
                     "--iface (la interfaz de red del robot)")

    if needs_dds:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        # Una sola vez por proceso — tanto UnitreeBackend como VideoHubSource
        # asumen que ya se llamó esto antes de construirse.
        ChannelFactoryInitialize(0, args.iface)

    backend = UnitreeBackend() if args.backend == "robot" else DryRunBackend()

    model = YOLO(MODEL_PATH)
    if args.camera_backend == "videohub":
        cap = VideoHubSource()
    elif args.camera_backend == "realsense":
        cap = RealSenseSource()
    elif args.camera_backend == "http":
        if not args.camera_url:
            parser.error("--camera-backend http necesita --camera-url")
        cap = RemoteHTTPSource(args.camera_url)
    else:
        cap = WebcamSource(args.camera)

    vx_actual, vyaw_actual = 0.0, 0.0
    tiempo_anterior = time.time()
    tiempo_ultima_deteccion = time.time()
    tiempo_ultimo_guardado = 0.0
    if args.save_frames:
        os.makedirs(args.save_frames, exist_ok=True)

    try:
        while True:
            success, frame = cap.read()
            if not success:
                print("No se pudo leer un frame de la cámara — deteniendo. "
                      "Si usas --camera-backend http, revisa que camera_server.py "
                      "siga corriendo y que la IP/puerto en --camera-url sean correctos.")
                break

            frame = cv2.flip(frame, 1)
            results = model(frame, verbose=False)

            vx_objetivo, vyaw_objetivo = 0.0, 0.0
            estado_distancia = "Buscando persona..."
            estado_giro = "ESPERANDO"
            persona_visible = False

            if results[0].keypoints is not None and len(results[0].keypoints.xyn) > 0:
                kpts = results[0].keypoints.xyn[0]

                if len(kpts) > 6:
                    x_izq, y_izq = float(kpts[5][0]), float(kpts[5][1])
                    x_der, y_der = float(kpts[6][0]), float(kpts[6][1])

                    if x_izq > 0 and x_der > 0:
                        persona_visible = True

                        # 1. LÓGICA DE DISTANCIA
                        ancho_hombros = math.sqrt((x_izq - x_der) ** 2 + (y_izq - y_der) ** 2)

                        if ancho_hombros < (UMBRAL_2M - MARGEN_DISTANCIA):
                            estado_distancia = "CAMINANDO HACIA ADELANTE"
                            vx_objetivo = VX_ADELANTE
                        elif ancho_hombros > (UMBRAL_2M + MARGEN_DISTANCIA):
                            estado_distancia = "CAMINANDO HACIA ATRAS"
                            vx_objetivo = -VX_ATRAS
                        else:
                            estado_distancia = "IDLE (Distancia)"

                        # 2. LÓGICA DE ROTACIÓN (punto medio entre los hombros)
                        centro_persona_x = (x_izq + x_der) / 2.0

                        if centro_persona_x < (0.5 - MARGEN_CENTRO):
                            estado_giro = "GIRANDO A LA IZQUIERDA"
                            vyaw_objetivo = -VYAW_GIRO
                        elif centro_persona_x > (0.5 + MARGEN_CENTRO):
                            estado_giro = "GIRANDO A LA DERECHA"
                            vyaw_objetivo = VYAW_GIRO
                        else:
                            estado_giro = "CENTRADO"

            if persona_visible:
                tiempo_ultima_deteccion = time.time()
            elif time.time() - tiempo_ultima_deteccion >= TIEMPO_SIN_PERSONA_PARA_PARAR:
                vx_objetivo, vyaw_objetivo = 0.0, 0.0

            ahora = time.time()
            dt = max(ahora - tiempo_anterior, 1e-3)
            tiempo_anterior = ahora
            vx_actual = rate_limit(vx_objetivo, vx_actual, DVX_MAX_ACCEL * dt)
            vyaw_actual = rate_limit(vyaw_objetivo, vyaw_actual, DVYAW_MAX_ACCEL * dt)

            backend.move(vx_actual, 0.0, vyaw_actual)
            print(f"Motor Avance: {estado_distancia} | Motor Giro: {estado_giro} "
                  f"| vx={vx_actual:+.2f} vyaw={vyaw_actual:+.2f}")

            if args.save_frames and (ahora - tiempo_ultimo_guardado) >= 0.5:
                ruta = os.path.join(args.save_frames, f"frame_{int(ahora * 1000)}.jpg")
                cv2.imwrite(ruta, anotar_frame(frame, results, estado_distancia, estado_giro))
                tiempo_ultimo_guardado = ahora

            if not args.no_display:
                cv2.imshow("Robot Tracking", anotar_frame(frame, results, estado_distancia, estado_giro))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        backend.close()
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
