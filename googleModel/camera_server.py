"""
Sirve la webcam local por HTTP para que el robot la use como fuente de
cámara remota (RemoteHTTPSource en script.py) — útil para probar la
hipótesis de "cámara externa, nivelada" sin tener todavía una cámara
física montada al pecho del robot. También abre una ventana con la vista
en vivo, para ver en tiempo real lo mismo que le está llegando al robot.

Correr ESTO EN LA MAC (o cualquier máquina con la cámara que quieras
usar), no en el robot:
    python3 camera_server.py --camera 0 --port 8765

Luego, en el robot:
    python3 script.py --backend robot --camera-backend http \
        --camera-url http://<IP-DE-ESTA-MAQUINA>:8765/frame.jpg --iface eth0
"""
import argparse
import threading

import cv2
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

lock = threading.Lock()
latest_frame = None


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        with lock:
            frame = latest_frame
        if frame is None:
            self.send_response(503)
            self.end_headers()
            return
        ok, buf = cv2.imencode(".jpg", frame)
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(buf)))
        self.end_headers()
        self.wfile.write(buf.tobytes())

    def log_message(self, format, *args):
        pass  # silenciar un log por cada pedido, el robot pide varias veces por segundo


def capturar(cap, mostrar_preview):
    global latest_frame
    while True:
        success, frame = cap.read()
        if not success:
            continue
        with lock:
            latest_frame = frame
        if mostrar_preview:
            cv2.imshow("Camara (lo que ve el robot)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default="0", help="Índice de cámara para cv2.VideoCapture")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-preview", action="store_true",
                         help="No abrir la ventana de vista previa, solo servir por HTTP.")
    args = parser.parse_args()

    cap = cv2.VideoCapture(int(args.camera))
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la cámara {args.camera}")

    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    hilo_servidor = threading.Thread(target=server.serve_forever, daemon=True)
    hilo_servidor.start()
    print(f"Sirviendo frames en http://0.0.0.0:{args.port}/frame.jpg (Ctrl+C para detener)")
    if not args.no_preview:
        print("Ventana de vista previa abierta — presiona 'q' en ella para cerrarla (el servidor sigue corriendo).")

    try:
        # cv2.imshow tiene que correr en el hilo principal en macOS, por eso
        # el servidor HTTP va en un hilo aparte y la captura+preview aquí.
        capturar(cap, mostrar_preview=not args.no_preview)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
