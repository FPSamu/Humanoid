"""
Sirve la webcam local por HTTP para que el robot la use como fuente de
cámara remota (RemoteHTTPSource en script.py) — útil para probar la
hipótesis de "cámara externa, nivelada" sin tener todavía una cámara
física montada al pecho del robot.

Correr ESTO EN LA MAC (o cualquier máquina con la cámara que quieras
usar), no en el robot:
    python3 camera_server.py --camera 0 --port 8765

Luego, en el robot:
    python3 script.py --backend robot --camera-backend http \
        --camera-url http://<IP-DE-ESTA-MAQUINA>:8765/frame.jpg --iface eth0
"""
import argparse

import cv2
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

cap = None


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        success, frame = cap.read()
        if not success:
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


def main():
    global cap
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default="0", help="Índice de cámara para cv2.VideoCapture")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    cap = cv2.VideoCapture(int(args.camera))
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la cámara {args.camera}")

    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"Sirviendo frames en http://0.0.0.0:{args.port}/frame.jpg (Ctrl+C para detener)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()


if __name__ == "__main__":
    main()
