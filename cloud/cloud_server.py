"""Cloud baseline server: the SAME detector, but behind the internet.
Run it on a cloud VM (or, to test the setup first, on any laptop):

    pip install ultralytics aiohttp opencv-python-headless
    python cloud/cloud_server.py --port 8000

The client (tools/cloud_client.py) uploads every camera frame as JPEG, which is
exactly what a cloud-only design has to do.
"""
from __future__ import annotations

import argparse
import asyncio
import time

import cv2
import numpy as np
from aiohttp import web


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.model)
    lock = asyncio.Lock()

    def detect(img):
        r = model.predict(img, classes=[0], imgsz=a.imgsz, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        return [[*map(float, b), float(c)] for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]

    async def handle(request):
        t_recv = time.time()
        data = await request.read()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise web.HTTPBadRequest(text="not a JPEG")
        async with lock:
            t0 = time.perf_counter()
            boxes = await asyncio.get_running_loop().run_in_executor(None, detect, img)
            infer_ms = (time.perf_counter() - t0) * 1000
        return web.json_response({"boxes": boxes, "infer_ms": round(infer_ms, 1),
                                  "server_ms": round((time.time() - t_recv) * 1000, 1)})

    app = web.Application(client_max_size=10 * 1024 * 1024)
    app.router.add_post("/detect", handle)
    app.router.add_get("/health", lambda r: web.json_response({"ok": True}))
    print(f"cloud detector on :{a.port}  POST /detect (JPEG body)")
    web.run_app(app, host="0.0.0.0", port=a.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
