"""A fake phone camera: serves a video file, image or webcam as an MJPEG stream,
the same format as the IP Webcam app. Lets a teammate without a spare phone,
or a laptop at home, run the real zone node on recorded footage.

    python tools/fake_camera.py --source recordings/room1.mp4 --port 8081
    -> use  http://<this-pc>:8081/video  as the camera URL in config/floorplan.yaml
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import cv2
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fogsight.camera import CameraReader  # noqa: E402

BOUNDARY = "fogsightframe"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video file, image file, or webcam index (0)")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--width", type=int, default=0, help="resize to this width (0 = keep)")
    ap.add_argument("--quality", type=int, default=80, help="JPEG quality")
    a = ap.parse_args()

    reader = CameraReader("fake", a.source, image_fps=a.fps)
    reader.start()

    def encode(frame):
        if a.width and frame.shape[1] != a.width:
            h = int(frame.shape[0] * a.width / frame.shape[1])
            frame = cv2.resize(frame, (a.width, h))
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
        return buf.tobytes() if ok else None

    async def video(request):
        resp = web.StreamResponse(headers={
            "Content-Type": f"multipart/x-mixed-replace;boundary={BOUNDARY}",
            "Cache-Control": "no-cache"})
        await resp.prepare(request)
        last = -1
        try:
            while True:
                frame, _, seq = reader.latest()
                if frame is None or seq == last:
                    await asyncio.sleep(0.005)
                    continue
                last = seq
                jpg = encode(frame)
                if jpg is None:
                    continue
                await resp.write(
                    f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n".encode()
                    + jpg + b"\r\n")
                await asyncio.sleep(1.0 / a.fps)
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        return resp

    async def shot(request):
        frame, _, _ = reader.latest()
        if frame is None:
            raise web.HTTPServiceUnavailable(text="no frame yet")
        return web.Response(body=encode(frame), content_type="image/jpeg")

    app = web.Application()
    app.router.add_get("/video", video)
    app.router.add_get("/shot.jpg", shot)
    print(f"fake camera on http://0.0.0.0:{a.port}/video  (snapshot: /shot.jpg)")
    web.run_app(app, host="0.0.0.0", port=a.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
