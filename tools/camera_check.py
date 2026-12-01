"""Check that a phone camera stream works before you plug it into the system.

    python tools/camera_check.py --camera A1            # URL from config/floorplan.yaml
    python tools/camera_check.py --url http://192.168.1.21:8080/video --show
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fogsight.camera import CameraReader  # noqa: E402
from fogsight.common import cameras, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--camera", help="camera id from the config")
    ap.add_argument("--url", help="stream URL, file or webcam index")
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    if not (a.camera or a.url):
        ap.error("give --camera or --url")
    url = a.url or cameras(load_config(a.config))[a.camera]["url"]
    print(f"checking {url}")

    if url.startswith("http"):
        try:
            with urllib.request.urlopen(url, timeout=4) as r:
                print(f"  HTTP {r.status}, content type: {r.headers.get('Content-Type')}")
        except urllib.error.URLError as e:
            print(f"  NOT REACHABLE: {e.reason}")
            print("  - is the phone on the SAME Wi-Fi as this laptop?")
            print("  - is IP Webcam started (tap 'Start server')? Is the phone screen allowed to sleep?")
            print("  - does the URL end with /video ? Open it in this laptop's browser to test.")
            sys.exit(1)

    r = CameraReader("check", url)
    r.start()
    t0 = time.time()
    first = None
    seq0 = 0
    while time.time() - t0 < a.seconds:
        frame, _, seq = r.latest()
        if frame is not None and first is None:
            first = time.time() - t0
            seq0 = seq
            print(f"  first frame after {first * 1000:.0f} ms, size {frame.shape[1]}x{frame.shape[0]}")
        if a.show and frame is not None:
            cv2.imshow("camera check (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        time.sleep(0.01)
    frame, _, seq = r.latest()
    r.stop()
    if first is None:
        print("  NO FRAMES. OpenCV could not decode the stream.")
        sys.exit(1)
    fps = (seq - seq0) / max(time.time() - t0 - first, 1e-3)
    print(f"  {fps:.1f} frames/s received")
    if fps < 8:
        print("  low frame rate: lower the resolution in IP Webcam (640x480) or move closer to the router")
    print("OK")


if __name__ == "__main__":
    main()
