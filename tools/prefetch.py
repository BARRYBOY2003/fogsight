"""Run ONCE per laptop while you still have internet: downloads the YOLO weights,
then measures how fast this laptop runs the detector (tells you the frame rate to expect).

    python tools/prefetch.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fogsight.common import load_config  # noqa: E402


def main():
    s = load_config()["settings"]
    from ultralytics import YOLO
    import ultralytics
    model = YOLO(s["model"])  # downloads the weights on first use
    img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    kw = {"classes": [0], "imgsz": s["imgsz"], "verbose": False}
    if s["device"] is not None:
        kw["device"] = s["device"]
    model.predict(img, **kw)  # warm-up
    n, t0 = 20, time.perf_counter()
    for _ in range(n):
        r = model.predict(img, **kw)[0]
    ms = (time.perf_counter() - t0) / n * 1000
    import torch
    dev = "GPU (" + torch.cuda.get_device_name(0) + ")" if torch.cuda.is_available() else "CPU"
    print(f"\n{s['model']} ready on {dev}: {ms:.0f} ms per frame at imgsz {s['imgsz']}"
          f" -> about {1000 / ms:.0f} detections/s for the whole node; found {len(r.boxes)} people in the test image")
    cams = 2
    print(f"with {cams} cameras per node expect about {1000 / ms / cams:.0f} det/s per camera"
          + ("  (OK)" if 1000 / ms / cams >= 8 else "  -> lower imgsz to 480 or detect_fps in config"))


if __name__ == "__main__":
    main()
