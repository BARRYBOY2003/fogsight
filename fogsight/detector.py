"""Person detection (YOLO) and helmet-marker detection (ArUco)."""
from __future__ import annotations

import cv2
import numpy as np


class PersonDetector:
    """YOLO, person class only. Returns boxes as (x1, y1, x2, y2, conf) in pixels."""

    def __init__(self, model: str = "yolov8n.pt", conf: float = 0.4, imgsz: int = 640,
                 device=None):
        from ultralytics import YOLO  # imported here so other tools start fast
        self.model = YOLO(model)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device

    def __call__(self, frame: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        kw = {"classes": [0], "conf": self.conf, "imgsz": self.imgsz, "verbose": False}
        if self.device is not None:
            kw["device"] = self.device
        r = self.model.predict(frame, **kw)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        return [(float(a), float(b), float(c), float(d), float(s))
                for (a, b, c, d), s in zip(xyxy, conf)]


class MarkerDetector:
    """Finds ArUco markers. Returns [(marker_id, cx, cy)] in pixels."""

    def __init__(self, dictionary: str = "DICT_4X4_50"):
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
        self.det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())

    def __call__(self, frame: np.ndarray) -> list[tuple[int, float, float]]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        if ids is None:
            return []
        out = []
        for c, i in zip(corners, ids.flatten()):
            cx, cy = c.reshape(-1, 2).mean(axis=0)
            out.append((int(i), float(cx), float(cy)))
        return out


def marker_owner(boxes, mx: float, my: float) -> int | None:
    """Index of the smallest person box that contains the marker centre (the wearer)."""
    best, best_area = None, None
    for i, (x1, y1, x2, y2, _) in enumerate(boxes):
        if x1 <= mx <= x2 and y1 <= my <= y2:
            area = (x2 - x1) * (y2 - y1)
            if best_area is None or area < best_area:
                best, best_area = i, area
    return best
