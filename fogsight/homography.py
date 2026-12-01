"""Pixel <-> floor mapping for one camera (a plane-to-plane homography).

The floor is flat, so 4+ known points (pixel position + measured floor position)
are enough to map any floor pixel to metres. We map the person's FEET
(bottom-centre of the bounding box), because the feet are on the floor plane.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .common import CALIBRATION_DIR


def compute(image_pts: list[tuple[float, float]], floor_pts: list[tuple[float, float]]
            ) -> tuple[np.ndarray, float]:
    """Return (H, rmse_m). Uses RANSAC when more than 4 points are given."""
    if len(image_pts) != len(floor_pts) or len(image_pts) < 4:
        raise ValueError("need at least 4 matching image/floor points")
    src = np.asarray(image_pts, dtype=np.float64)
    dst = np.asarray(floor_pts, dtype=np.float64)
    if len(src) > 4:
        H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 0.15)
    else:
        H, _ = cv2.findHomography(src, dst, 0)
    if H is None:
        raise ValueError("homography failed: are 3 of the points on one line?")
    proj = apply(H, src)
    rmse = float(np.sqrt(np.mean(np.sum((proj - dst) ** 2, axis=1))))
    return H, rmse


def apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Map Nx2 pixel points to Nx2 floor points."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


class CameraCalibration:
    def __init__(self, camera: str, H: np.ndarray, image_size: tuple[int, int], rmse_m: float):
        self.camera = camera
        self.H = H
        self.image_size = image_size  # (width, height) the calibration was made at
        self.rmse_m = rmse_m

    def to_floor(self, pts: np.ndarray, frame_size: tuple[int, int]) -> np.ndarray:
        """Pixel points from a frame of `frame_size` (w, h) -> floor metres.

        If the stream resolution changed since calibration, pixels are rescaled first.
        """
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return pts
        cw, ch = self.image_size
        fw, fh = frame_size
        if (fw, fh) != (cw, ch):
            pts = pts * np.array([cw / fw, ch / fh])
        return apply(self.H, pts)

    # ---- files: config/calibration/<camera>.json
    @staticmethod
    def path(camera: str) -> Path:
        return CALIBRATION_DIR / f"{camera}.json"

    @classmethod
    def load(cls, camera: str) -> "CameraCalibration | None":
        p = cls.path(camera)
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        return cls(camera, np.array(d["H"], dtype=np.float64), tuple(d["image_size"]), d["rmse_m"])

    @classmethod
    def save(cls, camera: str, H: np.ndarray, image_size: tuple[int, int], rmse_m: float,
             image_pts, floor_pts) -> Path:
        CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
        p = cls.path(camera)
        p.write_text(json.dumps({
            "camera": camera,
            "H": np.asarray(H).tolist(),
            "image_size": list(image_size),
            "rmse_m": rmse_m,
            "image_points": [list(map(float, q)) for q in image_pts],
            "floor_points": [list(map(float, q)) for q in floor_pts],
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, indent=2), encoding="utf-8")
        return p
