"""Camera input that always hands out the NEWEST frame.

OpenCV buffers frames from network streams. If you read slower than the camera sends,
you process old frames and latency grows by seconds. A reader thread that keeps only
the latest frame avoids that.

Sources: an IP Webcam URL (http://PHONE:8080/video), a webcam index ("0"),
a video file (looped, at its own frame rate) or an image file (repeated).
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

log = logging.getLogger("fogsight.camera")

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


class CameraReader(threading.Thread):
    def __init__(self, cam_id: str, source: str, clock: Callable[[], float] = time.time,
                 image_fps: float = 15.0):
        super().__init__(daemon=True, name=f"cam-{cam_id}")
        self.cam_id = cam_id
        self.source = str(source)
        self.clock = clock
        self.image_fps = image_fps
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ts = 0.0
        self._seq = 0
        self._stop = threading.Event()
        self.connected = False
        self._fps_count = 0
        self._fps_t0 = time.time()
        self.fps = 0.0

    # ---- public
    def latest(self) -> tuple[np.ndarray | None, float, int]:
        """(frame, capture timestamp, sequence number). seq changes when a new frame arrives."""
        with self._lock:
            return self._frame, self._ts, self._seq

    def stop(self) -> None:
        self._stop.set()

    # ---- thread
    def run(self) -> None:
        p = Path(self.source)
        if p.suffix.lower() in IMAGE_EXT and p.exists():
            self._run_image(p)
        else:
            self._run_capture()

    def _store(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame = frame
            self._ts = self.clock()
            self._seq += 1
        self._fps_count += 1
        el = time.time() - self._fps_t0
        if el >= 2.0:
            self.fps = self._fps_count / el
            self._fps_count, self._fps_t0 = 0, time.time()

    def _run_image(self, p: Path) -> None:
        img = cv2.imread(str(p))
        if img is None:
            log.error("%s: cannot read image %s", self.cam_id, p)
            return
        self.connected = True
        while not self._stop.is_set():
            self._store(img)
            self._stop.wait(1.0 / self.image_fps)

    def _run_capture(self) -> None:
        src: int | str = int(self.source) if self.source.isdigit() else self.source
        is_file = isinstance(src, str) and Path(src).exists()
        cap = None
        warned = False
        while not self._stop.is_set():
            if cap is None or not cap.isOpened():
                cap = cv2.VideoCapture(src)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if not cap.isOpened():
                    if not warned:
                        log.warning("%s: cannot open %s, retrying every 2 s", self.cam_id, self.source)
                        warned = True
                    self.connected = False
                    self._stop.wait(2.0)
                    cap = None
                    continue
                log.info("%s: stream open (%s)", self.cam_id, self.source)
                warned = False
                file_fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
            ok, frame = cap.read()
            if not ok:
                if is_file:  # loop the video
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                log.warning("%s: stream lost, reconnecting", self.cam_id)
                self.connected = False
                cap.release()
                cap = None
                self._stop.wait(1.0)
                continue
            self.connected = True
            self._store(frame)
            if is_file:
                self._stop.wait(1.0 / file_fps)
        if cap is not None:
            cap.release()
