"""Fog zone node: phone cameras -> people detected -> floor positions -> MQTT.

Run one per zone, on the laptop that serves that zone:
    python -m fogsight.zone_node --node node-a
    python -m fogsight.zone_node --node node-a --show                  # with video windows
    python -m fogsight.zone_node --node node-a --source A1=test.mp4    # a file instead of a phone
    python -m fogsight.zone_node --node node-a --preview runs/preview   # frames for the control room

Only small JSON messages leave this machine. The video never does.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import threading
import time
from collections import deque

import cv2
import numpy as np

from .camera import CameraReader
from .common import (ClockSync, Topics, cameras, load_config, make_client, node_zone,
                     on_connect_do, publish_json, setup_logging, start_client, zone_cameras)
from .detector import MarkerDetector, PersonDetector, marker_owner
from .homography import CameraCalibration

try:
    import psutil
except ImportError:  # CPU load is optional
    psutil = None


class ZoneNode:
    def __init__(self, cfg: dict, node: str, show: bool = False,
                 sources: dict[str, str] | None = None, log=None, preview: str | None = None):
        self.cfg, self.node, self.show, self.log = cfg, node, show, log
        self.preview = preview            # folder for annotated JPEGs (demo control room only)
        self._preview_t: dict[str, float] = {}
        if preview:
            os.makedirs(preview, exist_ok=True)
        self.s = cfg["settings"]
        self.zone = node_zone(cfg, node)
        self.allcams = cameras(cfg)
        self.sources = sources or {}
        self.client = make_client(f"zone-{node}", will=(Topics.node_status(node),
                                                         {"node": node, "status": "offline"}))
        self.clock = ClockSync(self.client, node)
        self.lock = threading.Lock()
        self.readers: dict[str, CameraReader] = {}
        self.covering: dict[str, str] = {}       # camera -> node we are covering for
        self.calib: dict[str, CameraCalibration | None] = {}
        self.last_seq: dict[str, int] = {}
        self.last_run: dict[str, float] = {}
        self.infer_ms: dict[str, deque] = {}
        self.processed: dict[str, int] = {}
        self.rate: dict[str, float] = {}
        self._rate_t0 = time.time()
        self._warned: dict[str, float] = {}
        self._stop = threading.Event()

        self.log.info("loading detector %s ...", self.s["model"])
        self.detector = PersonDetector(self.s["model"], self.s["conf"], self.s["imgsz"],
                                       self.s["device"])
        self.marker_to_helmet = {int(h["aruco_id"]): hid for hid, h in cfg["helmets"].items()
                                 if h and "aruco_id" in h}
        self.markers = (MarkerDetector(self.s["aruco_dict"])
                        if self.s["use_aruco"] and self.marker_to_helmet else None)

    # ------------------------------------------------------------------ MQTT
    def _on_connect(self) -> None:
        self.client.subscribe(Topics.node_assign(self.node), qos=1)
        self.clock.subscribe()
        publish_json(self.client, Topics.node_status(self.node),
                     {"node": self.node, "status": "online"}, qos=1, retain=True)

    def _on_assign(self, client, userdata, msg) -> None:
        try:
            d = json.loads(msg.payload)
        except ValueError:
            return
        for cam in d.get("take", []):
            if cam not in self.readers and cam in self.allcams:
                self.log.warning("FAILOVER: taking over camera %s for %s", cam, d.get("for"))
                self._start_camera(cam, covering_for=d.get("for"))
        for cam in d.get("release", []):
            if cam in self.covering:
                self.log.info("releasing camera %s back to %s", cam, self.covering[cam])
                self._stop_camera(cam)

    # ------------------------------------------------------------------ cameras
    def _start_camera(self, cam: str, covering_for: str | None = None) -> None:
        src = self.sources.get(cam) or self.allcams[cam]["url"]
        r = CameraReader(cam, src, clock=self.clock.now)
        r.start()
        with self.lock:
            self.readers[cam] = r
            if covering_for:
                self.covering[cam] = covering_for
            self.calib[cam] = CameraCalibration.load(cam)
            self.infer_ms[cam] = deque(maxlen=30)
            self.processed[cam] = 0
            self.rate[cam] = 0.0
        if self.calib[cam] is None:
            self.log.warning("%s has no calibration: run  python tools/calibrate.py --camera %s",
                             cam, cam)

    def _stop_camera(self, cam: str) -> None:
        with self.lock:
            r = self.readers.pop(cam, None)
            self.covering.pop(cam, None)
        if r:
            r.stop()
        if self.show:
            try:
                cv2.destroyWindow(f"{self.node} {cam}")
            except cv2.error:
                pass

    # ------------------------------------------------------------------ processing
    def process(self, cam: str, frame: np.ndarray, ts: float, seq: int) -> None:
        t0 = time.perf_counter()
        boxes = self.detector(frame)
        infer_ms = (time.perf_counter() - t0) * 1000

        helmet_of_box: dict[int, str] = {}
        if self.markers is not None:
            for mid, mx, my in self.markers(frame):
                hid = self.marker_to_helmet.get(mid)
                i = marker_owner(boxes, mx, my) if hid else None
                if i is not None:
                    helmet_of_box[i] = hid

        h, w = frame.shape[:2]
        cal = self.calib.get(cam)
        people = []
        if cal is not None and boxes:
            feet = np.array([[(b[0] + b[2]) / 2, b[3]] for b in boxes])
            floor = cal.to_floor(feet, (w, h))
            for i, (b, (x, y)) in enumerate(zip(boxes, floor)):
                conf = b[4] * (0.5 if b[3] >= h - 3 else 1.0)  # feet cut off by the frame edge
                p = {"x": round(float(x), 2), "y": round(float(y), 2), "conf": round(conf, 2)}
                if i in helmet_of_box:
                    p["helmet"] = helmet_of_box[i]
                people.append(p)

        if cal is not None:
            publish_json(self.client, Topics.detections(self.allcams[cam]["zone"]), {
                "zone": self.allcams[cam]["zone"], "camera": cam, "node": self.node, "seq": seq,
                "ts_capture": round(ts, 4), "ts_publish": round(self.clock.now(), 4),
                "infer_ms": round(infer_ms, 1), "people": people,
            })
        elif time.time() - self._warned.get(cam, 0) > 10:
            self._warned[cam] = time.time()
            self.log.warning("%s: not calibrated, nothing published", cam)

        self.infer_ms[cam].append(infer_ms)
        self.processed[cam] += 1
        want_preview = self.preview and time.time() - self._preview_t.get(cam, 0) >= 0.2
        if self.show or want_preview:
            img = self._draw(cam, frame, boxes, people, helmet_of_box, infer_ms)
            if self.show:
                cv2.imshow(f"{self.node} {cam}", img)
            if want_preview:
                self._preview_t[cam] = time.time()
                self._write_preview(cam, img)

    def _write_preview(self, cam: str, img: np.ndarray) -> None:
        """Small JPEG on the local disk for the control-room page. Never sent on the network."""
        small = cv2.resize(img, (640, int(640 * img.shape[0] / img.shape[1])))
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            return
        path = os.path.join(self.preview, f"{cam}.jpg")
        try:
            with open(path + ".tmp", "wb") as f:
                f.write(buf.tobytes())
            os.replace(path + ".tmp", path)
        except OSError:
            pass  # the page is reading the old frame right now: skip this one

    def _draw(self, cam, frame, boxes, people, helmet_of_box, infer_ms) -> np.ndarray:
        img = frame.copy()
        for i, b in enumerate(boxes):
            x1, y1, x2, y2 = map(int, b[:4])
            color = (0, 200, 255) if i in helmet_of_box else (0, 220, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.circle(img, ((x1 + x2) // 2, y2), 5, (0, 0, 255), -1)
            if i < len(people):
                cv2.putText(img, f"({people[i]['x']:.1f}, {people[i]['y']:.1f}) m", (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        tag = f"{cam}  {infer_ms:.0f} ms  {self.rate.get(cam, 0):.1f} det/s"
        if cam in self.covering:
            tag += f"  COVERING {self.covering[cam]}"
        cv2.putText(img, tag, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return img

    # ------------------------------------------------------------------ heartbeat
    def _heartbeat_loop(self) -> None:
        if psutil:
            psutil.cpu_percent(None)
        while not self._stop.is_set():
            self._stop.wait(self.s["heartbeat_s"])
            el = time.time() - self._rate_t0
            self._rate_t0 = time.time()
            cams = {}
            with self.lock:
                for cam, r in self.readers.items():
                    self.rate[cam] = self.processed.get(cam, 0) / el if el > 0 else 0.0
                    self.processed[cam] = 0
                    ms = self.infer_ms.get(cam)
                    cams[cam] = {
                        "connected": r.connected, "stream_fps": round(r.fps, 1),
                        "det_fps": round(self.rate[cam], 1),
                        "infer_ms": round(statistics.median(ms), 1) if ms else None,
                        "calibrated": self.calib.get(cam) is not None,
                        "covering_for": self.covering.get(cam),
                    }
            publish_json(self.client, Topics.node_health(self.node), {
                "node": self.node, "zone": self.zone, "status": "online",
                "ts": round(self.clock.now(), 3),
                "cpu": round(psutil.cpu_percent(None) / 100, 2) if psutil else None,
                "clock_synced": self.clock.synced,
                "clock_offset_ms": round(self.clock.offset * 1000, 1),
                "cameras": cams,
            }, retain=True)

    # ------------------------------------------------------------------ main
    def run(self) -> None:
        on_connect_do(self.client, self._on_connect, self.node)
        self.client.message_callback_add(Topics.node_assign(self.node), self._on_assign)
        start_client(self.client, self.cfg)
        self.clock.start()
        for cam in zone_cameras(self.cfg, self.zone):
            self._start_camera(cam)
        threading.Thread(target=self._heartbeat_loop, daemon=True).start()
        self.log.info("zone node %s serving zone %s, cameras %s", self.node, self.zone,
                      list(self.readers))
        try:
            while not self._stop.is_set():
                worked = False
                with self.lock:
                    items = list(self.readers.items())
                for cam, r in items:
                    frame, ts, seq = r.latest()
                    if frame is None or seq == self.last_seq.get(cam):
                        continue
                    fps = self.s["cover_fps"] if cam in self.covering else self.s["detect_fps"]
                    if time.time() - self.last_run.get(cam, 0) < 1.0 / fps:
                        continue
                    self.last_seq[cam], self.last_run[cam] = seq, time.time()
                    self.process(cam, frame, ts, seq)
                    worked = True
                if self.show:
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                elif not worked:
                    time.sleep(0.003)
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        """Clean stop: tell the coordinator we are leaving (it starts failover at once)."""
        self._stop.set()
        publish_json(self.client, Topics.node_status(self.node),
                     {"node": self.node, "status": "offline", "reason": "shutdown"},
                     qos=1, retain=True)
        time.sleep(0.3)
        self.client.disconnect()
        self.client.loop_stop()
        for r in self.readers.values():
            r.stop()
        cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--node", required=True, help="node id from config, e.g. node-a")
    ap.add_argument("--config", help="path to floorplan.yaml")
    ap.add_argument("--show", action="store_true", help="show camera windows with detections")
    ap.add_argument("--source", action="append", default=[], metavar="CAM=SRC",
                    help="override a camera source (file, webcam index, URL); repeatable")
    ap.add_argument("--preview", metavar="DIR",
                    help="write annotated frames to DIR for the demo control room (local disk only)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    log = setup_logging(a.node, a.verbose)
    cfg = load_config(a.config)
    sources = dict(s.split("=", 1) for s in a.source)
    ZoneNode(cfg, a.node, a.show, sources, log, a.preview).run()


if __name__ == "__main__":
    main()
