"""Shared helpers: config loading, MQTT topics and clients, clock sync."""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

import yaml
import paho.mqtt.client as mqtt

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "floorplan.yaml"
CALIBRATION_DIR = ROOT / "config" / "calibration"

log = logging.getLogger("fogsight")

DEFAULT_SETTINGS = {
    "model": "yolov8n.pt", "conf": 0.4, "imgsz": 640, "device": None,
    "detect_fps": 10, "cover_fps": 5, "use_aruco": True, "aruco_dict": "DICT_4X4_50",
    "merge_radius_m": 0.5, "track_gate_m": 1.0, "track_max_age_s": 1.5,
    "track_min_hits": 2, "smoothing": 0.6, "stale_s": 0.5, "publish_hz": 10,
    "heartbeat_s": 1.0, "heartbeat_timeout_s": 3.0, "mqtt_keepalive_s": 2,
    "summary_s": 5, "radar_range_m": 8,
}


def setup_logging(name: str, verbose: bool = False) -> logging.Logger:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format=f"%(asctime)s [{name}] %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)


# --------------------------------------------------------------------------- config

def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else DEFAULT_CONFIG
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    cfg["_path"] = str(p)
    settings = dict(DEFAULT_SETTINGS)
    settings.update(cfg.get("settings") or {})
    cfg["settings"] = settings
    cfg.setdefault("helmets", {})
    cfg.setdefault("doors", [])
    for zid, z in cfg["zones"].items():
        z.setdefault("neighbors", [])
        z.setdefault("cameras", {})
        z.setdefault("name", zid)
    return cfg


def cameras(cfg: dict) -> dict[str, dict]:
    """All cameras: {camera_id: {"zone": .., "url": ..}}."""
    out = {}
    for zid, z in cfg["zones"].items():
        for cid, c in z["cameras"].items():
            out[cid] = {"zone": zid, **c}
    return out


def zone_cameras(cfg: dict, zone: str) -> list[str]:
    return list(cfg["zones"][zone]["cameras"].keys())


def node_zone(cfg: dict, node: str) -> str:
    return cfg["nodes"][node]["zone"]


def zone_of_point(cfg: dict, x: float, y: float) -> str | None:
    for zid, z in cfg["zones"].items():
        x0, y0, x1, y1 = z["rect"]
        if x0 <= x <= x1 and y0 <= y <= y1:
            return zid
    return None


def floor_bounds(cfg: dict) -> tuple[float, float, float, float]:
    rects = [z["rect"] for z in cfg["zones"].values()]
    return (min(r[0] for r in rects), min(r[1] for r in rects),
            max(r[2] for r in rects), max(r[3] for r in rects))


# --------------------------------------------------------------------------- topics

class Topics:
    """Every MQTT topic in one place, so the names never drift apart."""
    ROOT = "fogsight"
    ALL = "fogsight/#"
    DETECTIONS_ALL = "fogsight/zone/+/detections"
    TRACKS = "fogsight/floor/tracks"
    SUMMARY = "fogsight/floor/summary"
    EVENTS = "fogsight/events"
    NODE_HEALTH_ALL = "fogsight/node/+/health"
    NODE_STATUS_ALL = "fogsight/node/+/status"
    HELMET_ALL = "fogsight/helmet/+/+"
    TIME_REQ = "fogsight/time/req"
    COORDINATOR_STATUS = "fogsight/coordinator/status"
    GATEWAY_STATUS = "fogsight/gateway/status"

    @staticmethod
    def detections(zone: str) -> str:
        return f"fogsight/zone/{zone}/detections"

    @staticmethod
    def node_health(node: str) -> str:
        return f"fogsight/node/{node}/health"

    @staticmethod
    def node_status(node: str) -> str:
        return f"fogsight/node/{node}/status"

    @staticmethod
    def node_assign(node: str) -> str:
        return f"fogsight/node/{node}/assign"

    @staticmethod
    def helmet(helmet: str, kind: str) -> str:
        """kind: heading | health | manual | latency"""
        return f"fogsight/helmet/{helmet}/{kind}"

    @staticmethod
    def time_resp(client: str) -> str:
        return f"fogsight/time/resp/{client}"


def parse_topic(topic: str) -> list[str]:
    return topic.split("/")


# --------------------------------------------------------------------------- MQTT

def make_client(client_id: str, will: tuple[str, dict] | None = None) -> mqtt.Client:
    """MQTT client (paho 2.x). `will` = (topic, payload) published by the broker if we die."""
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id,
                    protocol=mqtt.MQTTv311, clean_session=True)
    if will:
        c.will_set(will[0], json.dumps(will[1]), qos=1, retain=True)
    c.reconnect_delay_set(min_delay=1, max_delay=5)
    return c


def start_client(c: mqtt.Client, cfg: dict) -> None:
    """Connect in the background; paho keeps retrying until the broker is up."""
    b = cfg["broker"]
    c.connect_async(b["host"], int(b.get("port", 1883)),
                    keepalive=int(cfg["settings"]["mqtt_keepalive_s"]))
    c.loop_start()


def publish_json(c: mqtt.Client, topic: str, payload: dict, qos: int = 0,
                 retain: bool = False) -> mqtt.MQTTMessageInfo:
    return c.publish(topic, json.dumps(payload, separators=(",", ":")), qos=qos, retain=retain)


def on_connect_do(c: mqtt.Client, fn: Callable[[], None], name: str) -> None:
    """Run fn() after every (re)connect: subscriptions must be renewed each time."""
    def _cb(client, userdata, flags, reason_code, properties=None):
        if reason_code == 0 or getattr(reason_code, "is_failure", True) is False:
            log.info("%s connected to broker", name)
            fn()
        else:
            log.warning("%s: broker refused connection: %s", name, reason_code)

    def _dc(client, userdata, flags, reason_code, properties=None):
        log.warning("%s disconnected from broker (%s), retrying...", name, reason_code)

    c.on_connect = _cb
    c.on_disconnect = _dc


# --------------------------------------------------------------------------- clock sync

class ClockSync:
    """NTP-style offset to the coordinator's clock, over MQTT.

    Every node stamps its messages with `now()`, which is coordinator time.
    That makes latencies comparable across laptops without internet NTP.
    The sample with the smallest round trip is the most accurate, so we keep the best
    of the last few samples.
    """

    def __init__(self, client: mqtt.Client, name: str, interval_s: float = 5.0,
                 local_clock: Callable[[], float] = time.time):
        self.client = client
        self.name = name
        self.interval_s = interval_s
        self.local_clock = local_clock
        self.offset = 0.0
        self.rtt: float | None = None
        self.synced = False
        self._samples: deque[tuple[float, float]] = deque(maxlen=8)
        self._stop = threading.Event()
        client.message_callback_add(Topics.time_resp(name), self._on_resp)

    def subscribe(self) -> None:
        self.client.subscribe(Topics.time_resp(self.name), qos=0)

    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True, name=f"clock-{self.name}").start()

    def stop(self) -> None:
        self._stop.set()

    def now(self) -> float:
        return self.local_clock() + self.offset

    def _loop(self) -> None:
        fast = 6  # a few quick samples at start-up
        while not self._stop.is_set():
            publish_json(self.client, Topics.TIME_REQ,
                         {"client": self.name, "t0": self.local_clock()})
            wait = 0.5 if fast > 0 else self.interval_s
            fast -= 1
            self._stop.wait(wait)

    def _on_resp(self, client, userdata, msg) -> None:
        t1 = self.local_clock()
        try:
            d = json.loads(msg.payload)
            t0, ts = float(d["t0"]), float(d["ts"])
        except (ValueError, KeyError):
            return
        rtt = t1 - t0
        if rtt < 0 or rtt > 2.0:
            return
        self._samples.append((rtt, ts - (t0 + t1) / 2))
        self.rtt, self.offset = min(self._samples)
        if not self.synced:
            log.info("%s clock synced to coordinator: offset %+.1f ms, rtt %.1f ms",
                     self.name, self.offset * 1000, self.rtt * 1000)
        self.synced = True


def answer_time_requests(client: mqtt.Client) -> None:
    """Coordinator side of ClockSync. Call once; subscribe to Topics.TIME_REQ on connect."""
    def _cb(c, userdata, msg):
        try:
            d = json.loads(msg.payload)
            publish_json(c, Topics.time_resp(d["client"]), {"t0": d["t0"], "ts": time.time()})
        except (ValueError, KeyError):
            pass
    client.message_callback_add(Topics.TIME_REQ, _cb)
