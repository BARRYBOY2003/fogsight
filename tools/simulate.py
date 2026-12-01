"""Simulated zone nodes: fake people walk around the floor plan, and each fake node
publishes exactly what a real zone node would (detections, heartbeats, Last Will,
clock sync, failover). Use it to build and test the coordinator, helmet app,
hand-off and failover before any camera is set up.

    python tools/simulate.py                                   # every node in the config
    python tools/simulate.py --nodes node-a                    # one node (run node-b elsewhere)
    python tools/simulate.py --kill node-a --kill-at 20 --revive-at 40
    python tools/simulate.py --fake-helmet                     # also pretend to be helmet H1

The world is a function of (synced) time and a seed, so several simulator processes on
different laptops agree on where everyone is.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fogsight.common import (ClockSync, Topics, load_config, make_client, node_zone,  # noqa: E402
                             on_connect_do, publish_json, setup_logging, start_client,
                             zone_cameras)


# --------------------------------------------------------------------------- world
class Route:
    """A closed path walked at constant speed."""

    def __init__(self, pts: list[tuple[float, float]], speed: float, phase: float):
        self.pts = pts + [pts[0]]
        self.speed, self.phase = speed, phase
        self.seg = [math.dist(a, b) for a, b in zip(self.pts, self.pts[1:])]
        self.length = sum(self.seg) or 1.0

    def at(self, t: float) -> tuple[float, float, float]:
        """(x, y, heading_deg) at time t. Heading 0 = +Y, clockwise."""
        s = (self.speed * t + self.phase) % self.length
        for (a, b), L in zip(zip(self.pts, self.pts[1:]), self.seg):
            if s <= L and L > 0:
                f = s / L
                hd = math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 360
                return a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), hd
            s -= L
        return self.pts[0][0], self.pts[0][1], 0.0


class World:
    def __init__(self, cfg: dict, people: int, seed: int, helmet: str | None):
        rng = random.Random(seed)
        zones = list(cfg["zones"].items())
        self.people: list[tuple[Route, str | None]] = []
        for i in range(people):
            x0, y0, x1, y1 = zones[i % len(zones)][1]["rect"]
            m = 0.5
            pts = [(rng.uniform(x0 + m, x1 - m), rng.uniform(y0 + m, y1 - m)) for _ in range(4)]
            self.people.append((Route(pts, rng.uniform(0.3, 0.9), rng.uniform(0, 50)), None))
        if helmet:  # the rescuer walks from room to room through the doors
            centers = [((z["rect"][0] + z["rect"][2]) / 2, (z["rect"][1] + z["rect"][3]) / 2)
                       for _, z in zones]
            doors = [tuple(d) for d in cfg.get("doors", [])]
            pts = []
            loop = centers + centers[-2:0:-1]  # A B ... B A
            for a, b in zip(loop, loop[1:] + loop[:1]):
                pts.append(a)
                if doors:
                    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                    pts.append(min(doors, key=lambda d: math.dist(d, mid)))
            self.people.append((Route(pts, 0.7, 0.0), helmet))

    def at(self, t: float) -> list[tuple[float, float, float, str | None]]:
        return [(*r.at(t), h) for r, h in self.people]


# --------------------------------------------------------------------------- fake node
class SimNode(threading.Thread):
    def __init__(self, cfg: dict, node: str, world: World, args, log):
        super().__init__(daemon=True, name=f"sim-{node}")
        self.cfg, self.node, self.world, self.a, self.log = cfg, node, world, args, log
        self.s = cfg["settings"]
        self.zone = node_zone(cfg, node)
        self.rng = random.Random(hash(node) & 0xFFFF)
        skew = self.rng.uniform(-0.3, 0.3)   # this "laptop" has a wrong clock
        self.local = lambda: time.time() + skew
        self.client = make_client(f"zone-{node}", will=(Topics.node_status(node),
                                                         {"node": node, "status": "offline"}))
        self.clock = ClockSync(self.client, node, local_clock=self.local)
        self.cams: dict[str, str | None] = {c: None for c in zone_cameras(cfg, self.zone)}
        self.cam_zone = {c: z for z, zz in cfg["zones"].items() for c in zz["cameras"]}
        self.lock = threading.Lock()
        self.alive = True
        self.counts: dict[str, int] = {}

    def _on_connect(self):
        self.client.subscribe(Topics.node_assign(self.node), qos=1)
        self.clock.subscribe()
        publish_json(self.client, Topics.node_status(self.node),
                     {"node": self.node, "status": "online"}, qos=1, retain=True)

    def _on_assign(self, client, userdata, msg):
        import json
        d = json.loads(msg.payload)
        with self.lock:
            for c in d.get("take", []):
                if c not in self.cams:
                    self.cams[c] = d.get("for")
                    self.log.warning("%s FAILOVER: covering %s for %s", self.node, c, d.get("for"))
            for c in d.get("release", []):
                if self.cams.get(c):
                    del self.cams[c]
                    self.log.info("%s released %s", self.node, c)

    def crash(self):
        """Freeze like a dead laptop: no DISCONNECT, so the broker fires our Last Will."""
        self.log.warning("%s CRASH (simulated): going silent", self.node)
        self.alive = False
        self.client.loop_stop()

    def revive(self):
        self.log.warning("%s REVIVE (simulated)", self.node)
        with self.lock:
            self.cams = {c: None for c in zone_cameras(self.cfg, self.zone)}
        self.client.reconnect()
        self.client.loop_start()
        self.alive = True

    def _heartbeat(self):
        while True:
            time.sleep(self.s["heartbeat_s"])
            if not self.alive:
                continue
            with self.lock:
                cams = {c: {"connected": True, "stream_fps": 15.0,
                            "det_fps": float(self.counts.get(c, 0)) / self.s["heartbeat_s"],
                            "infer_ms": 35.0, "calibrated": True, "covering_for": f}
                        for c, f in self.cams.items()}
                self.counts = {}
            publish_json(self.client, Topics.node_health(self.node), {
                "node": self.node, "zone": self.zone, "status": "online",
                "ts": round(self.clock.now(), 3), "cpu": round(0.2 + 0.15 * len(cams), 2),
                "clock_synced": self.clock.synced,
                "clock_offset_ms": round(self.clock.offset * 1000, 1), "cameras": cams,
                "simulated": True,
            }, retain=True)

    def run(self):
        on_connect_do(self.client, self._on_connect, self.node)
        self.client.message_callback_add(Topics.node_assign(self.node), self._on_assign)
        start_client(self.client, self.cfg)
        self.clock.start()
        threading.Thread(target=self._heartbeat, daemon=True).start()
        seq = 0
        tick = 1.0 / self.s["detect_fps"]
        cover_every = max(1, round(self.s["detect_fps"] / self.s["cover_fps"]))
        while True:
            time.sleep(tick)
            if not self.alive or not self.clock.synced:
                continue
            seq += 1
            t = self.clock.now()
            people = self.world.at(t)
            with self.lock:
                cams = list(self.cams.items())
            for cam, covering in cams:
                if covering and seq % cover_every:
                    continue
                zid = self.cam_zone[cam]
                x0, y0, x1, y1 = self.cfg["zones"][zid]["rect"]
                seen = []
                for x, y, _, helmet in people:
                    if not (x0 <= x <= x1 and y0 <= y <= y1):
                        continue
                    if self.rng.random() < self.a.miss:
                        continue
                    p = {"x": round(x + self.rng.gauss(0, self.a.noise), 2),
                         "y": round(y + self.rng.gauss(0, self.a.noise), 2),
                         "conf": round(self.rng.uniform(0.5, 0.95), 2)}
                    if helmet and self.rng.random() < 0.8:   # marker not always visible
                        p["helmet"] = helmet
                    seen.append(p)
                capture_delay = self.rng.uniform(0.03, 0.06)  # phone -> laptop over Wi-Fi
                infer = self.rng.uniform(0.025, 0.045)         # pretend YOLO time
                publish_json(self.client, Topics.detections(zid), {
                    "zone": zid, "camera": cam, "node": self.node, "seq": seq,
                    "ts_capture": round(t - capture_delay - infer, 4),
                    "ts_publish": round(t, 4), "infer_ms": round(infer * 1000, 1),
                    "people": seen, "simulated": True,
                })
                with self.lock:
                    self.counts[cam] = self.counts.get(cam, 0) + 1


class FakeHelmet(threading.Thread):
    """Heartbeat + heading for helmet H1 when no phone is connected."""

    def __init__(self, cfg, helmet, world, log):
        super().__init__(daemon=True)
        self.cfg, self.helmet, self.world, self.log = cfg, helmet, world, log
        self.client = make_client(f"fake-helmet-{helmet}")

    def run(self):
        start_client(self.client, self.cfg)
        while True:
            time.sleep(1.0)
            hd = next((h for x, y, h, hid in self.world.at(time.time()) if hid == self.helmet), 0)
            publish_json(self.client, Topics.helmet(self.helmet, "health"),
                         {"helmet": self.helmet, "ts": time.time(), "simulated": True})
            publish_json(self.client, Topics.helmet(self.helmet, "heading"),
                         {"helmet": self.helmet, "deg": round(hd), "ts": time.time()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--nodes", help="comma-separated node ids (default: all)")
    ap.add_argument("--people", type=int, default=3, help="people walking (plus the rescuer)")
    ap.add_argument("--helmet", default=None, help="helmet id carried by the rescuer (default: first in config)")
    ap.add_argument("--no-rescuer", action="store_true", help="no one carries a helmet marker")
    ap.add_argument("--fake-helmet", action="store_true", help="also send helmet heartbeats/heading")
    ap.add_argument("--noise", type=float, default=0.12, help="position noise, metres (std dev)")
    ap.add_argument("--miss", type=float, default=0.08, help="probability a detection is missed")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--kill", help="node to crash during the run")
    ap.add_argument("--kill-at", type=float, default=20.0, help="seconds after start")
    ap.add_argument("--revive-at", type=float, default=None, help="seconds after start")
    ap.add_argument("--duration", type=float, default=None, help="stop after N seconds")
    a = ap.parse_args()

    log = setup_logging("sim")
    cfg = load_config(a.config)
    helmet = None if a.no_rescuer else (a.helmet or next(iter(cfg["helmets"]), None))
    world = World(cfg, a.people, a.seed, helmet)
    names = a.nodes.split(",") if a.nodes else list(cfg["nodes"])
    nodes = {n: SimNode(cfg, n, world, a, log) for n in names}
    for n in nodes.values():
        n.start()
    if a.fake_helmet and helmet:
        FakeHelmet(cfg, helmet, world, log).start()
    log.info("simulating nodes %s with %d people%s", names, a.people,
             f" + rescuer wearing {helmet}" if helmet else "")
    t0 = time.time()
    killed = revived = False
    try:
        while True:
            time.sleep(0.2)
            el = time.time() - t0
            if a.kill in nodes and not killed and el >= a.kill_at:
                nodes[a.kill].crash()
                killed = True
            if killed and not revived and a.revive_at is not None and el >= a.revive_at:
                nodes[a.kill].revive()
                revived = True
            if a.duration and el >= a.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        # Planned shutdown, not a crash: say "offline" and DISCONNECT cleanly, so the
        # coordinator does not report a failure (and the broker does not fire the Last Will).
        for n in nodes.values():
            if n.alive:
                n.alive = False
                publish_json(n.client, Topics.node_status(n.node),
                             {"node": n.node, "status": "offline", "reason": "shutdown"},
                             qos=1, retain=True).wait_for_publish(2)
                n.client.disconnect()
                n.client.loop_stop()


if __name__ == "__main__":
    main()
