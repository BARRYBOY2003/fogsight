"""Fog coordinator: merges every zone into one floor map, tracks people,
watches node heartbeats, runs failover and zone hand-off.

Run on the coordinator laptop (the one running the MQTT broker):
    python -m fogsight.coordinator
"""
from __future__ import annotations

import argparse
import json
import threading
import time

from .common import (Topics, answer_time_requests, load_config, make_client, on_connect_do,
                     publish_json, setup_logging, start_client, zone_cameras, zone_of_point)
from .fusion import Detection, Tracker, fuse


class Coordinator:
    def __init__(self, cfg: dict, log):
        self.cfg, self.log = cfg, log
        self.s = s = cfg["settings"]
        self.client = make_client("coordinator", will=(Topics.COORDINATOR_STATUS,
                                                       {"status": "offline"}))
        self.lock = threading.RLock()
        self.latest: dict[str, dict] = {}        # camera -> newest detection message
        self.tracker = Tracker(s["track_gate_m"], s["track_max_age_s"], s["track_min_hits"],
                               s["smoothing"])
        self.nodes = {n: {"zone": v["zone"], "alive": False, "last_hb": None, "cpu": None}
                      for n, v in cfg["nodes"].items()}
        self.covered_by: dict[str, str] = {}     # dead node -> node covering its cameras
        self.helmets = {h: {"heading": None, "last_hb": None, "lost": False, "manual": None,
                            "zone": None, "pose": None} for h in cfg["helmets"]}
        self.det_msgs = 0
        self._stop = threading.Event()

    # ------------------------------------------------------------------ events
    def event(self, kind: str, **fields) -> None:
        payload = {"type": kind, "ts": round(time.time(), 4), **fields}
        publish_json(self.client, Topics.EVENTS, payload, qos=1)
        self.log.warning("EVENT %s %s", kind, {k: v for k, v in fields.items()})

    # ------------------------------------------------------------------ MQTT in
    def _on_connect(self) -> None:
        for t, q in [(Topics.DETECTIONS_ALL, 0), (Topics.NODE_HEALTH_ALL, 0),
                     (Topics.NODE_STATUS_ALL, 1), (Topics.HELMET_ALL, 0), (Topics.TIME_REQ, 0)]:
            self.client.subscribe(t, qos=q)
        publish_json(self.client, Topics.COORDINATOR_STATUS, {"status": "online"},
                     qos=1, retain=True)

    def _on_message(self, client, userdata, msg) -> None:
        parts = msg.topic.split("/")
        try:
            d = json.loads(msg.payload)
        except ValueError:
            return
        now = time.time()
        with self.lock:
            if parts[1] == "zone" and parts[-1] == "detections":
                d["_rt"] = now
                self.latest[d["camera"]] = d
                self.det_msgs += 1
            elif parts[1] == "node" and parts[-1] == "health" and not msg.retain:
                self._heartbeat(parts[2], d, now)
            elif parts[1] == "node" and parts[-1] == "status":
                self._status(parts[2], d, now, msg.retain)
            elif parts[1] == "helmet" and len(parts) == 4:
                self._helmet(parts[2], parts[3], d, now)

    def _heartbeat(self, node: str, d: dict, now: float) -> None:
        n = self.nodes.get(node)
        if n is None:
            return
        n["last_hb"], n["cpu"] = now, d.get("cpu")
        if not n["alive"]:
            self._node_up(node, "heartbeat")

    def _status(self, node: str, d: dict, now: float, retained: bool) -> None:
        n = self.nodes.get(node)
        if n is None:
            return
        if d.get("status") == "online" and not retained:
            n["last_hb"] = now
            if not n["alive"]:
                self._node_up(node, "online")
        elif d.get("status") == "offline":
            if n["alive"]:
                self._node_dead(node, d.get("reason", "last will (connection lost)"), now)
            elif retained and node not in self.covered_by:
                # Coordinator (re)started while this node was already down: cover it anyway.
                self._failover(node, now)

    def _helmet(self, hid: str, kind: str, d: dict, now: float) -> None:
        h = self.helmets.setdefault(hid, {"heading": None, "last_hb": None, "lost": False,
                                          "manual": None, "zone": None, "pose": None})
        if kind == "heading":
            h["heading"] = d.get("deg")
        elif kind == "health":
            h["last_hb"] = now
            if h["lost"]:
                h["lost"] = False
                self.event("helmet_back", helmet=hid)
        elif kind == "manual":
            h["manual"] = {"x": float(d["x"]), "y": float(d["y"]), "ts": now}

    # ------------------------------------------------------------------ failover
    def _node_up(self, node: str, why: str) -> None:
        self.nodes[node]["alive"] = True
        self.event("node_up", node=node, reason=why)
        sub = self.covered_by.pop(node, None)
        if sub:
            cams = zone_cameras(self.cfg, self.nodes[node]["zone"])
            publish_json(self.client, Topics.node_assign(sub),
                         {"release": cams, "for": node, "ts": time.time()}, qos=1)
            self.event("failover_end", node=node, substitute=sub, cameras=cams)

    def _node_dead(self, node: str, reason: str, now: float) -> None:
        n = self.nodes[node]
        n["alive"] = False
        self.event("node_dead", node=node, reason=reason, last_hb=n["last_hb"])
        self._failover(node, now)
        # If the dead node was covering someone else, find a new substitute for them.
        for other, sub in list(self.covered_by.items()):
            if sub == node:
                del self.covered_by[other]
                self._failover(other, now)

    def _failover(self, node: str, now: float) -> None:
        if node in self.covered_by:
            return
        cams = zone_cameras(self.cfg, self.nodes[node]["zone"])
        live = [m for m, x in self.nodes.items() if x["alive"] and m != node]
        if not live:
            self.event("failover_failed", node=node, reason="no live node to take over")
            return
        sub = min(live, key=lambda m: self.nodes[m]["cpu"] if self.nodes[m]["cpu"] is not None else 0.5)
        publish_json(self.client, Topics.node_assign(sub),
                     {"take": cams, "for": node, "ts": now}, qos=1)
        self.covered_by[node] = sub
        self.event("failover_start", node=node, substitute=sub, cameras=cams)

    def _watchdog(self) -> None:
        timeout = self.s["heartbeat_timeout_s"]
        while not self._stop.wait(0.25):
            now = time.time()
            with self.lock:
                for node, n in self.nodes.items():
                    if n["alive"] and n["last_hb"] and now - n["last_hb"] > timeout:
                        self._node_dead(node, f"no heartbeat for {timeout:.0f} s", now)
                for hid, h in self.helmets.items():
                    if h["last_hb"] and not h["lost"] and now - h["last_hb"] > timeout:
                        h["lost"] = True
                        self.event("helmet_lost", helmet=hid, last_hb=h["last_hb"])

    # ------------------------------------------------------------------ fusion loop
    def step(self) -> dict:
        now = time.time()
        with self.lock:
            fresh = [d for d in self.latest.values() if now - d["_rt"] <= self.s["stale_s"]]
            dets = [Detection(p["x"], p["y"], p["conf"], d["camera"], d["zone"], d["ts_capture"],
                              p.get("helmet")) for d in fresh for p in d.get("people", [])]
            clusters = fuse(dets, self.s["merge_radius_m"])
            for c in clusters:
                c.zone = zone_of_point(self.cfg, c.x, c.y) or c.zone
            tracks = self.tracker.update(clusters, now)
            src_ts = max((d["ts_capture"] for d in fresh), default=None)

            helmets_out = {}
            for hid, h in self.helmets.items():
                pose = None
                for t in tracks:
                    if t.helmet == hid:
                        pose = {"x": t.x, "y": t.y, "source": "marker", "ts": t.last_seen}
                if pose is None and h["manual"]:
                    pose = {**h["manual"], "source": "manual"}
                if pose is not None:
                    zone = zone_of_point(self.cfg, pose["x"], pose["y"])
                    if zone and zone != h["zone"]:
                        if h["zone"] is not None:
                            self.event("handoff", helmet=hid, src=h["zone"], dst=zone)
                        h["zone"] = zone
                h["pose"] = pose
                helmets_out[hid] = {
                    "x": round(pose["x"], 2) if pose else None,
                    "y": round(pose["y"], 2) if pose else None,
                    "source": pose["source"] if pose else None,
                    "pose_ts": round(pose["ts"], 3) if pose else None,
                    "zone": h["zone"], "heading": h["heading"], "lost": h["lost"],
                }

            msg = {
                "ts": round(now, 4),
                "src_ts": round(src_ts, 4) if src_ts else None,
                "tracks": [{"id": t.id, "x": round(t.x, 2), "y": round(t.y, 2), "zone": t.zone,
                            "cams": t.cameras, "helmet": t.helmet} for t in tracks],
                "helmets": helmets_out,
                "nodes": {n: {"alive": v["alive"], "covered_by": self.covered_by.get(n)}
                          for n, v in self.nodes.items()},
            }
        publish_json(self.client, Topics.TRACKS, msg)
        return msg

    def _summary(self, msg: dict) -> None:
        per_zone: dict[str, int] = {z: 0 for z in self.cfg["zones"]}
        for t in msg["tracks"]:
            if t["zone"] in per_zone and not t["helmet"]:
                per_zone[t["zone"]] += 1
        publish_json(self.client, Topics.SUMMARY, {
            "ts": msg["ts"], "people_per_zone": per_zone,
            "nodes_alive": [n for n, v in msg["nodes"].items() if v["alive"]],
            "helmets": {h: v["zone"] for h, v in msg["helmets"].items()},
        }, qos=1)

    # ------------------------------------------------------------------ main
    def run(self) -> None:
        on_connect_do(self.client, self._on_connect, "coordinator")
        answer_time_requests(self.client)
        self.client.on_message = self._on_message
        start_client(self.client, self.cfg)
        threading.Thread(target=self._watchdog, daemon=True).start()
        period = 1.0 / self.s["publish_hz"]
        next_t = time.time()
        last_summary = last_log = time.time()
        self.log.info("coordinator running: %d zones, %d nodes, publishing at %s Hz",
                      len(self.cfg["zones"]), len(self.nodes), self.s["publish_hz"])
        try:
            while True:
                msg = self.step()
                now = time.time()
                if now - last_summary >= self.s["summary_s"]:
                    self._summary(msg)
                    last_summary = now
                if now - last_log >= 5:
                    rate = self.det_msgs / (now - last_log)
                    self.det_msgs = 0
                    last_log = now
                    nodes = ", ".join(
                        f"{n} {'OK' if v['alive'] else 'DOWN'}"
                        + (f" (covered by {v['covered_by']})" if v["covered_by"] else "")
                        for n, v in msg["nodes"].items())
                    self.log.info("%d people tracked | %.0f detection msgs/s | %s",
                                  len(msg["tracks"]), rate, nodes)
                next_t += period
                time.sleep(max(0.0, next_t - time.time()))
                if time.time() - next_t > 1.0:  # fell far behind: resync
                    next_t = time.time()
        except KeyboardInterrupt:
            pass
        finally:
            self._stop.set()
            publish_json(self.client, Topics.COORDINATOR_STATUS, {"status": "offline"},
                         qos=1, retain=True)
            time.sleep(0.2)
            self.client.disconnect()
            self.client.loop_stop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="path to floorplan.yaml")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    Coordinator(load_config(a.config), setup_logging("coordinator", a.verbose)).run()


if __name__ == "__main__":
    main()
