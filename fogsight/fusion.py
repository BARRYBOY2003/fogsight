"""Merging detections from several cameras, and tracking people over time.

Pure Python on purpose: easy to read, easy to unit-test (tests/test_fusion.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot


@dataclass
class Detection:
    x: float
    y: float
    conf: float
    camera: str
    zone: str
    ts: float                      # capture time of the frame (coordinator clock)
    helmet: str | None = None      # helmet id if this person carries the helmet marker


@dataclass
class Cluster:
    """One physical person, possibly seen by several cameras."""
    x: float
    y: float
    conf: float
    zone: str
    ts: float
    cameras: set[str] = field(default_factory=set)
    helmet: str | None = None
    _w: float = 0.0

    @classmethod
    def from_detection(cls, d: Detection) -> "Cluster":
        return cls(d.x, d.y, d.conf, d.zone, d.ts, {d.camera}, d.helmet, d.conf)

    def add(self, d: Detection) -> None:
        w = self._w + d.conf
        self.x = (self.x * self._w + d.x * d.conf) / w
        self.y = (self.y * self._w + d.y * d.conf) / w
        self._w = w
        self.conf = max(self.conf, d.conf)
        self.ts = max(self.ts, d.ts)
        self.cameras.add(d.camera)
        self.helmet = self.helmet or d.helmet


def fuse(detections: list[Detection], radius: float) -> list[Cluster]:
    """Greedy merge: detections from DIFFERENT cameras within `radius` metres are one person.

    Two detections from the same camera are never merged: one camera can see two
    people standing close together.
    """
    clusters: list[Cluster] = []
    for d in sorted(detections, key=lambda d: -d.conf):
        best, best_dist = None, radius
        for c in clusters:
            if d.camera in c.cameras:
                continue
            dist = hypot(c.x - d.x, c.y - d.y)
            if dist <= best_dist:
                best, best_dist = c, dist
        if best is None:
            clusters.append(Cluster.from_detection(d))
        else:
            best.add(d)
    return clusters


@dataclass
class Track:
    id: int
    x: float
    y: float
    zone: str
    last_seen: float
    src_ts: float
    hits: int = 1
    cameras: int = 1
    helmet: str | None = None
    helmet_seen: float = 0.0


class Tracker:
    """Nearest-neighbour tracker with smoothing. Gives each person a stable id."""

    def __init__(self, gate: float = 1.0, max_age: float = 1.5, min_hits: int = 2,
                 smoothing: float = 0.6, helmet_memory: float = 3.0):
        self.gate = gate
        self.max_age = max_age
        self.min_hits = min_hits
        self.alpha = smoothing
        self.helmet_memory = helmet_memory
        self.tracks: dict[int, Track] = {}
        self._next_id = 1

    def update(self, clusters: list[Cluster], now: float) -> list[Track]:
        pairs = sorted(
            (hypot(t.x - c.x, t.y - c.y), tid, ci)
            for tid, t in self.tracks.items()
            for ci, c in enumerate(clusters)
        )
        used_t: set[int] = set()
        used_c: set[int] = set()
        for dist, tid, ci in pairs:
            if dist > self.gate:
                break
            if tid in used_t or ci in used_c:
                continue
            used_t.add(tid)
            used_c.add(ci)
            self._apply(self.tracks[tid], clusters[ci], now)

        for ci, c in enumerate(clusters):
            if ci not in used_c:
                t = Track(self._next_id, c.x, c.y, c.zone, now, c.ts, cameras=len(c.cameras))
                if c.helmet:
                    t.helmet, t.helmet_seen = c.helmet, now
                self.tracks[t.id] = t
                self._next_id += 1

        for tid in [tid for tid, t in self.tracks.items() if now - t.last_seen > self.max_age]:
            del self.tracks[tid]

        for t in self.tracks.values():
            if t.helmet and now - t.helmet_seen > self.helmet_memory:
                t.helmet = None
        return self.confirmed()

    def confirmed(self) -> list[Track]:
        return [t for t in self.tracks.values() if t.hits >= self.min_hits]

    def _apply(self, t: Track, c: Cluster, now: float) -> None:
        a = self.alpha
        t.x = a * c.x + (1 - a) * t.x
        t.y = a * c.y + (1 - a) * t.y
        t.zone = c.zone
        t.last_seen = now
        t.src_ts = c.ts
        t.hits += 1
        t.cameras = len(c.cameras)
        if c.helmet:
            # The same helmet can only be on one track: take it from any other.
            for other in self.tracks.values():
                if other is not t and other.helmet == c.helmet:
                    other.helmet = None
            t.helmet, t.helmet_seen = c.helmet, now
