"""Turn a recording (tools/record.py) into the numbers for the evaluation table.

    python tools/analyze.py runs/latency-1.jsonl
    python tools/analyze.py runs/bw-1.jsonl --video-mbps 3.2     # from tools/bandwidth.py

Sections: bandwidth, latency (camera -> coordinator, camera -> helmet), hand-offs,
failovers, continuity (gaps in the merged feed, e.g. while the internet is cut).
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def pct(values, p):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def fmt(v, unit="", nd=0):
    return "-" if v is None else f"{v:.{nd}f}{unit}"


def wire_bytes(r):
    """Approximate bytes on the wire for one MQTT PUBLISH (header + topic + payload)."""
    n = r["bytes"] + len(r["topic"]) + 2 + (2 if r["qos"] else 0)
    return n + 1 + (1 if n < 128 else 2 if n < 16384 else 3)


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def section(title):
    print(f"\n## {title}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="file written by tools/record.py")
    ap.add_argument("--video-mbps", type=float, help="video bitrate of one camera, for the ratio")
    a = ap.parse_args()
    rows = [r for r in load(a.run) if not r.get("retain")]
    if not rows:
        raise SystemExit("empty recording")
    t0, t1 = rows[0]["rt"], rows[-1]["rt"]
    dur = max(t1 - t0, 1e-6)
    print(f"# {Path(a.run).name}: {len(rows)} messages over {dur:.0f} s")

    det = [r for r in rows if r["topic"].endswith("/detections") and r["data"]]
    tracks = [r for r in rows if r["topic"] == "fogsight/floor/tracks" and r["data"]]
    events = [r for r in rows if r["topic"] == "fogsight/events" and r["data"]]
    hlat = [r for r in rows if r["topic"].startswith("fogsight/helmet/") and r["topic"].endswith("/latency")]

    # ------------------------------------------------------------ bandwidth
    section("Bandwidth leaving each zone (fog -> coordinator)")
    by_zone = defaultdict(list)
    for r in det:
        by_zone[r["data"]["zone"]].append(r)
    print("| Zone | Messages/s | Avg payload (B) | Bandwidth (KB/s) | Bandwidth (kbit/s) |")
    print("| --- | --- | --- | --- | --- |")
    per_cam_kbps = []
    for z, rs in sorted(by_zone.items()):
        b = sum(wire_bytes(r) for r in rs)
        print(f"| {z} | {len(rs) / dur:.1f} | {statistics.mean(r['bytes'] for r in rs):.0f} | "
              f"{b / dur / 1000:.2f} | {b * 8 / dur / 1000:.1f} |")
        cams = {r["data"]["camera"] for r in rs}
        per_cam_kbps.append(b * 8 / dur / 1000 / max(len(cams), 1))
    if tracks:
        b = sum(wire_bytes(r) for r in tracks)
        print(f"\nMerged tracks to helmets: {len(tracks) / dur:.1f} msg/s, {b / dur / 1000:.2f} KB/s")
    if a.video_mbps and per_cam_kbps:
        k = statistics.mean(per_cam_kbps)
        print(f"\nPer camera: video {a.video_mbps:.2f} Mbit/s vs positions {k:.1f} kbit/s "
              f"-> **{a.video_mbps * 1000 / k:.0f}x less** data leaves the zone")

    # ------------------------------------------------------------ latency
    section("Latency")
    by_cam = defaultdict(list)
    infer = defaultdict(list)
    for r in det:
        d = r["data"]
        by_cam[d["camera"]].append((r["rt"] - d["ts_capture"]) * 1000)
        if d.get("infer_ms") is not None:
            infer[d["camera"]].append(d["infer_ms"])
    print("Camera frame -> coordinator (needs node clocks synced; check clock_synced in the heartbeats)\n")
    print("| Camera | n | Median (ms) | p95 (ms) | Max (ms) | Detector median (ms) |")
    print("| --- | --- | --- | --- | --- | --- |")
    for cam, v in sorted(by_cam.items()):
        print(f"| {cam} | {len(v)} | {fmt(pct(v, 50))} | {fmt(pct(v, 95))} | {fmt(max(v))} | "
              f"{fmt(pct(infer.get(cam, []), 50))} |")
    samples = [s for r in hlat for s in (r["data"] or {}).get("samples_ms", [])]
    print("\nCamera frame -> dot on the helmet screen (end to end)\n")
    if samples:
        print("| n | Median (ms) | p95 (ms) | Max (ms) |\n| --- | --- | --- | --- |")
        print(f"| {len(samples)} | {fmt(pct(samples, 50))} | {fmt(pct(samples, 95))} | {fmt(max(samples))} |")
    else:
        print("no helmet latency reports in this recording (was the helmet page open?)")

    # ------------------------------------------------------------ hand-off
    section("Hand-offs")
    hos = [e for e in events if e["data"]["type"] == "handoff"]
    if not hos:
        print("none")
    else:
        print("| Time (s) | Helmet | From | To | Max gap in helmet position around it (ms) |")
        print("| --- | --- | --- | --- | --- |")
        gaps_all = []
        for e in hos:
            d, t = e["data"], e["rt"]
            pts = sorted({(r["data"]["helmets"].get(d["helmet"]) or {}).get("pose_ts")
                          for r in tracks if t - 5 <= r["rt"] <= t + 5} - {None})
            gap = max((b - a_) for a_, b in zip(pts, pts[1:])) * 1000 if len(pts) > 1 else None
            gaps_all.append(gap)
            print(f"| {t - t0:.1f} | {d['helmet']} | {d['src']} | {d['dst']} | {fmt(gap)} |")
        g = [x for x in gaps_all if x is not None]
        if g:
            print(f"\nMedian gap {pct(g, 50):.0f} ms, worst {max(g):.0f} ms over {len(g)} hand-offs")

    # ------------------------------------------------------------ failover
    section("Failovers")
    deads = [e for e in events if e["data"]["type"] == "node_dead"]
    if not deads:
        print("none")
    else:
        print("| Time (s) | Node | Reason | Detected after (ms) | Takeover after (ms) | Total outage (ms) |")
        print("| --- | --- | --- | --- | --- | --- |")
        for e in deads:
            node, t = e["data"]["node"], e["rt"]
            before = [r["rt"] for r in det if r["data"]["node"] == node and r["rt"] <= t]
            last = max(before) if before else None
            start = next((x for x in events if x["data"]["type"] == "failover_start"
                          and x["data"]["node"] == node and x["rt"] >= t), None)
            first = None
            if start:
                sub, cams = start["data"]["substitute"], set(start["data"]["cameras"])
                first = next((r["rt"] for r in det if r["rt"] >= t and r["data"]["node"] == sub
                              and r["data"]["camera"] in cams), None)
            detect = (t - last) * 1000 if last else None
            take = (first - t) * 1000 if first else None
            total = (first - last) * 1000 if first and last else None
            print(f"| {t - t0:.1f} | {node} | {e['data'].get('reason')} | {fmt(detect)} | {fmt(take)} | {fmt(total)} |")

    # ------------------------------------------------------------ continuity
    section("Continuity of the merged feed")
    if len(tracks) > 1:
        ts = [r["rt"] for r in tracks]
        gaps = [(b - a_) * 1000 for a_, b in zip(ts, ts[1:])]
        big = [(ts[i] - t0, g) for i, g in enumerate(gaps) if g > 500]
        print(f"{len(tracks)} track updates, median interval {pct(gaps, 50):.0f} ms, "
              f"longest gap {max(gaps):.0f} ms")
        for at, g in big[:10]:
            print(f"- gap of {g:.0f} ms at {at:.1f} s")
        if not big:
            print("no gap over 500 ms: the feed never stopped")
    else:
        print("no track updates recorded")

    others = defaultdict(int)
    for e in events:
        others[e["data"]["type"]] += 1
    if others:
        section("All events")
        for k, v in sorted(others.items()):
            print(f"- {k}: {v}")


if __name__ == "__main__":
    main()
