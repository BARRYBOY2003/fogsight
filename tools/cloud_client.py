"""Cloud-only baseline: send each camera frame to cloud/cloud_server.py and time it.
Compare with the fog path (tools/analyze.py, "camera frame -> coordinator").

    python tools/cloud_client.py --camera A1 --server http://<cloud-vm-ip>:8000 --seconds 60

Measures, per frame: grab -> result back (ms), JPEG upload size, achieved frames/s.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
import urllib.request
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fogsight.camera import CameraReader  # noqa: E402
from fogsight.common import cameras, load_config  # noqa: E402


def pct(v, p):
    s = sorted(v)
    return s[min(len(s) - 1, int(round((len(s) - 1) * p / 100)))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--camera", help="camera id from the config")
    ap.add_argument("--source", help="or any source: URL, file, webcam index")
    ap.add_argument("--server", required=True, help="e.g. http://203.0.113.10:8000")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--fps", type=float, default=10, help="target rate (stop-and-wait, so it may get less)")
    ap.add_argument("--quality", type=int, default=80)
    a = ap.parse_args()
    src = a.source or cameras(load_config(a.config))[a.camera]["url"]
    r = CameraReader("cloud", src)
    r.start()
    url = a.server.rstrip("/") + "/detect"
    rows = []
    t_start = time.time()
    last_seq = -1
    print(f"sending frames from {src} to {url} for {a.seconds:.0f} s ...")
    while time.time() - t_start < a.seconds:
        frame, ts, seq = r.latest()
        if frame is None or seq == last_seq:
            time.sleep(0.005)
            continue
        last_seq = seq
        t_grab = ts
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
        body = jpg.tobytes()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "image/jpeg"})
        t_send = time.time()
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                import json
                d = json.loads(resp.read())
        except Exception as e:  # noqa: BLE001 - report any network failure and keep going
            print(f"  request failed: {e}")
            time.sleep(0.5)
            continue
        t_back = time.time()
        rows.append({"t": round(t_send - t_start, 3), "total_ms": round((t_back - t_grab) * 1000, 1),
                     "rtt_ms": round((t_back - t_send) * 1000, 1), "server_ms": d.get("server_ms"),
                     "infer_ms": d.get("infer_ms"), "jpeg_bytes": len(body), "people": len(d.get("boxes", []))})
        wait = 1.0 / a.fps - (time.time() - t_send)
        if wait > 0:
            time.sleep(wait)
    r.stop()
    if not rows:
        raise SystemExit("no successful request")
    el = time.time() - t_start
    out = Path(f"runs/cloud-{time.strftime('%Y%m%d-%H%M%S')}.csv")
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tot = [x["total_ms"] for x in rows]
    rtt = [x["rtt_ms"] for x in rows]
    up = sum(x["jpeg_bytes"] for x in rows) * 8 / el / 1e6
    print(f"\n| Path | n | Median (ms) | p95 (ms) | Frames/s | Upload (Mbit/s) |")
    print(f"| --- | --- | --- | --- | --- | --- |")
    print(f"| cloud: frame -> result | {len(rows)} | {statistics.median(tot):.0f} | {pct(tot, 95):.0f} | "
          f"{len(rows) / el:.1f} | {up:.2f} |")
    print(f"\nnetwork round trip alone: median {statistics.median(rtt):.0f} ms; "
          f"server inference median {statistics.median([x['infer_ms'] for x in rows]):.0f} ms")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
