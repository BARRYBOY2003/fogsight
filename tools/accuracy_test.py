"""Position accuracy: one person stands on taped marks with known positions; we compare
what the system reports with the truth.

    python tools/accuracy_test.py --marks "1,1;2.5,2;4,3;6,1;8.5,3"
Only one person in view of the cameras during the test.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fogsight.common import Topics, load_config, make_client, on_connect_do, start_client  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--marks", required=True, help='"x,y;x,y;..." true positions in metres')
    ap.add_argument("--seconds", type=float, default=5, help="averaging time per mark")
    a = ap.parse_args()
    cfg = load_config(a.config)
    marks = [tuple(float(v) for v in p.split(",")) for p in a.marks.split(";") if p.strip()]
    latest = {"tracks": []}

    c = make_client(f"accuracy-{int(time.time())}")
    on_connect_do(c, lambda: c.subscribe(Topics.TRACKS), "accuracy")
    c.on_message = lambda cl, u, m: latest.update(json.loads(m.payload))
    start_client(c, cfg)

    rows = []
    for i, (mx, my) in enumerate(marks, 1):
        input(f"\nMark {i}/{len(marks)} at ({mx}, {my}) m: stand on it, then press Enter ")
        xs, ys = [], []
        t0 = time.time()
        while time.time() - t0 < a.seconds:
            time.sleep(0.1)
            near = [t for t in latest["tracks"] if math.hypot(t["x"] - mx, t["y"] - my) < 2.0]
            if near:
                t = min(near, key=lambda t: math.hypot(t["x"] - mx, t["y"] - my))
                xs.append(t["x"])
                ys.append(t["y"])
        if not xs:
            print("  nobody detected within 2 m of the mark")
            rows.append((i, mx, my, None, None, None, 0))
            continue
        ex, ey = statistics.mean(xs), statistics.mean(ys)
        err = math.hypot(ex - mx, ey - my)
        print(f"  measured ({ex:.2f}, {ey:.2f}) -> error {err * 100:.0f} cm ({len(xs)} samples)")
        rows.append((i, mx, my, round(ex, 3), round(ey, 3), round(err, 3), len(xs)))
    c.loop_stop()

    out = Path(f"runs/accuracy-{time.strftime('%Y%m%d-%H%M%S')}.csv")
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mark", "true_x", "true_y", "measured_x", "measured_y", "error_m", "samples"])
        w.writerows(rows)
    errs = [r[5] for r in rows if r[5] is not None]
    if errs:
        rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
        print(f"\nmean error {statistics.mean(errs) * 100:.0f} cm, RMSE {rmse * 100:.0f} cm, "
              f"worst {max(errs) * 100:.0f} cm over {len(errs)} marks  -> saved {out}")


if __name__ == "__main__":
    main()
