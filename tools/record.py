"""Record every FogSight MQTT message to a JSON-lines file, for tools/analyze.py.

Run it on the COORDINATOR laptop: its clock is the reference all nodes sync to.
    python tools/record.py --out runs/latency-1.jsonl
    python tools/record.py --out runs/failover-1.jsonl --duration 120
Stop with Ctrl+C.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fogsight.common import Topics, load_config, make_client, on_connect_do, start_client  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--out", default=None, help="output file (default runs/run-<time>.jsonl)")
    ap.add_argument("--duration", type=float, default=None, help="stop after N seconds")
    ap.add_argument("--include-time", action="store_true", help="also record clock-sync traffic")
    a = ap.parse_args()

    cfg = load_config(a.config)
    out = Path(a.out or f"runs/run-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    f = out.open("a", encoding="utf-8")
    counts: dict[str, int] = {}

    c = make_client(f"recorder-{int(time.time())}")
    on_connect_do(c, lambda: c.subscribe(Topics.ALL, qos=1), "recorder")

    def on_message(client, userdata, msg):
        if not a.include_time and msg.topic.startswith("fogsight/time/"):
            return
        rt = time.time()
        try:
            data = json.loads(msg.payload)
        except ValueError:
            data = None
        f.write(json.dumps({"rt": round(rt, 4), "topic": msg.topic, "bytes": len(msg.payload),
                            "qos": msg.qos, "retain": bool(msg.retain), "data": data},
                           separators=(",", ":")) + "\n")
        group = "/".join(msg.topic.split("/")[:2])
        counts[group] = counts.get(group, 0) + 1

    c.on_message = on_message
    start_client(c, cfg)
    print(f"recording to {out}  (Ctrl+C to stop)")
    t0 = last = time.time()
    try:
        while True:
            time.sleep(0.5)
            f.flush()
            if time.time() - last >= 5:
                last = time.time()
                print(f"{time.time() - t0:6.0f} s  " + "  ".join(f"{k}:{v}" for k, v in sorted(counts.items())))
            if a.duration and time.time() - t0 >= a.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        c.loop_stop()
        f.close()
        print(f"saved {out}\nanalyse with:  python tools/analyze.py {out}")


if __name__ == "__main__":
    main()
