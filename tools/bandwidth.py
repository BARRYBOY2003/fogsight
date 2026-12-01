"""Bandwidth experiment: raw video from one camera vs. the positions its zone node sends.

Run while the zone node for that camera is running:
    python tools/bandwidth.py --camera A1 --seconds 30

It opens a second connection to the phone's stream and counts bytes (the zone node
keeps its own), and at the same time counts the MQTT bytes published for that camera.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fogsight.common import (Topics, cameras, load_config, make_client, on_connect_do,  # noqa: E402
                             start_client)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--camera", required=True)
    ap.add_argument("--seconds", type=float, default=30)
    a = ap.parse_args()
    cfg = load_config(a.config)
    cam = cameras(cfg)[a.camera]
    if not str(cam["url"]).startswith("http"):
        raise SystemExit("this camera is not an HTTP stream; use a phone or tools/fake_camera.py")

    video_bytes = 0
    stop = threading.Event()

    def read_video():
        nonlocal video_bytes
        with urllib.request.urlopen(cam["url"], timeout=5) as r:
            while not stop.is_set():
                chunk = r.read(65536)
                if not chunk:
                    break
                video_bytes += len(chunk)

    mqtt_bytes = mqtt_msgs = 0
    topic = Topics.detections(cam["zone"])

    def on_msg(client, userdata, msg):
        nonlocal mqtt_bytes, mqtt_msgs
        if f'"camera":"{a.camera}"' in msg.payload.decode("utf-8", "replace"):
            mqtt_bytes += len(msg.payload) + len(msg.topic) + 2 + 2  # + MQTT header, approx.
            mqtt_msgs += 1

    c = make_client(f"bw-{int(time.time())}")
    on_connect_do(c, lambda: c.subscribe(topic, qos=0), "bandwidth")
    c.on_message = on_msg
    start_client(c, cfg)
    time.sleep(1.0)

    th = threading.Thread(target=read_video, daemon=True)
    print(f"measuring {a.camera} for {a.seconds:.0f} s ...")
    t0 = time.time()
    mqtt_bytes = mqtt_msgs = 0
    th.start()
    time.sleep(a.seconds)
    stop.set()
    el = time.time() - t0
    c.loop_stop()

    v_mbps = video_bytes * 8 / el / 1e6
    p_kbps = mqtt_bytes * 8 / el / 1e3
    print(f"\nvideo stream    : {v_mbps:.2f} Mbit/s  ({video_bytes / el / 1e3:.0f} KB/s)")
    print(f"positions (MQTT): {p_kbps:.2f} kbit/s  ({mqtt_bytes / el / 1e3:.2f} KB/s, {mqtt_msgs / el:.1f} msg/s)")
    if mqtt_bytes:
        print(f"reduction       : {video_bytes / mqtt_bytes:.0f}x less data leaves the zone")
    else:
        print("no MQTT messages for this camera: is its zone node running and the camera calibrated?")
    print(f"\nfor the full report:  python tools/analyze.py <run.jsonl> --video-mbps {v_mbps:.2f}")


if __name__ == "__main__":
    main()
