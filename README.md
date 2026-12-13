# FogSight

Fog computing project: phones in each room act as fixed cameras, a fog zone node
(laptop) per zone runs YOLO and maps people to floor positions, a fog coordinator
merges the zones over MQTT, and a helmet phone shows everyone on a radar. Everything
runs on a local network with no internet.

```
phones (IP Webcam) -> zone node (YOLO + homography) -> coordinator (fusion, failover) -> helmet gateway -> helmet phone
                                     MQTT broker (Mosquitto) connects them all
```

## Layout

| Path | What |
| --- | --- |
| `fogsight/zone_node.py` | Zone node: cameras, YOLO, ArUco helmet marker, floor mapping |
| `fogsight/coordinator.py` | Merges zones, tracks people, heartbeat, failover, hand-off |
| `fogsight/helmet_gateway.py` | Serves the helmet page and a WebSocket |
| `fogsight/fusion.py`, `homography.py`, `camera.py`, `detector.py`, `common.py` | Shared pieces |
| `helmet/index.html` | Helmet radar app |
| `config/floorplan.yaml` | Zones, cameras, nodes, helmet, settings (one shared file) |
| `config/mosquitto.conf` | Broker config |
| `cloud/cloud_server.py` | Cloud-only baseline for the comparison |
| `tools/` | Simulator, recorder, analyzer, calibration and test tools |
| `tests/` | Unit tests |

## Install

```
pip install -r requirements.txt
python tools/prefetch.py        # download YOLO weights while you still have internet
```

Install Mosquitto 2.x and start it with `mosquitto -c config/mosquitto.conf`.

## One-click demo (control room)

Double-click `start_demo.bat`, or:

    python tools/demo.py                 # live: A1 = webcam 1, B1 = webcam 0
    python tools/demo.py --a1 0 --b1 1   # swap the cameras (index or IP Webcam URL)
    python tools/demo.py --sim           # no cameras: simulated people

It starts the broker (if none runs), the coordinator, the helmet gateway and both
zone nodes, then opens the control room at http://localhost:8100 : both cameras
with YOLO boxes, the floor map, node status, MQTT messages per second, latency
and the failover / hand-off events. The Crash and Restart buttons kill and restart
a zone node, to show failover live. Ctrl+C stops everything. Logs: `runs/demo/`.

## Run with no hardware (one laptop)

```
python tools/run_sim.py --kill node-a --kill-at 30 --revive-at 60
```

Open http://localhost:8000/?helmet=H1 to see the radar.

Record and analyze a run:

```
python tools/record.py --duration 60
python tools/analyze.py runs/run-<time>.jsonl
```

## Run with real cameras

1. Set each phone's IP Webcam URL in `config/floorplan.yaml`.
2. Calibrate each camera: `python tools/calibrate.py --camera A1`.
3. Start the coordinator: `python -m fogsight.coordinator`.
4. Start a zone node per laptop: `python -m fogsight.zone_node --node node-a --show`.
5. Start the gateway: `python -m fogsight.helmet_gateway --https` (make the certificate with `tools/make_cert.py`).

## Tests

```
python -m pytest -q
```

## Demo videos

Recordings of the live system are in [`demo/`](demo/):

- [`FogSight_demo.mp4`](demo/FogSight_demo.mp4): full demo run (about 1 min 33 s)
- [`FogSight_demo_cut.mp4`](demo/FogSight_demo_cut.mp4): edited cut (about 1 min 30 s)
- [`FogSight_demo2.mp4`](demo/FogSight_demo2.mp4): second run (about 59 s)

## Status

- Tested: unit tests, the full simulated system (failover in about 3.4 s, hand-offs, continuous feed), the helmet page in a browser, and the real YOLO zone node on still images.
- Not tested yet: real phones, the offline router, two laptops, a real helmet phone (compass, HTTPS), and the cloud VM.
- To do: setup, experiment and troubleshooting guides.
