# FogSight – Cheat Sheet

## One sentence
Fixed phone cameras + laptop fog nodes find people, turn them into floor positions in metres, and show them on a firefighter's helmet radar — even behind walls — in ~0.2 s, with no internet.

## Architecture (4 layers)
| Layer | Device | Job |
|---|---|---|
| Edge | Camera phones (Iriun / IP Webcam) | Stream video only |
| Fog 1 | Zone-node laptop (`zone_node.py`) | YOLOv8n + homography → people in metres |
| Fog 2 | Coordinator (`coordinator.py`) | Merge zones, heartbeat, failover, hand-off, clock sync |
| Edge | Helmet phone (`helmet_gateway.py`, HTTPS :8443) | Radar page |
| Cloud | — | Only for latency comparison. Not needed. |

## Why fog (memorise 5 words: Speed, Offline, Bandwidth, Privacy, Failover)
- **Speed:** 205 ms median camera→helmet. Cloud adds internet round trip.
- **Offline:** works with zero internet (fires cut networks).
- **Bandwidth:** 6.2 KB/s positions instead of MB/s video.
- **Privacy:** video never leaves the zone laptop.
- **Failover:** a dead node is replaced in 3.4 s.

## MQTT
- Broker: **amqtt**, port **1883**, local Wi-Fi. Client lib: **paho-mqtt**.
- **Publish/subscribe:** nodes never talk directly; they post to topics, broker delivers.
- **QoS 0** = fast data (detections, tracks). Lost one replaced 0.1 s later.
- **QoS 1** = must arrive (status, assign, events).
- **Retain** = broker keeps last value; late joiner gets status at once.
- **Last Will (LWT)** = message broker publishes when a node disconnects badly → "offline".

| Topic | From → To | What |
|---|---|---|
| `fogsight/zone/{zone}/detections` | zone node → coordinator | people in metres |
| `fogsight/floor/tracks` | coordinator → helmet | merged map, 10/s |
| `fogsight/node/{node}/health` | node → coordinator | heartbeat 1 s |
| `fogsight/node/{node}/status` | node / LWT → coordinator | online / offline |
| `fogsight/node/{node}/assign` | coordinator → node | take / release cameras |
| `fogsight/events` | coordinator → helmet | failover, hand-off |
| `fogsight/time/req`, `time/resp/{client}` | node ↔ coordinator | clock sync |

## Failover (5 steps)
1. Each node sends heartbeat every **1 s**.
2. No beat for **3 s** (or Last Will fires) → node dead.
3. Coordinator picks a live node.
4. Sends `take` on `node/{id}/assign`.
5. New node streams that room. **Detect 3.2 s + takeover 0.13 s = 3.4 s outage.**

## Homography (pixels → metres)
- YOLO box → take **bottom-middle = feet**.
- 4 known floor points (A4 papers, 1 m square) + 4 image clicks → 3×3 matrix **H**.
- `[x, y, 1] ∝ H · [u, v, 1]`. Calibration once per fixed camera. Our RMSE: 0.
- Why feet? Feet touch the floor, the floor is a flat plane → homography is exact there.

## Radar colours
- **Blue + arrow** = firefighter (helmet, ArUco marker id 7)
- **Green** = same room
- **Orange** = behind a wall (X-ray)
- Number = distance in metres from firefighter

## Real numbers (live run, 3 min, n = 1851)
| Metric | Value |
|---|---|
| End-to-end median / p95 / max | 205 / 279 / 536 ms |
| Camera A1 → coordinator | 154 ms median, p95 200 |
| Camera B1 → coordinator | 157 ms median, p95 327 |
| YOLO per frame | ~110 ms (biggest cost) |
| Feed | 10 msg/s, 6.24 KB/s, longest gap 112 ms |

## Simulation numbers
- Failover outage **3.4 s**. Hand-off gap median **200 ms**, worst 800 ms.
- Simulated end-to-end median 117 ms, p95 169 ms. **8/8 unit tests** pass. YOLO 5/5 people in test images.

## Likely questions → short answers
- **Why not cloud?** Fire = no internet; round trip slow; video upload heavy; privacy. Fog keeps all 5 benefits.
- **Why not one server?** Single point of failure + CPU overload. We split per zone, with failover.
- **Why MQTT, not HTTP/REST?** Push not polling, tiny headers, built-in Last Will for crash detection, QoS levels, decoupled pub/sub.
- **Why YOLOv8n?** Nano = fastest version, runs on a laptop CPU (~110 ms).
- **Why fixed cameras, not helmet camera?** Helmet sees only its own view; fixed cameras see other rooms → X-ray. Also homography needs a fixed camera.
- **What if the coordinator dies?** Single coordinator in our demo = known limit; design allows a standby coordinator (same failover idea). Zone data still produced.
- **What if the broker dies?** Same: it is a single point today; fix = broker bridge / second broker.
- **How accurate is the position?** Calibration RMSE 0 on the paper points; error grows far from the papers and when feet are hidden. ~tens of cm near the square.
- **How do you know which dot is the firefighter?** ArUco marker id 7 on the chest; or tap on Map view.
- **How is latency measured?** Timestamp at camera frame, timestamp at helmet; clocks synced with coordinator (`time/req`).
- **Smoke?** Not tested. Real use needs thermal cameras; architecture stays the same.
- **Scalability?** Add a zone = add a laptop + subscribe to the broker. No code change elsewhere.
- **Security?** Local network only; helmet uses HTTPS. MQTT auth/TLS = next step.
- **Why is the compass off?** Phone compass needs HTTPS + a real phone; laptop has no compass.

## Honest limits
- Phone camera B1 not truly calibrated yet.
- Marker + compass not yet tested live.
- No smoke / thermal test. Single broker + coordinator.
