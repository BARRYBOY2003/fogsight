"""One click demo: starts every FogSight part and opens the control room.

    python tools/demo.py                     # live: real cameras A1 + B1
    python tools/demo.py --sim               # no cameras: simulated people
    python tools/demo.py --a1 1 --b1 0       # pick the webcam index (or URL) of each camera

It starts, in order: the MQTT broker (if none is running), the coordinator, the helmet
gateway, one zone node per zone, then the control room at http://localhost:8100 .
The control room shows both cameras, the floor map, the live numbers, the events,
and has buttons to crash and restart a zone node (to show failover).
Ctrl+C (or closing the window) stops everything. Logs go to runs/demo/.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from pathlib import Path

import yaml
from aiohttp import WSMsgType, web

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fogsight.common import Topics, load_config, make_client, on_connect_do, start_client  # noqa: E402

DEMO_DIR = ROOT / "runs" / "demo"
PREVIEW_DIR = DEMO_DIR / "preview"
PAGE = ROOT / "dashboard" / "index.html"
PY = sys.executable


def port_open(host: str, port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def lan_ip() -> str:
    """This laptop's Wi-Fi address (no packet is sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


class Proc:
    """One child program with its own log file."""

    def __init__(self, name: str, args: list[str], env: dict | None = None):
        self.name, self.args, self.env = name, args, env
        self.p: subprocess.Popen | None = None

    def start(self) -> None:
        if self.alive():
            return
        log = open(DEMO_DIR / f"{self.name}.log", "a", encoding="utf-8")
        log.write(f"\n===== start {time.strftime('%H:%M:%S')}: {' '.join(self.args)}\n")
        log.flush()
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        self.p = subprocess.Popen(self.args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                  creationflags=flags,
                                  env={**os.environ, **self.env} if self.env else None)

    def alive(self) -> bool:
        return self.p is not None and self.p.poll() is None

    def crash(self) -> None:
        """Hard kill, like pulling the power: no goodbye message, the broker fires the Last Will."""
        if self.alive():
            self.p.kill()
            self.p.wait(5)

    def stop(self) -> None:
        if self.alive():
            self.p.terminate()
            try:
                self.p.wait(5)
            except subprocess.TimeoutExpired:
                self.p.kill()


class Monitor:
    """Listens to every FogSight topic and keeps the numbers the control room shows."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.msgs = deque()                # (time, bytes, topic kind)
        self.latency = deque(maxlen=60)    # camera -> coordinator -> here, ms
        self.tracks: dict | None = None
        self.health: dict[str, dict] = {}
        self.status: dict[str, str] = {}
        self.events = deque(maxlen=30)
        self.listeners: list = []          # callbacks for pushing to pages
        self.c = make_client(f"control-room-{int(time.time())}")
        self.c.on_message = self._on_msg

    def start(self) -> None:
        on_connect_do(self.c, lambda: self.c.subscribe(Topics.ALL, qos=1), "control-room")
        start_client(self.c, self.cfg)

    def _on_msg(self, client, userdata, msg) -> None:
        now = time.time()
        parts = msg.topic.split("/")
        kind = parts[1] if len(parts) > 1 else "?"
        try:
            d = json.loads(msg.payload)
        except ValueError:
            d = None
        push = None
        with self.lock:
            self.msgs.append((now, len(msg.payload) + len(msg.topic) + 4, kind))
            while self.msgs and now - self.msgs[0][0] > 2.0:
                self.msgs.popleft()
            if d is None:
                return
            if msg.topic == Topics.TRACKS:
                self.tracks = d
                if d.get("src_ts"):
                    ms = (now - d["src_ts"]) * 1000
                    if 0 <= ms < 5000:
                        self.latency.append(ms)
            elif kind == "node" and parts[-1] == "health":
                self.health[parts[2]] = {**d, "_rt": now}
            elif kind == "node" and parts[-1] == "status":
                self.status[parts[2]] = d.get("status", "?")
            elif msg.topic in (Topics.COORDINATOR_STATUS, Topics.GATEWAY_STATUS):
                self.status[parts[1]] = d.get("status", "?")
            elif msg.topic == Topics.EVENTS:
                d["_rt"] = now
                self.events.append(d)
                push = {"type": "event", "data": d}
        if push:
            for fn in list(self.listeners):
                fn(push)
        if kind in ("zone", "floor", "node", "events"):
            for fn in list(self.listeners):
                fn({"type": "pulse", "kind": kind})

    def snapshot(self) -> dict:
        now = time.time()
        with self.lock:
            recent = [m for m in self.msgs if now - m[0] <= 1.0]
            lat = list(self.latency)[-20:]
            per_kind: dict[str, int] = {}
            for m in recent:
                per_kind[m[2]] = per_kind.get(m[2], 0) + 1
            return {
                "type": "state",
                "msgs_per_s": len(recent),
                "kb_per_s": round(sum(m[1] for m in recent) / 1024, 2),
                "per_kind": per_kind,
                "latency_ms": round(statistics.median(lat)) if lat else None,
                "tracks": self.tracks,
                "health": {n: {**h, "age": round(now - h["_rt"], 1)} for n, h in self.health.items()},
                "status": dict(self.status),
            }


class Demo:
    def __init__(self, a):
        self.a = a
        self.cfg_path = ROOT / "config" / "floorplan.yaml"
        base = load_config(self.cfg_path)
        if not a.sim:
            self.cfg_path = self._live_config(base)
        self.cfg = load_config(self.cfg_path)
        self.procs: dict[str, Proc] = {}
        self.broker: Proc | None = None
        self.monitor = Monitor(self.cfg)
        self.https = (ROOT / "config" / "certs" / "helmet.crt").exists() and not a.http

    def _live_config(self, base: dict) -> Path:
        """Copy of floorplan.yaml with only the demo cameras, so the nodes do not wait on phones
        that are not there. Every node knows every camera source, so failover can open them."""
        raw = yaml.safe_load(self.cfg_path.read_text(encoding="utf-8"))
        self.sources = {"A1": self.a.a1, "B1": self.a.b1}
        for zid, z in raw["zones"].items():
            z["cameras"] = {c: v for c, v in z.get("cameras", {}).items() if c in self.sources}
        if not self.a.full:
            # Two YOLO processes share this laptop: smaller images and fewer frames per
            # second keep the demo smooth on a CPU. --full keeps floorplan.yaml as it is.
            st = raw.setdefault("settings", {})
            st["imgsz"] = min(int(st.get("imgsz", 640)), 480)
            st["detect_fps"] = min(float(st.get("detect_fps", 10)), 5)
            st["cover_fps"] = min(float(st.get("cover_fps", 5)), 3)
        p = DEMO_DIR / "demo-floorplan.yaml"
        p.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        return p

    def node_args(self, node: str) -> list[str]:
        cfgarg = ["--config", str(self.cfg_path)]
        if self.a.sim:
            # Same seed in every process = the same simulated people (positions come from the
            # shared clock), each process only reports its own zone, like a real zone node.
            return [PY, str(ROOT / "tools" / "simulate.py"), *cfgarg, "--nodes", node, "--seed", "7"]
        args = [PY, "-m", "fogsight.zone_node", "--node", node, *cfgarg, "--preview", str(PREVIEW_DIR)]
        for cam, src in self.sources.items():
            args += ["--source", f"{cam}={src}"]
        if self.a.show:
            args.append("--show")
        return args

    def start_all(self) -> None:
        DEMO_DIR.mkdir(parents=True, exist_ok=True)
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        for f in PREVIEW_DIR.glob("*.jpg"):
            f.unlink(missing_ok=True)
        b = self.cfg["broker"]
        if port_open(b["host"], int(b.get("port", 1883))):
            print("broker: already running")
        else:
            exe = shutil.which("amqtt")
            mosq = shutil.which("mosquitto")
            if exe:
                self.broker = Proc("broker", [exe])
            elif mosq:
                self.broker = Proc("broker", [mosq, "-c", str(ROOT / "config" / "mosquitto.conf")])
            else:
                raise SystemExit("No MQTT broker found. Install one:  pip install amqtt")
            self.broker.start()
            for _ in range(40):
                if port_open(b["host"], int(b.get("port", 1883))):
                    break
                time.sleep(0.25)
            print("broker: started")
        cfgarg = ["--config", str(self.cfg_path)]
        self.procs["coordinator"] = Proc("coordinator", [PY, "-m", "fogsight.coordinator", *cfgarg])
        gw = [PY, "-m", "fogsight.helmet_gateway", *cfgarg] + (["--https"] if self.https else [])
        self.procs["gateway"] = Proc("gateway", gw)
        self.procs["coordinator"].start()
        self.procs["gateway"].start()
        time.sleep(1.0)
        for node in self.cfg["nodes"]:
            # Each node gets its share of the CPU cores, so the two YOLOs do not fight.
            threads = str(max(1, (os.cpu_count() or 4) // 2 // len(self.cfg["nodes"])))  # physical cores / nodes
            env = None if self.a.sim else {"OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads}
            self.procs[node] = Proc(node, self.node_args(node), env)
            self.procs[node].start()
        self.monitor.start()

    def stop_all(self) -> None:
        for name in reversed(list(self.procs)):
            self.procs[name].stop()
        if self.broker:
            self.broker.stop()

    def helmet_url(self, host: str) -> str:
        return f"https://{host}:8443/?helmet=H1" if self.https else f"http://{host}:8000/?helmet=H1"

    # ------------------------------------------------------------------ web
    async def page(self, request):
        return web.FileResponse(PAGE, headers={"Cache-Control": "no-store"})

    async def cam(self, request):
        f = PREVIEW_DIR / f"{request.match_info['cam']}.jpg"
        for _ in range(3):
            try:
                return web.Response(body=f.read_bytes(), content_type="image/jpeg",
                                    headers={"Cache-Control": "no-store"})
            except PermissionError:
                await asyncio.sleep(0.02)
            except FileNotFoundError:
                break
        return web.Response(status=404)

    async def node_action(self, request):
        node, action = request.match_info["node"], request.match_info["action"]
        p = self.procs.get(node)
        if p is None or node not in self.cfg["nodes"]:
            return web.json_response({"ok": False, "error": "unknown node"}, status=404)
        if action == "crash":
            await asyncio.to_thread(p.crash)
        elif action == "start":
            p.start()
        else:
            return web.json_response({"ok": False, "error": "unknown action"}, status=400)
        print(f"control room: {action} {node}")
        return web.json_response({"ok": True})

    def site(self) -> dict:
        ip = lan_ip()
        return {
            "type": "config", "mode": "sim" if self.a.sim else "live",
            "zones": {z: {"name": v["name"], "rect": v["rect"], "cameras": list(v["cameras"])}
                      for z, v in self.cfg["zones"].items()},
            "nodes": {n: v["zone"] for n, v in self.cfg["nodes"].items()},
            "helmet_url": self.helmet_url(ip), "ip": ip,
        }

    async def ws(self, request):
        ws = web.WebSocketResponse(heartbeat=5.0)
        await ws.prepare(request)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue(maxsize=200)

        def push(d):
            loop.call_soon_threadsafe(lambda: queue.full() or queue.put_nowait(d))

        self.monitor.listeners.append(push)
        await ws.send_json(self.site())
        with self.monitor.lock:
            past = list(self.monitor.events)
        for e in past:
            await ws.send_json({"type": "event", "data": e})

        async def sender():
            last = 0.0
            while not ws.closed:
                try:
                    d = await asyncio.wait_for(queue.get(), 0.1)
                    await ws.send_json(d)
                except asyncio.TimeoutError:
                    pass
                if time.time() - last >= 0.1:
                    last = time.time()
                    snap = self.monitor.snapshot()
                    snap["procs"] = {n: p.alive() for n, p in self.procs.items()}
                    await ws.send_json(snap)

        task = asyncio.ensure_future(sender())
        try:
            async for m in ws:
                if m.type == WSMsgType.ERROR:
                    break
        finally:
            task.cancel()
            self.monitor.listeners.remove(push)
        return ws

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/", self.page)
        app.router.add_get("/ws", self.ws)
        app.router.add_get("/cam/{cam}.jpg", self.cam)
        app.router.add_post("/api/{node}/{action}", self.node_action)
        return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="simulated people, no cameras")
    ap.add_argument("--a1", default="1", help="camera A1 source: webcam index or URL (default 1)")
    ap.add_argument("--b1", default="0", help="camera B1 source: webcam index or URL (default 0)")
    ap.add_argument("--show", action="store_true", help="also open the OpenCV camera windows")
    ap.add_argument("--http", action="store_true", help="helmet page over plain HTTP :8000")
    ap.add_argument("--port", type=int, default=8100, help="control room port (default 8100)")
    ap.add_argument("--full", action="store_true",
                    help="full YOLO settings from floorplan.yaml (default: lighter, for a CPU)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    demo = Demo(a)
    if port_open("127.0.0.1", a.port):
        raise SystemExit(f"Port {a.port} is busy: is a demo already running?")
    demo.start_all()
    url = f"http://localhost:{a.port}/"
    print("\n" + "=" * 60)
    print(f"  FogSight demo running ({'simulation' if a.sim else 'live cameras'})")
    print(f"  Control room : {url}")
    print(f"  Helmet radar : {demo.helmet_url(lan_ip())}   (open on the phone)")
    print(f"  Logs         : {DEMO_DIR}")
    print("  Stop         : Ctrl+C")
    print("=" * 60 + "\n")
    if not a.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    try:
        web.run_app(demo.app(), host="0.0.0.0", port=a.port, print=None, access_log=None)
    finally:
        print("stopping everything ...")
        demo.stop_all()


if __name__ == "__main__":
    main()
