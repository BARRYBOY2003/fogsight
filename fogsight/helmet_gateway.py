"""Helmet gateway: serves the helmet web app and bridges it to MQTT over one WebSocket.

Run on the coordinator laptop (same clock as the coordinator):
    python -m fogsight.helmet_gateway                         # http://<laptop-ip>:8000
    python -m fogsight.helmet_gateway --https                 # https://<laptop-ip>:8443

Why a gateway instead of MQTT-over-WebSocket straight from the phone:
the compass only works on a secure page. A secure page may only open secure
WebSockets, and a self-signed certificate would then have to be accepted twice
(page + broker). Serving the page and the socket from one origin needs one exception
and no extra JavaScript library, so the helmet works with no internet at all.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import ssl
import time
from pathlib import Path

from aiohttp import WSMsgType, web

from .common import (ROOT, Topics, floor_bounds, load_config, make_client, on_connect_do,
                     publish_json, setup_logging, start_client)

HELMET_DIR = ROOT / "helmet"
CERT_DIR = ROOT / "config" / "certs"


class Client:
    def __init__(self, ws: web.WebSocketResponse, helmet: str):
        self.ws = ws
        self.helmet = helmet
        self.queue: asyncio.Queue[str] = asyncio.Queue(maxsize=1)

    def offer(self, text: str) -> None:
        """Keep only the newest frame for a slow phone: drop the old one."""
        if self.queue.full():
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self.queue.put_nowait(text)


class Gateway:
    def __init__(self, cfg: dict, log):
        self.cfg, self.log = cfg, log
        self.clients: set[Client] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.mqtt = make_client("helmet-gateway", will=(Topics.GATEWAY_STATUS, {"status": "offline"}))
        self.mqtt.on_message = self._on_mqtt

    # ---- MQTT -> phones
    def _on_connect(self) -> None:
        self.mqtt.subscribe(Topics.TRACKS, qos=0)
        self.mqtt.subscribe(Topics.EVENTS, qos=1)
        publish_json(self.mqtt, Topics.GATEWAY_STATUS, {"status": "online"}, qos=1, retain=True)

    def _on_mqtt(self, client, userdata, msg) -> None:
        kind = "tracks" if msg.topic == Topics.TRACKS else "event"
        text = '{"type":"%s","data":%s}' % (kind, msg.payload.decode("utf-8", "replace"))
        if self.loop:
            self.loop.call_soon_threadsafe(self._broadcast, text, kind)

    def _broadcast(self, text: str, kind: str) -> None:
        for c in list(self.clients):
            if kind == "event":  # events must not be dropped
                asyncio.ensure_future(self._safe_send(c, text))
            else:
                c.offer(text)

    async def _safe_send(self, c: Client, text: str) -> None:
        try:
            await c.ws.send_str(text)
        except (ConnectionError, RuntimeError):
            pass

    async def _sender(self, c: Client) -> None:
        while not c.ws.closed:
            text = await c.queue.get()
            await self._safe_send(c, text)

    # ---- phones -> MQTT
    def _site_config(self, helmet: str) -> dict:
        return {
            "type": "config", "helmet": helmet, "site": self.cfg.get("site"),
            "zones": {z: {"name": v["name"], "rect": v["rect"], "neighbors": v["neighbors"]}
                      for z, v in self.cfg["zones"].items()},
            "bounds": floor_bounds(self.cfg),
            "radar_range_m": self.cfg["settings"]["radar_range_m"],
            "heartbeat_s": self.cfg["settings"]["heartbeat_s"],
        }

    async def ws_handler(self, request: web.Request) -> web.WebSocketResponse:
        helmet = request.query.get("helmet", next(iter(self.cfg["helmets"]), "H1"))
        ws = web.WebSocketResponse(heartbeat=5.0)
        await ws.prepare(request)
        c = Client(ws, helmet)
        self.clients.add(c)
        self.log.info("helmet %s connected from %s", helmet, request.remote)
        await ws.send_json(self._site_config(helmet))
        sender = asyncio.ensure_future(self._sender(c))
        try:
            async for m in ws:
                if m.type != WSMsgType.TEXT:
                    continue
                try:
                    d = json.loads(m.data)
                except ValueError:
                    continue
                t = d.get("type")
                if t == "time_req":  # clock sync: this machine's clock = coordinator clock
                    await ws.send_json({"type": "time_resp", "t0": d.get("t0"), "ts": time.time() * 1000})
                elif t == "hb":
                    publish_json(self.mqtt, Topics.helmet(helmet, "health"),
                                 {"helmet": helmet, "ts": time.time(), "battery": d.get("battery")})
                elif t == "heading":
                    publish_json(self.mqtt, Topics.helmet(helmet, "heading"),
                                 {"helmet": helmet, "deg": d.get("deg"), "ts": time.time()})
                elif t == "manual":
                    publish_json(self.mqtt, Topics.helmet(helmet, "manual"),
                                 {"helmet": helmet, "x": d.get("x"), "y": d.get("y"), "ts": time.time()})
                elif t == "latency":
                    publish_json(self.mqtt, Topics.helmet(helmet, "latency"),
                                 {"helmet": helmet, "ts": time.time(), "samples_ms": d.get("samples_ms", []),
                                  "max_gap_ms": d.get("max_gap_ms")})
        finally:
            sender.cancel()
            self.clients.discard(c)
            self.log.info("helmet %s disconnected", helmet)
        return ws

    async def index(self, request: web.Request) -> web.FileResponse:
        return web.FileResponse(HELMET_DIR / "index.html", headers={"Cache-Control": "no-store"})

    async def on_startup(self, app: web.Application) -> None:
        self.loop = asyncio.get_running_loop()
        on_connect_do(self.mqtt, self._on_connect, "helmet-gateway")
        start_client(self.mqtt, self.cfg)

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/", self.index)
        app.router.add_get("/ws", self.ws_handler)
        app.router.add_static("/static/", HELMET_DIR)
        app.on_startup.append(self.on_startup)
        return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="path to floorplan.yaml")
    ap.add_argument("--port", type=int, help="default 8000, or 8443 with --https")
    ap.add_argument("--https", action="store_true",
                    help="serve over HTTPS with config/certs/helmet.crt (make it with tools/make_cert.py)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    log = setup_logging("gateway", a.verbose)
    cfg = load_config(a.config)
    ctx = None
    if a.https:
        crt, key = CERT_DIR / "helmet.crt", CERT_DIR / "helmet.key"
        if not crt.exists():
            raise SystemExit("No certificate. Run:  python tools/make_cert.py --ip <this laptop's IP>")
        ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ctx.load_cert_chain(crt, key)
    port = a.port or (8443 if a.https else 8000)
    log.info("helmet app: %s://<this laptop's IP>:%d/?helmet=H1", "https" if ctx else "http", port)
    web.run_app(Gateway(cfg, log).app(), host="0.0.0.0", port=port, ssl_context=ctx,
                print=None, access_log=None)


if __name__ == "__main__":
    main()
