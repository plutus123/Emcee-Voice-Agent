"""Shine-on stage server: serves the operator console + stage display and mints LiveKit tokens.

    python3 stage_server.py                # http://127.0.0.1:8080  (this laptop only)
    python3 stage_server.py --lan          # stage display reachable from other machines on the
                                           # venue LAN; needs EMCEE_ACCESS_KEY, URL ?key=<it>

Pages
  /console   operator console + "mic bridge" (publishes the mixer input, plays Emcee's voice)
  /stage     audience-facing display (Emcee visual + live captions)

Security model
  * The LiveKit API secret never leaves this process: browsers only receive room tokens.
  * This laptop (loopback) may mint any role. Other machines (LAN mode) need the access key and
    can only get a *stage display* token: they can watch and listen, never steer Emcee or take
    over the mic bridge. Agent dispatch is loopback-only.
  * Pages and static assets are public (they contain no secrets); every /api/* call is guarded.
"""

from __future__ import annotations

# --- project Python (the same block opens run_show.py, agent.py, stage_server.py and scripts/*.py) ---
def _use_project_python() -> None:
    """Run with the project's own Python (.venv) however this was started: `python`, `python3`,
    or a stale or missing `source .venv/bin/activate`. Nothing happens where there is no .venv
    (the LiveKit Cloud image) or when this already is that Python."""
    import os
    import shlex
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parent
    root = here if (here / "cohost").is_dir() else here.parent
    venv = root / ".venv"
    python = venv / "bin" / "python"
    if python.exists() and Path(sys.prefix).resolve() != venv.resolve() and not os.environ.get("EMCEE_REEXEC"):
        os.environ["EMCEE_REEXEC"] = "1"  # once: a broken .venv must not loop
        os.environ.pop("PYTHONHOME", None)  # another Python's home: the .venv can't start with it
        try:
            os.execv(python, [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])
        except OSError as e:
            sys.exit(f"✗ The project's Python can't start ({python}: {e.strerror}). Set it up again, then run "
                     f"this again:  cd {shlex.quote(str(root))} && python3.12 -m venv --clear .venv && "
                     ".venv/bin/python -m pip install -r requirements.txt -c constraints.txt")


if __name__ == "__main__":  # only when run as a script: importing this file never switches Python
    _use_project_python()
# --- end project Python ---

import argparse
import hmac
import ipaddress
import logging
import os
import secrets
import socket
import sys
from datetime import timedelta
from pathlib import Path

from aiohttp import web
from aiohttp.abc import AbstractAccessLogger
from dotenv import load_dotenv
from livekit import api

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env.local")
load_dotenv(ROOT / ".env")

sys.path.insert(0, str(ROOT))
from cohost.config import Settings, load_event  # noqa: E402

log = logging.getLogger("emcee.stage")
WEB = ROOT / "web"
ROOM_NAME_OK = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")
PUBLIC_PATHS = {"/", "/console", "/stage", "/healthz"}
LOCAL_HOSTNAMES = {"localhost", "127.0.0.1", "[::1]", "::1"}
LOCAL = web.RequestKey("local", bool)  # the request came from this laptop itself
MIN_KEY_LEN = 20

ROLES = {
    # role: (can_publish, can_publish_data)
    "console": (True, True),  # mic bridge + operator (this laptop only)
    "control": (False, True),  # operator-only console without mic (this laptop only)
    "stage": (False, False),  # display only
}
LIVE_JOB = {api.JobStatus.JS_PENDING, api.JobStatus.JS_RUNNING}


def _env(name: str) -> str:
    v = os.environ.get(name, "").strip()
    if not v:
        raise SystemExit(f"Missing {name}. Put it in emcee/.env.local (see .env.example).")
    return v


def _is_loopback(request: web.Request) -> bool:
    """A direct connection from this laptop. Anything that came through a proxy is not."""
    if "Forwarded" in request.headers or "X-Forwarded-For" in request.headers:
        return False
    peer = (request.remote or "").split("%")[0]
    try:
        ip = ipaddress.ip_address(peer)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


class QuietAccessLogger(AbstractAccessLogger):
    """Access log without query strings or Referer, so ?key=… never lands in the terminal."""

    def log(self, request: web.BaseRequest, response: web.StreamResponse, time: float) -> None:
        self.logger.info("%s %s %s %.0fms", request.method, request.path, response.status, time * 1000)


class StageServer:
    def __init__(self, settings: Settings, *, access_key: str | None) -> None:
        self.settings = settings
        self._key = access_key.encode("utf-8") if access_key else None
        self.lk_url = _env("LIVEKIT_URL")
        self.lk_key = _env("LIVEKIT_API_KEY")
        self.lk_secret = _env("LIVEKIT_API_SECRET")
        self._lkapi: api.LiveKitAPI | None = None

    # -- helpers ------------------------------------------------------------------------------
    @property
    def lkapi(self) -> api.LiveKitAPI:
        if self._lkapi is None:
            self._lkapi = api.LiveKitAPI(self.lk_url, self.lk_key, self.lk_secret)
        return self._lkapi

    def _room(self, value: str | None) -> str:
        room = (value or self.settings.room).strip()
        if not room or len(room) > 64 or not set(room) <= ROOM_NAME_OK:
            raise web.HTTPBadRequest(text="room must be 1-64 chars of letters, digits, - or _")
        return room

    def _key_ok(self, request: web.Request) -> bool:
        if self._key is None:
            return False
        supplied = request.query.get("key") or request.headers.get("X-Emcee-Key") or ""
        try:
            return hmac.compare_digest(supplied.encode("utf-8", "surrogateescape"), self._key)
        except (TypeError, UnicodeError):
            return False

    async def _json(self, request: web.Request) -> dict:
        if not request.can_read_body:
            return {}
        try:
            body = await request.json()
        except ValueError:
            raise web.HTTPBadRequest(text="body must be JSON") from None
        if not isinstance(body, dict):
            raise web.HTTPBadRequest(text="body must be a JSON object")
        return body

    @web.middleware
    async def guard(self, request: web.Request, handler):
        public = request.path in PUBLIC_PATHS or request.path.startswith("/static/")
        local = _is_loopback(request)
        if local:
            # DNS-rebinding guard: a loopback request must also be addressed to a local name.
            host = (request.host or "").rsplit(":", 1)[0] if not (request.host or "").startswith("[") else (
                request.host.split("]")[0] + "]"
            )
            if host not in LOCAL_HOSTNAMES:
                return web.Response(status=403, text="Forbidden host")
        elif not public and not self._key_ok(request):
            return web.Response(status=403, text="Forbidden: open the page with ?key=<EMCEE_ACCESS_KEY>")
        if request.method == "POST" and request.content_type != "application/json":
            # forces a CORS preflight for cross-site requests, which this server never approves
            return web.Response(status=415, text="Content-Type must be application/json")
        request[LOCAL] = local
        resp = await handler(request)
        resp.headers.setdefault("Cache-Control", "no-store")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        return resp

    # -- routes -------------------------------------------------------------------------------
    async def index(self, request: web.Request) -> web.StreamResponse:
        return web.FileResponse(WEB / "index.html")

    async def console(self, request: web.Request) -> web.StreamResponse:
        return web.FileResponse(WEB / "console.html")

    async def stage(self, request: web.Request) -> web.StreamResponse:
        return web.FileResponse(WEB / "stage.html")

    async def config(self, request: web.Request) -> web.Response:
        event = load_event(self.settings.event_file)
        return web.json_response(
            {
                "room": self.settings.room,
                "agent_name": self.settings.agent_name,
                "mic_identity": self.settings.mic_identity,
                "event": event.public_dict(),
                "local": bool(request.get(LOCAL)),
            }
        )

    async def token(self, request: web.Request) -> web.Response:
        body = await self._json(request)
        role = str(body.get("role", "stage"))
        if role not in ROLES:
            raise web.HTTPBadRequest(text=f"role must be one of {sorted(ROLES)}")
        local = bool(request.get(LOCAL))
        if role != "stage" and not local:
            raise web.HTTPForbidden(text="the operator console only works on the show laptop itself")
        # Other machines may only watch the show room, and never bring an agent into a room.
        room = self._room(body.get("room")) if local else self.settings.room
        can_publish, can_data = ROLES[role]
        identity = self.settings.mic_identity if role == "console" else f"{role}-{secrets.token_hex(3)}"
        name = {"console": "Mic bridge", "control": "Operator", "stage": "Stage display"}[role]

        grants = api.VideoGrants(
            room_join=True,
            room=room,
            can_publish=can_publish,
            can_publish_sources=["microphone"] if can_publish else [],
            can_subscribe=True,
            can_publish_data=can_data,
            can_update_own_metadata=False,  # the emcee.role attribute below must not be forgeable
        )
        tok = (
            api.AccessToken(self.lk_key, self.lk_secret)
            .with_identity(identity)
            .with_name(name)
            .with_attributes({"emcee.role": role})
            .with_ttl(timedelta(hours=12))
            .with_grants(grants)
        )
        # LiveKit applies a room config only when a join creates the room, so every page carries the
        # timeouts (a room a LAN display created first would close ~20 s after the last page left).
        # Pages on this laptop also bring Emcee along; if a LAN display creates the room first, the
        # console's auto-summon brings Emcee in.
        tok = tok.with_room_config(
            api.RoomConfiguration(
                agents=[api.RoomAgentDispatch(agent_name=self.settings.agent_name)] if local else [],
                departure_timeout=180,  # survive a console reload or a short Wi-Fi drop
                empty_timeout=900,
            )
        )
        return web.json_response({"url": self.lk_url, "token": tok.to_jwt(), "identity": identity, "room": room})

    async def ensure_agent(self, request: web.Request) -> web.Response:
        """Dispatch Emcee into the room if no agent participant (and no pending dispatch) exists."""
        if not request.get(LOCAL):
            raise web.HTTPForbidden(text="only the show laptop can summon Emcee")
        body = await self._json(request)
        room = self._room(body.get("room"))
        try:
            parts = await self.lkapi.room.list_participants(api.ListParticipantsRequest(room=room))
            agents = [p.identity for p in parts.participants if p.kind == api.ParticipantInfo.Kind.AGENT]
            if agents:
                return web.json_response({"ok": True, "agent_present": True, "agents": agents, "dispatched": False})
            existing = await self.lkapi.agent_dispatch.list_dispatch(room_name=room)
            mine = [d for d in existing if d.agent_name == self.settings.agent_name]
            # a dispatch whose job is still pending/running means Emcee is on its way already
            if any(j.state.status in LIVE_JOB for d in mine for j in d.state.jobs):
                return web.json_response({"ok": True, "agent_present": False, "dispatched": False, "pending": True})
            await self.lkapi.agent_dispatch.create_dispatch(
                api.CreateAgentDispatchRequest(agent_name=self.settings.agent_name, room=room)
            )
            return web.json_response({"ok": True, "agent_present": False, "dispatched": True})
        except Exception as e:  # noqa: BLE001
            log.warning("ensure-agent failed: %s", e)
            return web.json_response({"ok": False, "error": f"{type(e).__name__}: {e}"}, status=502)

    async def healthz(self, request: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    async def on_cleanup(self, app: web.Application) -> None:
        if self._lkapi is not None:
            await self._lkapi.aclose()

    def build_app(self) -> web.Application:
        app = web.Application(middlewares=[self.guard], client_max_size=64 * 1024)
        app.add_routes(
            [
                web.get("/", self.index),
                web.get("/console", self.console),
                web.get("/stage", self.stage),
                web.get("/api/config", self.config),
                web.post("/api/token", self.token),
                web.post("/api/ensure-agent", self.ensure_agent),
                web.get("/healthz", self.healthz),
                web.static("/static", WEB, show_index=False),
            ]
        )
        app.on_cleanup.append(self.on_cleanup)
        return app


def _lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=int(os.environ.get("EMCEE_STAGE_PORT", "8080")))
    parser.add_argument("--lan", action="store_true", help="serve the stage display to the venue LAN (needs EMCEE_ACCESS_KEY)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    access_key = os.environ.get("EMCEE_ACCESS_KEY", "").strip() or None
    if access_key and (not access_key.isascii() or len(access_key) < MIN_KEY_LEN):
        raise SystemExit(f"EMCEE_ACCESS_KEY must be at least {MIN_KEY_LEN} plain ASCII characters "
                         "(e.g. the output of: python3 -c 'import secrets; print(secrets.token_urlsafe(24))').")
    if args.lan and not access_key:
        raise SystemExit("--lan needs EMCEE_ACCESS_KEY in .env.local "
                         "(e.g. python3 -c 'import secrets; print(secrets.token_urlsafe(24))').")
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    server = StageServer(Settings.from_env(), access_key=access_key)

    print("\n  Shine-on stage server")
    print(f"  Console (this laptop):  http://localhost:{args.port}/console")
    print(f"  Stage display:          http://localhost:{args.port}/stage")
    if args.lan:
        print(f"  From another machine:   http://{_lan_ip()}:{args.port}/stage?key=<EMCEE_ACCESS_KEY>")
    print()
    web.run_app(server.build_app(), host=host, port=args.port, print=None, access_log_class=QuietAccessLogger)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
