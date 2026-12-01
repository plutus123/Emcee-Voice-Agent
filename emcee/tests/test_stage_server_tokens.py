"""A6 on the laptop server: every stage_server.py token keeps a room it creates open 3 minutes, and only
pages on the laptop itself bring Emcee (a LAN stage display never does). No network: the token route
never calls LiveKit, and the aiohttp test server is local."""

import base64
import json
import sys

import pytest
from aiohttp.test_utils import TestClient, TestServer

KEY = "lan-stage-key-0123456789abcdef"
LAN = {"X-Forwarded-For": "10.0.0.5", "X-Emcee-Key": KEY}  # not loopback: needs the key, stage only


def _claims(jwt: str) -> dict:
    part = jwt.split(".")[1]
    return json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))


@pytest.fixture
def server(monkeypatch, tmp_path):
    for name, value in {
        "LIVEKIT_URL": "wss://example.livekit.cloud",
        "LIVEKIT_API_KEY": "APItestkey",
        "LIVEKIT_API_SECRET": "test-secret-test-secret-test-secret-1234",
        "EMCEE_STATE_DIR": str(tmp_path),
    }.items():
        monkeypatch.setenv(name, value)
    for name in ("EMCEE_AGENT_NAME", "EMCEE_ROOM"):
        monkeypatch.delenv(name, raising=False)
    # stage_server.py loads .env.local when imported: never the real keys into the test process
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.delitem(sys.modules, "stage_server", raising=False)
    import stage_server
    from cohost.config import Settings

    return stage_server.StageServer(Settings.from_env(), access_key=KEY)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "role", "room", "agents"),
    [
        ({}, "console", None, ["emcee"]),
        ({}, "control", None, ["emcee"]),
        ({}, "stage", None, ["emcee"]),  # the laptop's own stage page: same as before round 5
        ({}, "console", "rehearsal-1", ["emcee"]),
        (LAN, "stage", None, []),
        (LAN, "stage", "rehearsal-1", []),
    ],
)
async def test_every_stage_server_token_keeps_the_room_open(server, headers, role, room, agents):
    async with TestClient(TestServer(server.build_app())) as client:
        body = {"role": role} | ({"room": room} if room else {})
        r = await client.post("/api/token", json=body, headers=headers)
        assert r.status == 200, await r.text()
        c = _claims((await r.json())["token"])
        rc = c.get("roomConfig")
        assert rc, "no roomConfig: a room this page creates gets LiveKit's 20 s default"
        assert rc["departureTimeout"] == 180
        assert rc["emptyTimeout"] == 900
        assert [a["agentName"] for a in rc.get("agents", [])] == agents
        assert c["video"]["room"] == (room if room and not headers else "shineon-stage")


@pytest.mark.asyncio
async def test_lan_pages_still_get_no_operator_role(server):
    async with TestClient(TestServer(server.build_app())) as client:
        for role in ("console", "control"):
            r = await client.post("/api/token", json={"role": role}, headers=LAN)
            assert r.status == 403
