"""scripts/simulate_host.py joins as the console (mic bridge): its token must keep a room it creates
open 3 minutes after a drop and 15 minutes empty, like the pages' tokens, and bring Emcee along.
No network: rtc.Room.connect is replaced and the token it would join with is read."""

import argparse
import base64
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from livekit import rtc

ROOT = Path(__file__).resolve().parent.parent


class _Joined(Exception):
    pass


def _claims(jwt: str) -> dict:
    part = jwt.split(".")[1]
    return json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))


@pytest.mark.asyncio
async def test_the_simulated_host_keeps_the_room_open_like_the_pages(monkeypatch):
    for name, value in {"LIVEKIT_URL": "wss://example.livekit.cloud", "LIVEKIT_API_KEY": "APItestkey",
                        "LIVEKIT_API_SECRET": "test-secret-test-secret-test-secret-1234"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("EMCEE_AGENT_NAME", raising=False)
    # simulate_host.py loads .env.local when imported: never the real keys into the test process
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    spec = importlib.util.spec_from_file_location("simulate_host_under_test", ROOT / "scripts" / "simulate_host.py")
    sim_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "simulate_host_under_test", sim_mod)
    spec.loader.exec_module(sim_mod)  # (as a module: the project-Python switch runs only for __main__)
    joined: dict = {}

    async def connect(self, url, token, *args, **kwargs):
        joined.update(url=url, token=token)
        raise _Joined

    monkeypatch.setattr(rtc.Room, "connect", connect)
    args = argparse.Namespace(room="emcee-sim-test", voice="onyx", bleed=0.0, keep_room=False)
    sim = sim_mod.Sim(args, sim_mod.Settings.from_env())
    with pytest.raises(_Joined):
        await sim.connect()
    c = _claims(joined["token"])
    assert c["video"]["room"] == "emcee-sim-test" and c["sub"] == "mic-bridge"
    rc = c["roomConfig"]
    assert rc["departureTimeout"] == 180 and rc["emptyTimeout"] == 900
    assert [a["agentName"] for a in rc["agents"]] == ["emcee"]
