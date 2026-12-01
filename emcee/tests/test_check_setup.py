"""scripts/check_setup.py's ElevenLabs check, against a local fake of ElevenLabs' account
endpoint (GET /v1/user/subscription). Nothing real is called and no characters are spent."""

import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest
import pytest_asyncio
from aiohttp import web

from cohost import pipeline
from cohost.config import Settings

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("check_setup", ROOT / "scripts" / "check_setup.py")
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)  # importing it loads no .env file: main() does

INVALID_KEY = {"detail": {"type": "authentication_error", "code": "invalid_api_key",
                          "message": "API key is invalid.", "status": "invalid_api_key"}}


def balance(used: int, limit: int = 10_000) -> dict:
    return {"tier": "free", "character_count": used, "character_limit": limit, "next_character_count_reset_unix": 0}


@pytest_asyncio.fixture
async def account(monkeypatch):
    """The fake account endpoint answers with answer["status"] / answer["body"]."""
    answer: dict = {"status": 200, "body": balance(619)}

    async def subscription(request: web.Request) -> web.Response:
        assert request.headers.get("xi-api-key") == "el-test"
        return web.json_response(answer["body"], status=answer["status"])

    app = web.Application()
    app.router.add_get("/v1/user/subscription", subscription)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    monkeypatch.setattr(pipeline, "ELEVENLABS_API", f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1")
    monkeypatch.setenv("ELEVEN_API_KEY", "el-test")
    monkeypatch.setattr(cs, "problems", 0)
    yield answer
    await runner.cleanup()


def eleven(**overrides) -> Settings:
    return replace(Settings.from_env(), tts_model="eleven_v4_turbo", **overrides)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401])  # ElevenLabs answers 400 now, 401 before
async def test_a_rejected_key_fails_the_preflight(account, capsys, status):
    account.update(status=status, body=INVALID_KEY)
    await cs.check_elevenlabs(eleven())
    out = capsys.readouterr().out
    assert cs.problems == 1 and "FAIL" in out and "invalid_api_key" in out  # before: WARN, "All good"


@pytest.mark.asyncio
@pytest.mark.parametrize("status, body", [(401, {"detail": {"status": "missing_permissions"}}), (500, {"detail": "oops"})])
async def test_other_account_answers_only_warn(account, capsys, status, body):
    account.update(status=status, body=body)
    await cs.check_elevenlabs(eleven())
    out = capsys.readouterr().out
    assert cs.problems == 0 and "WARN" in out and "could not read the character balance" in out


@pytest.mark.asyncio
async def test_no_network_only_warns(account, capsys, monkeypatch):
    monkeypatch.setattr(pipeline, "ELEVENLABS_API", "http://127.0.0.1:9/v1")  # nothing listens there
    await cs.check_elevenlabs(eleven())
    assert cs.problems == 0 and "WARN" in capsys.readouterr().out


@pytest.mark.asyncio
@pytest.mark.parametrize("used, status, problems", [(619, "OK", 0), (8_500, "WARN", 0), (9_950, "FAIL", 1)])
async def test_characters_left(account, capsys, used, status, problems):
    account.update(status=200, body=balance(used))
    await cs.check_elevenlabs(eleven())
    out = capsys.readouterr().out
    assert cs.problems == problems and status in out
    assert f"{10_000 - used:,} of 10,000 characters left this month (plan 'free'" in out


@pytest.mark.asyncio
async def test_a_missing_key_fails_only_when_elevenlabs_is_the_voice(account, capsys, monkeypatch):
    monkeypatch.delenv("ELEVEN_API_KEY")
    await cs.check_elevenlabs(replace(Settings.from_env(), tts_model="cartesia/sonic-3"))
    assert cs.problems == 0 and capsys.readouterr().out == ""
    await cs.check_elevenlabs(eleven())
    assert cs.problems == 1 and "ELEVEN_API_KEY set" in capsys.readouterr().out


# -- a LiveKit or OpenAI key missing: FAIL lines and the remaining checks, not a traceback -------
# (Nothing leaves the machine: every address is a closed local port, and no .env file is loaded.)
MISSING_KEYS = ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "LIVEKIT_TOKEN", "OPENAI_API_KEY",
                "OPENAI_ADMIN_KEY", "ELEVEN_API_KEY", "EMCEE_TTS_MODEL")


@pytest.fixture
def no_keys(monkeypatch):
    for var in MISSING_KEYS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")  # nothing listens there
    monkeypatch.setenv("LIVEKIT_INFERENCE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setattr(cs, "problems", 0)
    return monkeypatch


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "OPENAI_API_KEY"])
async def test_a_missing_key_fails_its_check_instead_of_crashing(no_keys, capsys, missing):
    for var, value in {"LIVEKIT_URL": "http://127.0.0.1:9", "LIVEKIT_API_KEY": "k",
                       "LIVEKIT_API_SECRET": "s" * 32, "OPENAI_API_KEY": "sk-test"}.items():
        no_keys.setenv(var, value)
    no_keys.delenv(missing)
    settings = Settings.from_env()
    await cs.check_livekit(settings)  # before: ValueError ("url must be set" / "either token, or api_key ...")
    await cs.check_openai(settings)  # before: openai.OpenAIError ("Missing credentials ...")
    out = capsys.readouterr().out
    assert "FAIL" in out and cs.problems >= 2  # the closed port fails the other check too


@pytest.mark.asyncio
async def test_the_preflight_finishes_in_a_fresh_copy(no_keys, capsys, tmp_path):
    no_keys.setattr(cs, "ROOT", tmp_path)  # no .env.local / .env here
    assert await cs.main() == 1  # before: ValueError: url must be set, after the four "FAIL ... set" lines
    out = capsys.readouterr().out
    assert "FAIL LIVEKIT_URL set" in out.replace("\033[31m", "").replace("\033[0m", "")
    assert "problem(s) found." in out and "Silero VAD model" in out  # the later checks ran
