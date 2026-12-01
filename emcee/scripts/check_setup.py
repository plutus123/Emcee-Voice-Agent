"""Pre-flight check for show day. Run it at the venue after connecting to the venue network, from
the emcee folder (it switches to the project's .venv Python by itself):

    python3 scripts/check_setup.py

Checks: keys present, LiveKit Cloud reachable + credentials valid, the agent worker is registered
(optional), OpenAI models reachable, the ElevenLabs key and its characters left this month,
event.yaml parses, local models downloaded. Never prints secrets, and spends no ElevenLabs characters.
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

import asyncio
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from cohost.config import Settings, load_event  # noqa: E402

OK, WARN, FAIL = "\033[32mOK  \033[0m", "\033[33mWARN\033[0m", "\033[31mFAIL\033[0m"
problems = 0


def report(status: str, what: str, detail: str = "") -> None:
    global problems
    if status == FAIL:
        problems += 1
    print(f"  {status} {what}" + (f" — {detail}" if detail else ""))


async def check_livekit(settings: Settings) -> None:
    from livekit import api

    t = time.monotonic()
    lk = None
    try:
        lk = api.LiveKitAPI()  # raises when LIVEKIT_URL, _API_KEY or _API_SECRET is missing: a FAIL line
        rooms = await lk.room.list_rooms(api.ListRoomsRequest())
        report(OK, "LiveKit Cloud credentials", f"{len(rooms.rooms)} active room(s), {1000 * (time.monotonic() - t):.0f} ms")
        live = [r for r in rooms.rooms if r.name == settings.room]
        if live:
            parts = await lk.room.list_participants(api.ListParticipantsRequest(room=settings.room))
            agents = [p.identity for p in parts.participants if p.kind == api.ParticipantInfo.Kind.AGENT]
            report(OK if agents else WARN, f"room '{settings.room}'",
                   f"{len(parts.participants)} participant(s), Emcee {'present' if agents else 'not in room yet'}")
    except Exception as e:  # noqa: BLE001
        report(FAIL, "LiveKit Cloud credentials", f"{type(e).__name__}: {e}")
    finally:
        if lk is not None:
            await lk.aclose()


async def check_openai(settings: Settings) -> None:
    import openai

    from cohost.pipeline import OPENAI_STT_FALLBACK, OPENAI_TTS_FALLBACK

    models = [settings.llm_model, settings.stt_model, settings.tts_model]
    if settings.fallbacks:
        models += [OPENAI_STT_FALLBACK, OPENAI_TTS_FALLBACK]
    try:
        client = openai.AsyncOpenAI(max_retries=0, timeout=15)
    except Exception as e:  # noqa: BLE001 - no OPENAI_API_KEY: a FAIL line, not a traceback
        report(FAIL, "OpenAI", f"{type(e).__name__}: {str(e)[:120]}")
        return
    # "provider/model" = LiveKit Inference, "eleven_*" = ElevenLabs (check_elevenlabs)
    for model in dict.fromkeys(m for m in models if "/" not in m and not m.startswith("eleven_")):
        try:
            await client.models.retrieve(model)
            report(OK, f"OpenAI model {model}")
        except Exception as e:  # noqa: BLE001
            report(FAIL, f"OpenAI model {model}", f"{type(e).__name__}: {str(e)[:120]}")
    try:
        t = time.monotonic()
        r = await client.chat.completions.create(
            model=settings.llm_model, max_tokens=5, messages=[{"role": "user", "content": "Say: ready"}]
        )
        report(OK, "OpenAI chat round-trip", f"{1000 * (time.monotonic() - t):.0f} ms · {r.choices[0].message.content!r}")
    except Exception as e:  # noqa: BLE001
        report(FAIL, "OpenAI chat round-trip", f"{type(e).__name__}: {str(e)[:120]}")
    await client.close()


async def check_elevenlabs(settings: Settings) -> None:
    """The ElevenLabs voice: ElevenLabs accepts the key, and characters are left this month. A
    rejected key or used-up characters fail the check: Emcee would speak with Cartesia instead."""
    if not settings.tts_model.startswith("eleven_"):
        return
    key = os.environ.get("ELEVEN_API_KEY", "").strip()
    if not key:
        report(FAIL, "ELEVEN_API_KEY set", f"EMCEE_TTS_MODEL={settings.tts_model} needs it (Emcee speaks with Cartesia meanwhile)")
        return
    from cohost.pipeline import ELEVENLABS_RESERVE, elevenlabs_account

    account = await elevenlabs_account(key, timeout_s=15)
    what = f"ElevenLabs voice ({settings.tts_model})"
    if account.status == "invalid_key":  # mistyped, revoked or regenerated
        report(FAIL, what, "ElevenLabs rejects ELEVEN_API_KEY (invalid_api_key), so Emcee would speak with Cartesia. "
               "Fix the key in .env.local, then: python3 scripts/deploy_cloud.py --agent")
        return
    if account.status != "ok":  # no network, or a key without the user_read permission
        report(WARN, what, f"could not read the character balance: {account.detail}")
        return
    resets = time.strftime("%d %b", time.localtime(account.resets_unix)) if account.resets_unix else "?"
    balance = f"{account.left:,} of {account.limit:,} characters left this month (plan '{account.tier}', resets {resets})"
    if account.limit and account.left < ELEVENLABS_RESERVE:
        report(FAIL, what, f"{balance}: used up, so Emcee would speak with Cartesia. Move to a paid ElevenLabs plan")
    elif account.left < 2000:  # about 45 replies (~44 characters each)
        report(WARN, what, f"{balance}; when they run out Emcee switches to Cartesia")
    else:
        report(OK, what, balance)


async def check_inference(settings: Settings) -> None:
    """One tiny call through the LiveKit Inference gateway (speech-to-text, the voice, LLM fallback)."""
    from livekit.agents import inference, llm
    from livekit.agents.utils import http_context

    from cohost.pipeline import INFERENCE_LLM_FALLBACK

    names = [m for m in (settings.stt_model, settings.llm_model, settings.tts_model) if "/" in m]
    if not names and not settings.fallbacks:
        return
    http_context._new_session_ctx()
    try:
        t = time.monotonic()
        ctx = llm.ChatContext.empty()
        ctx.add_message(role="user", content="Say: ready")
        model = inference.LLM(INFERENCE_LLM_FALLBACK)
        text = (await model.chat(chat_ctx=ctx).collect()).text
        uses = ", ".join(names) or "fallbacks only"
        report(OK, "LiveKit Inference gateway", f"{1000 * (time.monotonic() - t):.0f} ms · {text.strip()[:20]!r} · used for {uses}")
    except Exception as e:  # noqa: BLE001
        status = FAIL if names else WARN
        report(status, "LiveKit Inference gateway", f"{type(e).__name__}: {str(e)[:150]}"
               + ("" if names else " (only the fallbacks need it)"))
    finally:
        await http_context._close_http_ctx()


def check_models() -> None:
    try:
        from livekit.plugins import silero

        silero.VAD.load()
        report(OK, "Silero VAD model")
    except Exception as e:  # noqa: BLE001
        report(FAIL, "Silero VAD model", f"{type(e).__name__}: {e}")
    try:
        from cohost.pipeline import turn_detector_ready

        ready, detail = turn_detector_ready()
        report(OK if ready else FAIL, "turn-detector model", detail or "run: python3 agent.py download-files")
    except Exception as e:  # noqa: BLE001
        report(WARN, "turn-detector model", f"could not check ({type(e).__name__}: {e})")


async def main() -> int:
    load_dotenv(ROOT / ".env.local")
    load_dotenv(ROOT / ".env")
    print("\nEmcee pre-flight\n")
    settings = Settings.from_env()
    for var in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "OPENAI_API_KEY"):
        report(OK if os.environ.get(var) else FAIL, f"{var} set")
    try:
        event = load_event(settings.event_file)
        report(OK, f"{settings.event_file.name}", f"event '{event.name}', co-host '{event.cohost_name}', "
                                                   f"{len(event.lineup)} act(s) in the running order")
        if not event.host_name:
            report(WARN, "host name", "set host.name in event.yaml so Emcee can address the host by name")
    except Exception as e:  # noqa: BLE001
        report(FAIL, "event.yaml", f"{type(e).__name__}: {e}")
    await check_livekit(settings)
    await check_openai(settings)
    await check_elevenlabs(settings)
    await check_inference(settings)
    check_models()
    print(f"\n{'All good — break a leg!' if problems == 0 else f'{problems} problem(s) found.'}\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
