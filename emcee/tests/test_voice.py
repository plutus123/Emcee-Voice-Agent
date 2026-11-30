"""Which voice each TTS provider gets (primary vs backup), the voice chain, and event.yaml's voices."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from livekit.agents import inference, tts
from livekit.plugins import elevenlabs

from cohost.config import (
    DEFAULT_CARTESIA_VOICE,
    DEFAULT_ELEVENLABS_MODEL,
    DEFAULT_ELEVENLABS_VOICE,
    EventConfig,
    Settings,
    load_event,
)
from cohost.emcee import provider_notice
from cohost.pipeline import ElevenLabsVoice, VoiceChain, build_tts, elevenlabs_voice, inference_voice, openai_voice_name

ROOT = Path(__file__).resolve().parent.parent


def settings(**overrides) -> Settings:
    return replace(Settings.from_env(), **overrides)


def test_override_names_the_primary_voice_only():
    s = settings(tts_model="cartesia/sonic-3", tts_voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc")
    event = EventConfig(voice="ash", cartesia_voice=DEFAULT_CARTESIA_VOICE)
    # Cartesia is primary: the override is a Cartesia ID, so the OpenAI backup must keep "ash"
    assert inference_voice("cartesia/sonic-3", s, event, primary=True) == "9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"
    assert openai_voice_name(s, event, primary=False) == "ash"


def test_openai_primary_uses_override_and_cartesia_backup_keeps_its_voice():
    s = settings(tts_model="gpt-4o-mini-tts", tts_voice="coral")
    event = EventConfig(voice="ash", cartesia_voice="47c38ca4-5f35-497b-b1a3-415245fb35e1")
    assert openai_voice_name(s, event, primary=True) == "coral"
    assert inference_voice("cartesia/sonic-3", s, event, primary=False) == "47c38ca4-5f35-497b-b1a3-415245fb35e1"


def test_defaults_come_from_event_yaml():
    s = settings(tts_voice="")
    event = EventConfig(voice="ash", cartesia_voice="abc")
    assert openai_voice_name(s, event, primary=True) == "ash"
    assert inference_voice("cartesia/sonic-3", s, event, primary=True) == "abc"
    # another inference provider: no Cartesia ID, the provider's default voice
    assert inference_voice("elevenlabs/eleven_flash_v2_5", s, event, primary=False) == ""


def test_event_yaml_has_all_three_voices(tmp_path):
    event = load_event(ROOT / "event.yaml")
    assert event.voice and event.cartesia_voice
    assert event.elevenlabs_voice == DEFAULT_ELEVENLABS_VOICE == "TX3LPaxmHKxFdv7VOQHJ"  # Liam
    bare = tmp_path / "event.yaml"
    bare.write_text("cohost:\n  name: Emcee\n", encoding="utf-8")
    loaded = load_event(bare)
    assert loaded.voice == "ash" and loaded.cartesia_voice == DEFAULT_CARTESIA_VOICE
    assert loaded.elevenlabs_voice == DEFAULT_ELEVENLABS_VOICE
    other = tmp_path / "other.yaml"
    other.write_text('cohost:\n  elevenlabs_voice: " iP95p4xoKVk53GoZ742B "\n', encoding="utf-8")
    assert load_event(other).elevenlabs_voice == "iP95p4xoKVk53GoZ742B"  # Chris


def test_elevenlabs_is_the_default_voice_when_its_key_is_set(monkeypatch):
    monkeypatch.delenv("EMCEE_TTS_MODEL", raising=False)
    monkeypatch.setenv("ELEVEN_API_KEY", "el-test")
    assert Settings.from_env().tts_model == DEFAULT_ELEVENLABS_MODEL == "eleven_v4_turbo"
    monkeypatch.setenv("EMCEE_TTS_MODEL", "cartesia/sonic-3")  # the override still wins
    assert Settings.from_env().tts_model == "cartesia/sonic-3"


def test_cartesia_is_the_default_voice_without_an_elevenlabs_key(monkeypatch):
    monkeypatch.delenv("EMCEE_TTS_MODEL", raising=False)
    monkeypatch.delenv("ELEVEN_API_KEY", raising=False)
    assert Settings.from_env().tts_model == "cartesia/sonic-3"
    monkeypatch.setenv("ELEVEN_API_KEY", "   ")
    assert Settings.from_env().tts_model == "cartesia/sonic-3"


def test_override_names_the_elevenlabs_voice_only_while_elevenlabs_is_primary():
    s = settings(tts_model="eleven_v4_turbo", tts_voice="IKne3meq5aSn9XLyUdCD")
    event = EventConfig(voice="ash", cartesia_voice=DEFAULT_CARTESIA_VOICE, elevenlabs_voice=DEFAULT_ELEVENLABS_VOICE)
    assert elevenlabs_voice(s, event, primary=True) == "IKne3meq5aSn9XLyUdCD"
    # the backups keep event.yaml's voices: an ElevenLabs ID means nothing to Cartesia or OpenAI
    assert inference_voice("cartesia/sonic-3", s, event, primary=False) == DEFAULT_CARTESIA_VOICE
    assert openai_voice_name(s, event, primary=False) == "ash"
    assert elevenlabs_voice(settings(tts_voice=""), event, primary=True) == DEFAULT_ELEVENLABS_VOICE
    assert elevenlabs_voice(s, event, primary=False) == DEFAULT_ELEVENLABS_VOICE


# -- the voice chain --------------------------------------------------------------------------------
@pytest.fixture
def keys(monkeypatch):
    """Dummy keys: building the chain connects to nothing."""
    for name, value in {"OPENAI_API_KEY": "sk-test", "LIVEKIT_API_KEY": "k", "LIVEKIT_API_SECRET": "s",
                        "LIVEKIT_URL": "wss://example.livekit.cloud", "ELEVEN_API_KEY": "el-test"}.items():
        monkeypatch.setenv(name, value)


def chain(bundle) -> list[str]:
    assert isinstance(bundle.tts, tts.FallbackAdapter)
    return [t.model for t in bundle.tts._tts_instances]


def test_voice_chain_is_elevenlabs_then_cartesia_then_openai(keys):
    event = EventConfig(voice="ash", cartesia_voice="cart-1", elevenlabs_voice="eleven-1")
    bundle = build_tts(settings(tts_model="eleven_v4_turbo", tts_voice="", fallbacks=True), event)
    assert chain(bundle) == ["eleven_v4_turbo", "cartesia/sonic-3", "gpt-4o-mini-tts"]
    eleven, cartesia, _ = bundle.tts._tts_instances
    assert isinstance(bundle.tts, VoiceChain)  # LiveKit's FallbackAdapter, with show-safe recovery
    assert eleven is bundle.elevenlabs_tts and isinstance(eleven, ElevenLabsVoice) and isinstance(eleven, elevenlabs.TTS)
    assert cartesia is bundle.inference_tts and isinstance(cartesia, inference.TTS)
    assert eleven._opts.voice_id == "eleven-1" and eleven._opts.encoding == "pcm_24000"
    assert eleven.sample_rate == bundle.tts.sample_rate == 24000  # no resampling
    assert bundle.tts._max_retry_per_tts == 0  # a failed sentence goes straight to the next voice
    assert bundle.primary == "elevenlabs"


def test_refresh_voice_updates_every_voice_in_the_chain(keys):
    s = settings(tts_model="eleven_v4_turbo", tts_voice="", fallbacks=True)
    bundle = build_tts(s, EventConfig(voice="ash", cartesia_voice="cart-1", elevenlabs_voice="eleven-1"))
    bundle.refresh_voice(s, EventConfig(voice="coral", cartesia_voice="cart-2", elevenlabs_voice="eleven-2"))
    assert bundle.elevenlabs_tts._opts.voice_id == "eleven-2"
    assert bundle.inference_tts._opts.voice == "cart-2"
    assert bundle.openai_voice._opts.voice == "coral"
    # EMCEE_TTS_VOICE stays on the primary (ElevenLabs) across a reload
    s = replace(s, tts_voice="IKne3meq5aSn9XLyUdCD")
    bundle.refresh_voice(s, EventConfig(voice="ash", cartesia_voice="cart-3", elevenlabs_voice="eleven-3"))
    assert bundle.elevenlabs_tts._opts.voice_id == "IKne3meq5aSn9XLyUdCD"
    assert bundle.inference_tts._opts.voice == "cart-3" and bundle.openai_voice._opts.voice == "ash"


def test_cartesia_and_openai_primaries_keep_their_two_voice_chains(keys):
    event = EventConfig()
    cartesia = build_tts(settings(tts_model="cartesia/sonic-3", tts_voice="", fallbacks=True), event)
    assert chain(cartesia) == ["cartesia/sonic-3", "gpt-4o-mini-tts"] and cartesia.elevenlabs_tts is None
    oa = build_tts(settings(tts_model="gpt-4o-mini-tts", tts_voice="", fallbacks=True), event)
    assert chain(oa) == ["gpt-4o-mini-tts", "cartesia/sonic-3"] and oa.primary == "openai"


def test_elevenlabs_without_its_key_still_speaks(keys, monkeypatch):
    monkeypatch.delenv("ELEVEN_API_KEY")
    s = settings(tts_model="eleven_v4_turbo", tts_voice="IKne3meq5aSn9XLyUdCD", fallbacks=True)
    bundle = build_tts(s, EventConfig(cartesia_voice="cart-1"))
    assert chain(bundle) == ["cartesia/sonic-3", "gpt-4o-mini-tts"]
    assert bundle.inference_tts._opts.voice == "cart-1"  # not the ElevenLabs ID meant for ElevenLabs
    bundle.refresh_voice(s, EventConfig(cartesia_voice="cart-2"))
    assert bundle.inference_tts._opts.voice == "cart-2"


def test_without_fallbacks_only_the_primary_speaks(keys):
    bundle = build_tts(settings(tts_model="eleven_v4_turbo", tts_voice="", fallbacks=False), EventConfig())
    assert bundle.tts is bundle.elevenlabs_tts


def test_console_notices_walk_down_the_voice_chain():
    a, b, c = (SimpleNamespace(model=m) for m in ("eleven_v4_turbo", "cartesia/sonic-3", "gpt-4o-mini-tts"))
    adapter = SimpleNamespace(_tts_instances=[a, b, c])

    def notice(member, available=False):
        return provider_notice("tts", adapter, SimpleNamespace(tts=member, available=available))

    assert notice(a) == "Voice: eleven_v4_turbo failed; switched to the backup (may be slower or sound different)"
    assert notice(b) == ("Voice: the backup (cartesia/sonic-3) failed too; switched to the next backup "
                         "(may be slower or sound different)")
    assert notice(c) == "Voice: the backup (gpt-4o-mini-tts) failed too; check the venue internet"
    assert notice(a, available=True) == "Voice: eleven_v4_turbo is working again"
    two = SimpleNamespace(_stt_instances=[a, b])  # speech-to-text and the LLM have two members
    assert provider_notice("stt", two, SimpleNamespace(stt=b, available=False)).endswith("check the venue internet")


# -- lineup sent by the hosted console (Reload show notes) ---------------------------------------
from cohost.config import MAX_LINEUP, parse_lineup  # noqa: E402


def test_parse_lineup_validates_like_event_yaml():
    lineup = parse_lineup(["  Solo Act ", {"name": "Duo", "act": "dance", "notes": "n"}, {"act": "nameless"}, 7, None,
                           {"name": "x" * 500}])
    assert [p.name for p in lineup] == ["Solo Act", "Duo", "x" * 120]
    assert lineup[1].act == "dance"
    assert parse_lineup("not a list") == [] and parse_lineup({"name": "a"}) == []
    assert len(parse_lineup([f"Act {i}" for i in range(500)])) == MAX_LINEUP


# -- Cartesia gets short opening sentences right away (latency) ---------------------------------
def test_cartesia_releases_a_short_opener_before_the_reply_ends():
    import asyncio

    import cohost.pipeline  # noqa: F401  (installs the tokenizer override)
    from livekit.agents.tts import _provider_format

    async def run() -> list[tuple[int, str]]:
        stream = _provider_format.sentence_tokenizer("cartesia", expressive=False).stream()
        text = "Absolutely, it was! The Starlight Movers lit up the stage tonight."
        chunks = [text[i:i + 4] for i in range(0, len(text), 4)]
        sent = 0
        out: list[tuple[int, str]] = []

        async def read() -> None:
            async for ev in stream:
                out.append((sent, ev.token))

        reader = asyncio.create_task(read())
        for chunk in chunks:
            sent += 1
            stream.push_text(chunk)
            await asyncio.sleep(0)
        await asyncio.sleep(0.05)
        stream.end_input()
        await reader
        return out

    out = asyncio.run(run())
    assert out[0][1] == "Absolutely, it was!"
    assert out[0][0] < 17  # released while the rest of the reply was still being written
