"""Settings: technical knobs from environment variables, show content from event.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ELEVENLABS_VOICE = "TX3LPaxmHKxFdv7VOQHJ"  # ElevenLabs "Liam": energetic young American male
DEFAULT_ELEVENLABS_MODEL = "eleven_v4_turbo"  # most human-sounding at a natural pace, 0.10-0.13 s to first audio
DEFAULT_CARTESIA_VOICE = "a167e0f3-df7e-4d52-a9c3-f949145efdab"  # Cartesia "Blake": energetic American male
CARTESIA_MODEL = "cartesia/sonic-3"  # via LiveKit Inference: no key of its own


def default_tts_model() -> str:
    """ElevenLabs when its key (ELEVEN_API_KEY) is set, else Cartesia. EMCEE_TTS_MODEL wins over both."""
    return DEFAULT_ELEVENLABS_MODEL if os.environ.get("ELEVEN_API_KEY", "").strip() else CARTESIA_MODEL


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value.strip() if value and value.strip() else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    try:
        return float(raw) if raw and raw.strip() else default
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    try:
        return int(raw) if raw and raw.strip() else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Every field can be overridden with the EMCEE_* variable shown."""

    agent_name: str  # EMCEE_AGENT_NAME — LiveKit dispatch name
    room: str  # EMCEE_ROOM — default room the console joins
    mic_identity: str  # EMCEE_MIC_IDENTITY — participant whose audio Emcee listens to
    event_file: Path  # EMCEE_EVENT_FILE
    state_dir: Path  # EMCEE_STATE_DIR — show state + transcripts
    mode: str  # EMCEE_MODE — addressed | always | manual
    llm_model: str  # EMCEE_LLM_MODEL
    llm_temperature: float  # EMCEE_LLM_TEMPERATURE
    max_reply_tokens: int  # EMCEE_MAX_REPLY_TOKENS — hard cap; the prompt keeps replies short anyway
    stt_model: str  # EMCEE_STT_MODEL — deepgram/nova-3 (LiveKit Inference) | gpt-4o-transcribe (OpenAI)
    stt_language: str  # EMCEE_STT_LANGUAGE
    stt_realtime: bool  # EMCEE_STT_REALTIME — OpenAI streaming transcription (when an OpenAI model is used)
    fallbacks: bool  # EMCEE_FALLBACKS — switch provider automatically if STT/LLM/TTS fails mid-show
    turn_unlikely_threshold: float  # EMCEE_TURN_UNLIKELY_THRESHOLD — below this the turn detector waits longer
    tts_model: str  # EMCEE_TTS_MODEL
    tts_voice: str  # EMCEE_TTS_VOICE (overrides event.yaml's voice for the primary TTS model only)
    tts_speed: float  # EMCEE_TTS_SPEED
    turn_detector: str  # EMCEE_TURN_DETECTOR — v1-mini (local) | v1 (LiveKit Cloud)
    vad_threshold: float  # EMCEE_VAD_THRESHOLD
    min_endpointing_s: float  # EMCEE_MIN_ENDPOINTING
    max_endpointing_s: float  # EMCEE_MAX_ENDPOINTING
    followup_window_s: float  # EMCEE_FOLLOWUP_WINDOW
    followup_classifier: bool  # EMCEE_FOLLOWUP_CLASSIFIER
    classifier_timeout_s: float  # EMCEE_CLASSIFIER_TIMEOUT
    allow_interruptions: bool  # EMCEE_ALLOW_INTERRUPTIONS
    noise_cancellation: str  # EMCEE_NOISE_CANCELLATION — bvc | nc | off
    max_history_items: int  # EMCEE_MAX_HISTORY
    restore_window_min: float  # EMCEE_RESTORE_WINDOW_MIN — older saved state (e.g. rehearsal) is archived
    greet_on_start: bool  # EMCEE_GREET_ON_START
    room_memory: bool  # EMCEE_ROOM_MEMORY — also keep the show memory in the LiveKit room (survives
    #                    a restart on another machine, e.g. a LiveKit Cloud replica)
    drain_timeout_s: int  # EMCEE_DRAIN_TIMEOUT — on shutdown, how long a running show may finish
    fresh_since: float  # EMCEE_FRESH_SINCE — set by run_show.py --fresh: older memory is not restored
    idle_exit_min: float  # EMCEE_IDLE_EXIT_MIN — leave after this long with no operator console (0 = never)

    @classmethod
    def from_env(cls) -> "Settings":
        state_dir = Path(_env("EMCEE_STATE_DIR", str(PROJECT_ROOT / "logs")))
        event_file = Path(_env("EMCEE_EVENT_FILE", str(PROJECT_ROOT / "event.yaml")))
        if not event_file.is_absolute():
            event_file = PROJECT_ROOT / event_file
        if not state_dir.is_absolute():
            state_dir = PROJECT_ROOT / state_dir
        return cls(
            agent_name=_env("EMCEE_AGENT_NAME", "emcee"),
            room=_env("EMCEE_ROOM", "shineon-stage"),
            mic_identity=_env("EMCEE_MIC_IDENTITY", "mic-bridge"),
            event_file=event_file,
            state_dir=state_dir,
            mode=_env("EMCEE_MODE", "addressed"),
            llm_model=_env("EMCEE_LLM_MODEL", "gpt-4o-mini"),
            llm_temperature=_env_float("EMCEE_LLM_TEMPERATURE", 0.8),
            max_reply_tokens=_env_int("EMCEE_MAX_REPLY_TOKENS", 180),
            # Deepgram Nova-3 through LiveKit Inference (billed to the LiveKit Cloud project, no
            # extra key) finalises ~350 ms after the host stops vs ~1.2 s for OpenAI realtime
            # transcription (measured). Set gpt-4o-transcribe to use OpenAI only.
            stt_model=_env("EMCEE_STT_MODEL", "deepgram/nova-3"),
            stt_language=_env("EMCEE_STT_LANGUAGE", "en"),
            stt_realtime=_env_bool("EMCEE_STT_REALTIME", True),
            fallbacks=_env_bool("EMCEE_FALLBACKS", True),
            turn_unlikely_threshold=_env_float("EMCEE_TURN_UNLIKELY_THRESHOLD", 0.15),
            # ElevenLabs eleven_v4_turbo on your ELEVEN_API_KEY: the most human voice, 0.10-0.13 s to
            # first audio from LiveKit Cloud. Without that key, Cartesia Sonic-3 via LiveKit Inference (~0.15 s).
            # gpt-4o-mini-tts = OpenAI (~1 s). The other voices back the primary up.
            tts_model=_env("EMCEE_TTS_MODEL", default_tts_model()),
            tts_voice=_env("EMCEE_TTS_VOICE", ""),
            tts_speed=_env_float("EMCEE_TTS_SPEED", 1.0),
            turn_detector=_env("EMCEE_TURN_DETECTOR", "v1-mini"),
            vad_threshold=_env_float("EMCEE_VAD_THRESHOLD", 0.5),
            min_endpointing_s=_env_float("EMCEE_MIN_ENDPOINTING", 0.3),
            # Emcee only answers addressed lines, and split sentences are re-joined (see
            # EmceeShow._host_still_talking), so a long "maybe they're not done" wait buys nothing.
            max_endpointing_s=_env_float("EMCEE_MAX_ENDPOINTING", 1.5),
            followup_window_s=_env_float("EMCEE_FOLLOWUP_WINDOW", 12.0),
            followup_classifier=_env_bool("EMCEE_FOLLOWUP_CLASSIFIER", True),
            classifier_timeout_s=_env_float("EMCEE_CLASSIFIER_TIMEOUT", 2.0),
            # Off by default on stage: PA bleed or host chatter would otherwise cut Emcee off
            # mid-sentence (LiveKit interrupts *before* our addressed-check runs). The operator's
            # "Stop talking" button always works.
            allow_interruptions=_env_bool("EMCEE_ALLOW_INTERRUPTIONS", False),
            noise_cancellation=_env("EMCEE_NOISE_CANCELLATION", "bvc").lower(),
            max_history_items=_env_int("EMCEE_MAX_HISTORY", 80),
            # While the agent runs it re-saves every few minutes, so a crash/restart mid-show is
            # always inside this window; a rehearsal that ended earlier in the day is not.
            restore_window_min=_env_float("EMCEE_RESTORE_WINDOW_MIN", 45.0),
            greet_on_start=_env_bool("EMCEE_GREET_ON_START", False),
            room_memory=_env_bool("EMCEE_ROOM_MEMORY", True),
            # Short on the laptop, so Ctrl+C saves and leaves within seconds. The cloud image sets
            # 3600: a redeploy must never cut Emcee off mid-show (LiveKit gives old instances 1 h).
            drain_timeout_s=_env_int("EMCEE_DRAIN_TIMEOUT", 5),
            fresh_since=_env_float("EMCEE_FRESH_SINCE", 0.0),
            # No console for this long (show over, or a stage display left on overnight): save the
            # memory and leave. The console's auto-summon brings Emcee back, memory included.
            idle_exit_min=_env_float("EMCEE_IDLE_EXIT_MIN", 15.0),
        )


# --------------------------------------------------------------------------------------
# event.yaml
# --------------------------------------------------------------------------------------


@dataclass
class Performer:
    name: str
    act: str = ""
    notes: str = ""


@dataclass
class EventConfig:
    name: str = "Shine-on"
    tagline: str = ""
    venue: str = ""
    date: str = ""
    description: str = ""
    host_name: str = ""
    host_pronouns: str = ""
    cohost_name: str = "Emcee"
    aliases: list[str] = field(default_factory=lambda: ["Emcee", "MC", "M.C."])
    voice: str = "ash"  # OpenAI voice
    cartesia_voice: str = DEFAULT_CARTESIA_VOICE  # Cartesia voice ID
    elevenlabs_voice: str = DEFAULT_ELEVENLABS_VOICE  # ElevenLabs voice ID
    voice_style: str = ""
    personality: str = ""
    lineup: list[Performer] = field(default_factory=list)
    sponsors: list[str] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)

    @property
    def all_aliases(self) -> list[str]:
        names = [self.cohost_name, *self.aliases]
        return list(dict.fromkeys(n for n in names if n and n.strip()))

    def public_dict(self) -> dict[str, Any]:
        """What the browser pages may see (no prompts)."""
        return {
            "name": self.name,
            "tagline": self.tagline,
            "venue": self.venue,
            "date": self.date,
            "host_name": self.host_name,
            "cohost_name": self.cohost_name,
            "lineup": [p.__dict__ for p in self.lineup],
        }


def _str(v: Any) -> str:
    return "" if v is None else str(v).strip()


def _str_list(v: Any) -> list[str]:
    if not v:
        return []
    if isinstance(v, (str, int, float)):
        return [_str(v)]
    return [_str(x) for x in v if _str(x)]


MAX_LINEUP = 100


def parse_lineup(items: Any) -> list[Performer]:
    """The running order from event.yaml, or the console's copy of it (hosted "Reload show
    notes"): names as strings or {name, act, notes}. Anything else is skipped; lengths capped."""
    lineup: list[Performer] = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, str):
            name, act, notes = _str(item), "", ""
        elif isinstance(item, dict):
            name, act, notes = _str(item.get("name")), _str(item.get("act")), _str(item.get("notes"))
        else:
            continue
        if name:
            lineup.append(Performer(name=name[:120], act=act[:200], notes=notes[:500]))
        if len(lineup) >= MAX_LINEUP:
            break
    return lineup


def load_event(path: Path) -> EventConfig:
    if not path.exists():
        return EventConfig()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    event = raw.get("event") or {}
    host = raw.get("host") or {}
    cohost = raw.get("cohost") or {}
    lineup = parse_lineup(raw.get("lineup"))
    cfg = EventConfig(
        name=_str(event.get("name")) or "Shine-on",
        tagline=_str(event.get("tagline")),
        venue=_str(event.get("venue")),
        date=_str(event.get("date")),
        description=_str(event.get("description")),
        host_name=_str(host.get("name")),
        host_pronouns=_str(host.get("pronouns")),
        cohost_name=_str(cohost.get("name")) or "Emcee",
        aliases=_str_list(cohost.get("aliases")) or ["Emcee", "MC", "M.C."],
        voice=_str(cohost.get("voice")) or "ash",
        cartesia_voice=_str(cohost.get("cartesia_voice")) or DEFAULT_CARTESIA_VOICE,
        elevenlabs_voice=_str(cohost.get("elevenlabs_voice")) or DEFAULT_ELEVENLABS_VOICE,
        voice_style=_str(cohost.get("voice_style")),
        personality=_str(cohost.get("personality")),
        lineup=lineup,
        sponsors=_str_list(raw.get("sponsors")),
        facts=_str_list(raw.get("facts")),
        rules=_str_list(raw.get("rules")),
    )
    return cfg
