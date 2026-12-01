"""Model wiring: speech-to-text -> gpt-4o-mini -> text-to-speech, VAD, turn detector, Krisp.

Each stage has a primary provider and (unless EMCEE_FALLBACKS=false) automatic fallbacks, so a
provider hiccup in the middle of the show degrades gracefully instead of silencing Emcee:

    STT  Deepgram Nova-3 via LiveKit Inference    ->  OpenAI gpt-4o-transcribe (realtime)
    LLM  OpenAI gpt-4o-mini (your key)            ->  gpt-4o-mini via LiveKit Inference
    TTS  ElevenLabs eleven_v4_turbo (your key)    ->  Cartesia Sonic-3 via LiveKit Inference
                                                  ->  OpenAI gpt-4o-mini-tts (your key)

The voice is ElevenLabs when ELEVEN_API_KEY is set: the most human-sounding, 0.10-0.13 s to first
audio from LiveKit Cloud. Without that key Cartesia leads (~0.15 s) with OpenAI (~1 s) as its
backup. The other defaults are the fastest measured options (gpt-4o-mini answers faster on your
own key than through the gateway).

Emcee speaks each line one sentence per voice request (speak_by_sentence), so when a voice fails
between sentences the backup says the rest of the line. VoiceChain keeps recovery cheap and steady
on a live stage, and ElevenLabsVoice stops using ElevenLabs once its key is rejected or its
characters are used up.

Model names starting with "eleven_" go to ElevenLabs (ELEVEN_API_KEY). Anything given as
"provider/model" (e.g. deepgram/nova-3, cartesia/sonic-3) is routed through LiveKit Inference
with the LiveKit Cloud project credentials. Other plain names go to OpenAI.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import os
import time
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import aiohttp
from livekit import rtc
from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions, APITimeoutError, inference, llm, stt, tokenize, tts, utils
from livekit.agents.tts import _provider_format
from livekit.agents.tts.fallback_adapter import (
    DEFAULT_FALLBACK_API_CONNECT_OPTIONS,
    AvailabilityChangedEvent,
    FallbackSynthesizeStream,
)
from livekit.agents.voice import room_io
from livekit.agents.voice.agent_session import SessionConnectOptions
from livekit.plugins import elevenlabs, openai, silero
from livekit.plugins.elevenlabs.models import is_dialogue_model
from livekit.plugins.elevenlabs.tts import API_BASE_URL_V1 as ELEVENLABS_API
from livekit.plugins.openai import tts as openai_tts

from .config import CARTESIA_MODEL, EventConfig, Settings
from .persona import ShowState, stt_keyterms, stt_prompt, tts_instructions

logger = logging.getLogger("emcee.pipeline")

OPENAI_STT_FALLBACK = "gpt-4o-transcribe"
INFERENCE_STT_FALLBACK = "deepgram/nova-3"
INFERENCE_LLM_FALLBACK = "openai/gpt-4o-mini"
INFERENCE_TTS_FALLBACK = CARTESIA_MODEL
OPENAI_TTS_FALLBACK = "gpt-4o-mini-tts"
SAMPLE_RATE = 24000
ELEVENLABS_ENCODING = "pcm_24000"  # raw audio at SAMPLE_RATE: nothing to decode (the plugin defaults to mp3)
# A voice stream that sends no audio for this long fails over to the next voice. ElevenLabs' and
# Cartesia's first audio take 0.1-0.2 s; the clock only runs once text was sent (the default is 10 s).
TTS_STALL_TIMEOUT_S = 5.0
# A recovery probe (LiveKit retrying a failed voice in the background, see VoiceChain) speaks at
# most this much of what the backup just said: ElevenLabs bills a probe although nobody hears it.
PROBE_MAX_CHARS = 40
# ElevenLabs credits left below which a failing ElevenLabs is out for the rest of the session: with
# so few left it refuses most sentences, and lines would flip between ElevenLabs and Cartesia.
ELEVENLABS_RESERVE = 200
# ElevenLabs' warm socket normally retires after ~15 s idle and is reopened at once. One that dies
# sooner (a refused key: an error, then a close ~1.4 s later) is reopened after a pause that starts
# at PREWARM_FIRST_DELAY_S and doubles each time, up to PREWARM_MAX_DELAY_S.
PREWARM_HEALTHY_S = 10.0
PREWARM_FIRST_DELAY_S = 1.0
PREWARM_MAX_DELAY_S = 60.0


def session_conn_options() -> SessionConnectOptions:
    # One quick retry of the whole voice chain (primary, then backup) if every voice failed, e.g.
    # a short network blip: the line comes out a moment late instead of not at all.
    return SessionConnectOptions(
        tts_conn_options=APIConnectOptions(max_retry=1, retry_interval=0.5, timeout=TTS_STALL_TIMEOUT_S)
    )


# LiveKit Inference TTS (Cartesia) streams text through a tokenizer that merges any sentence
# shorter than 20 characters into the next one, so a quick "Absolutely, it was!" waited for the
# whole reply before Cartesia heard a word. For plain (non-expressive) streams, release
# sentences of 8+ characters as soon as the next one starts, as _sentences() does for OpenAI.
# inference.SynthesizeStream imports this function each time it runs, so the override applies.
_provider_sentence_tokenizer = _provider_format.sentence_tokenizer


def _quick_sentence_tokenizer(provider: str, *, expressive: bool) -> tokenize.SentenceTokenizer:
    if expressive:
        return _provider_sentence_tokenizer(provider, expressive=expressive)
    return tokenize.blingfire.SentenceTokenizer(
        min_sentence_len=8, max_token_len=_provider_format.max_input_len(provider)
    )


_provider_format.sentence_tokenizer = _quick_sentence_tokenizer


def _via_inference(model: str) -> bool:
    return "/" in model


def _via_elevenlabs(model: str) -> bool:
    return model.startswith("eleven_")


def _elevenlabs_key() -> bool:
    return bool(os.environ.get("ELEVEN_API_KEY", "").strip())


def load_vad(settings: Settings) -> silero.VAD:
    return silero.VAD.load(
        min_speech_duration=0.1,
        min_silence_duration=0.4,  # must stay >= 0.25 with the turn detector
        prefix_padding_duration=0.4,
        activation_threshold=settings.vad_threshold,
        max_buffered_speech=120.0,
    )


# --------------------------------------------------------------------------------------
# speech-to-text
# --------------------------------------------------------------------------------------


@dataclass
class SttBundle:
    stt: stt.STT  # what the session uses (possibly a FallbackAdapter)
    members: list[stt.STT] = field(default_factory=list)

    def words_after_speech(self) -> bool:
        """True while the speech-to-text in use writes nothing until the host stops talking:
        OpenAI's transcription (the backup) starts once its own speech detector closes the turn,
        where Deepgram sends words while the host talks (Respond now waits accordingly)."""
        active = self.stt
        if isinstance(active, stt.FallbackAdapter):
            members = list(getattr(active, "_stt_instances", None) or self.members)
            status = list(getattr(active, "_status", None) or [])
            up = [m for m, s in zip(members, status) if getattr(s, "available", True)]
            active = (up or members or [active])[0]
        return isinstance(active, openai.STT)

    def refresh_vocabulary(self, event: EventConfig, show: ShowState) -> None:
        """Push performer / sponsor names to the live recognisers."""
        terms = stt_keyterms(event, show)
        for member in self.members:
            try:
                if isinstance(member, inference.STT):
                    member.update_options(extra={"keyterm": terms})
                elif isinstance(member, openai.STT):
                    member.update_options(prompt=stt_prompt(event, show))
            except Exception as e:  # noqa: BLE001
                logger.warning("could not update speech-to-text vocabulary: %s", e)


def _make_stt(model: str, settings: Settings, event: EventConfig, show: ShowState) -> stt.STT:
    if _via_inference(model):
        return inference.STT(
            model=model, language=settings.stt_language, extra_kwargs={"keyterm": stt_keyterms(event, show)}
        )
    kwargs: dict[str, Any] = dict(
        model=model,
        language=settings.stt_language,
        prompt=stt_prompt(event, show),
        use_realtime=settings.stt_realtime,
    )
    if settings.stt_realtime:
        kwargs["noise_reduction_type"] = "near_field"  # a close stage microphone
    return openai.STT(**kwargs)


def build_stt(settings: Settings, event: EventConfig, show: ShowState) -> SttBundle:
    primary = _make_stt(settings.stt_model, settings, event, show)
    if not settings.fallbacks:
        return SttBundle(stt=primary, members=[primary])
    backup_model = OPENAI_STT_FALLBACK if _via_inference(settings.stt_model) else INFERENCE_STT_FALLBACK
    backup = _make_stt(backup_model, settings, event, show)
    adapter = stt.FallbackAdapter([primary, backup], attempt_timeout=8.0, retry_interval=10.0)
    return SttBundle(stt=adapter, members=[primary, backup])


# --------------------------------------------------------------------------------------
# LLM
# --------------------------------------------------------------------------------------


def build_llm(settings: Settings) -> llm.LLM:
    if _via_inference(settings.llm_model):
        primary: llm.LLM = inference.LLM(
            settings.llm_model,
            extra_kwargs={"temperature": settings.llm_temperature, "max_completion_tokens": settings.max_reply_tokens},
        )
    else:
        primary = openai.LLM(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_completion_tokens=settings.max_reply_tokens,
        )
    if not settings.fallbacks or _via_inference(settings.llm_model):
        return primary
    backup = inference.LLM(
        INFERENCE_LLM_FALLBACK,
        extra_kwargs={"temperature": settings.llm_temperature, "max_completion_tokens": settings.max_reply_tokens},
    )
    return llm.FallbackAdapter([primary, backup], attempt_timeout=6.0)


# --------------------------------------------------------------------------------------
# text-to-speech
# --------------------------------------------------------------------------------------


def openai_voice_name(settings: Settings, event: EventConfig, *, primary: bool) -> str:
    """EMCEE_TTS_VOICE only ever names the primary model's voice; a backup uses event.yaml's."""
    return (settings.tts_voice if primary else "") or event.voice


def inference_voice(model: str, settings: Settings, event: EventConfig, *, primary: bool) -> str:
    """Voice for a LiveKit Inference TTS model ("" = the provider's default voice)."""
    if primary and settings.tts_voice:
        return settings.tts_voice
    return event.cartesia_voice if model.startswith("cartesia/") else ""


def elevenlabs_voice(settings: Settings, event: EventConfig, *, primary: bool) -> str:
    """ElevenLabs voice ID: EMCEE_TTS_VOICE only while ElevenLabs is the primary, else event.yaml's."""
    return (settings.tts_voice if primary else "") or event.elevenlabs_voice


@dataclass
class TtsBundle:
    tts: tts.TTS  # what the session speaks with (a VoiceChain over the voices below)
    # The configured primary, whose voice EMCEE_TTS_VOICE names: "elevenlabs" | "inference" | "openai"
    primary: str
    openai_voice: openai.TTS | None = None  # OpenAI TTS (primary or backup), for live voice / style changes
    inference_tts: inference.TTS | None = None  # LiveKit Inference TTS, i.e. Cartesia (primary or backup)
    inference_model: str = ""
    elevenlabs_tts: ElevenLabsVoice | None = None  # ElevenLabs TTS (primary only)

    def refresh_voice(self, settings: Settings, event: EventConfig) -> None:
        """event.yaml was reloaded: every voice in the chain takes its (possibly changed) voice."""
        if self.openai_voice is not None:
            self.openai_voice.update_options(
                voice=openai_voice_name(settings, event, primary=self.primary == "openai"),
                instructions=tts_instructions(event),
            )
        if self.inference_tts is not None:
            voice = inference_voice(self.inference_model, settings, event, primary=self.primary == "inference")
            if voice:
                self.inference_tts.update_options(voice=voice)
        if self.elevenlabs_tts is not None:
            # unchanged voice: no-op (the warm connection is kept)
            self.elevenlabs_tts.update_options(
                voice_id=elevenlabs_voice(settings, event, primary=self.primary == "elevenlabs")
            )

    async def aclose(self) -> None:
        """Stops what the voices run in the background: recovery probes, account checks and
        ElevenLabs' warm socket. A session that is replaced doesn't close the voices it was given."""
        voices = [self.tts, self.elevenlabs_tts, self.inference_tts, self.openai_voice]
        for voice in dict.fromkeys(v for v in voices if v is not None):
            try:
                await voice.aclose()
            except Exception as e:  # noqa: BLE001
                logger.debug("closing a voice failed: %s", e)


def _sentences(inner: tts.TTS) -> tts.StreamAdapter:
    # Our own chunker with a small minimum, so a quick "Absolutely!" is spoken while the LLM is
    # still writing the next sentence (LiveKit's default waits for 20+ characters).
    return tts.StreamAdapter(
        tts=inner,
        sentence_tokenizer=tokenize.blingfire.SentenceTokenizer(min_sentence_len=8, retain_format=True),
    )


class _BoundedChunkedStream(openai_tts.ChunkedStream):
    """Fails fast on a *stall* (no audio for a while), not on a long but healthy sentence."""

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        first_limit = getattr(self._tts, "first_audio_timeout_s", 6.0)
        gap_limit = getattr(self._tts, "stall_timeout_s", 4.0)
        last = time.monotonic()
        started = False
        original_push = output_emitter.push

        def push(data: bytes) -> None:
            nonlocal last, started
            last, started = time.monotonic(), True
            original_push(data)

        output_emitter.push = push  # type: ignore[method-assign]
        task = asyncio.ensure_future(super()._run(output_emitter))
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=0.25)
                if done:
                    return task.result()
                limit = gap_limit if started else first_limit
                if time.monotonic() - last > limit:
                    what = "stalled mid-sentence" if started else "sent no audio"
                    raise APITimeoutError(f"OpenAI TTS {what} for {limit:.0f}s")
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task


class BoundedOpenAITTS(openai.TTS):
    """OpenAI TTS that gives up on a stalled request after a few seconds so the fallback voice
    takes over. (The plugin itself waits up to 30 s per read and is retried: on stage that is a
    minute or more of silence, with the host's words muted meanwhile.)"""

    first_audio_timeout_s = 6.0
    stall_timeout_s = 4.0

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        return _BoundedChunkedStream(tts=self, input_text=text, conn_options=conn_options)


def _openai_tts(model: str, settings: Settings, event: EventConfig, *, primary: bool) -> openai.TTS:
    return BoundedOpenAITTS(
        model=model,
        voice=openai_voice_name(settings, event, primary=primary),
        speed=settings.tts_speed,
        instructions=tts_instructions(event),
        response_format="pcm",  # ~250 ms faster to first audio than mp3 (measured), no decoding
        sample_rate=SAMPLE_RATE,
    )


def _inference_tts(model: str, settings: Settings, event: EventConfig, *, primary: bool) -> inference.TTS:
    # Streams text in as the LLM writes it, one sentence at a time (see _quick_sentence_tokenizer).
    # disable_system_default_fallback: if Cartesia fails, our own backup voice (configured in
    # event.yaml) takes over and the operator is told, instead of the gateway silently switching
    # to some default voice.
    voice = inference_voice(model, settings, event, primary=primary)
    return inference.TTS(
        model,
        sample_rate=SAMPLE_RATE,
        disable_system_default_fallback=True,
        **({"voice": voice} if voice else {}),
    )


# --- ElevenLabs: the account, the voice, and the chain the voices form ---------------------------


@dataclass
class ElevenLabsAccount:
    """What ElevenLabs' GET /v1/user/subscription says about a key. Asking costs no characters."""

    status: str  # "ok" | "invalid_key" (mistyped, revoked or regenerated) | "unknown" (can't tell)
    left: int = 0  # characters (credits) left this month
    limit: int = 0
    tier: str = ""
    resets_unix: int = 0
    detail: str = ""  # why the status is "unknown"


async def elevenlabs_account(api_key: str, *, base_url: str | None = None, timeout_s: float = 5.0) -> ElevenLabsAccount:
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_s)) as http:
            async with http.get(f"{base_url or ELEVENLABS_API}/user/subscription",
                                headers={"xi-api-key": api_key}) as resp:
                status, body = resp.status, await resp.text()
    except Exception as e:  # noqa: BLE001 - no network, DNS, timeout
        return ElevenLabsAccount("unknown", detail=f"{type(e).__name__}: {e}"[:160])
    if status != 200:
        # A rejected key says invalid_api_key (HTTP 400; 401 on the older API). Anything else, such
        # as a key without the user_read permission or a server error, says nothing about the voice.
        return ElevenLabsAccount("invalid_key" if "invalid_api_key" in body else "unknown",
                                 detail=f"HTTP {status}: {body[:120]}")
    try:
        sub = json.loads(body)
        used, limit = int(sub.get("character_count") or 0), int(sub.get("character_limit") or 0)
        tier, resets = str(sub.get("tier") or "?"), int(sub.get("next_character_count_reset_unix") or 0)
    except (ValueError, TypeError, AttributeError) as e:
        return ElevenLabsAccount("unknown", detail=f"unexpected answer ({type(e).__name__})")
    return ElevenLabsAccount("ok", left=max(limit - used, 0), limit=limit, tier=tier, resets_unix=resets)


class ElevenLabsVoice(elevenlabs.TTS):
    """The ElevenLabs plugin with two changes for a live show.

    * Out for the session: when ElevenLabs can't serve the rest of it (its account says the key is
      rejected or the month's characters are used up), `out_for_show` holds why and the
      "out_for_show" event fires. VoiceChain then gives it no more sentences or recovery probes,
      and its warm socket is closed.
    * The plugin reopens its warm text-to-dialogue socket the moment the last one closes. When
      ElevenLabs accepts a socket only to refuse the key (an error, then a close ~1.4 s later),
      that was a reconnect and an ERROR log line every ~1.4 s for the whole session. A socket that
      dies early now makes it ask the account why, then wait (1 s, doubling, up to a minute).
    """

    out_for_show = ""  # why ElevenLabs is out for the rest of this session ("" = in use)
    _closing: asyncio.Future[None] | None = None

    def prewarm(self) -> None:
        if not self.out_for_show:
            super().prewarm()

    async def check_account(self) -> str:
        """Takes ElevenLabs out for the rest of the session if its account says it can't serve
        it. Returns why ("" = it can, or the account could not be asked)."""
        if not self.out_for_show:
            account = await elevenlabs_account(self._opts.api_key, base_url=self._opts.base_url)
            if account.status == "invalid_key":
                self._take_out("ElevenLabs rejected the key (ELEVEN_API_KEY)")
            elif account.status == "ok" and account.limit and account.left < ELEVENLABS_RESERVE:
                self._take_out(f"the ElevenLabs characters for this month are used up ({account.left} left)")
            elif account.status == "unknown":
                logger.info("could not check the ElevenLabs account: %s", account.detail)
        return self.out_for_show

    def _take_out(self, reason: str) -> None:
        if self.out_for_show:
            return
        self.out_for_show = reason
        logger.warning("ElevenLabs is out for the rest of this session: %s", reason)
        self.emit("out_for_show", reason)
        self._closing = asyncio.ensure_future(self.aclose())  # its warm socket and prewarm loop

    async def _run_prewarm(self) -> None:
        delay = PREWARM_FIRST_DELAY_S
        while not self.out_for_show:
            opened = time.monotonic()
            try:
                conn, _, _ = await self._current_connection()
                if not is_dialogue_model(self._opts.model) or conn._recv_task is None:
                    return
                await asyncio.wait({conn._recv_task})  # returns (doesn't raise) once the socket closed
                if time.monotonic() - opened >= PREWARM_HEALTHY_S:
                    delay = PREWARM_FIRST_DELAY_S  # the usual idle retirement: warm up again right away
                    continue
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - could not connect, e.g. refused at the handshake
                pass
            if await self.check_account():  # it died early: ask the account why before retrying
                return
            await asyncio.sleep(delay)
            delay = min(delay * 2, PREWARM_MAX_DELAY_S)


@dataclass
class VoiceOutForShow:
    tts: tts.TTS
    reason: str


class VoiceChain(tts.FallbackAdapter):
    """LiveKit's FallbackAdapter over Emcee's voices (best first), with these changes for a stage.

    * A recovery probe (LiveKit retrying a failed voice in the background, with the text the
      backup just spoke) is cut to PROBE_MAX_CHARS: ElevenLabs bills a probe although nobody
      hears it, and a long operator line made one cost up to ~1,000 characters.
    * One voice per line: while a line is spoken (line()), probes wait for it to end, and a voice
      whose probe succeeds comes back only once the line has ended (ElevenLabs also only once its
      account check below has answered). Each comeback is announced once, and a voice is not
      probed while a probe of it is in flight or once it is back.
    * When ElevenLabs fails, its account is checked (no characters spent). If the key is rejected
      or the characters are used up, it is out for the rest of the session: no more sentences or
      probes (one in flight is cancelled), so no flip-flopping near the end of the quota, and
      "voice_out_for_show" says why.

    synthesize() is LiveKit's own and unchanged: Emcee only streams.
    """

    def __init__(self, voices: list[tts.TTS], *, sample_rate: int) -> None:
        # No retries on the same voice: a sentence that fails before any of its audio was sent goes
        # straight to the next voice. (One that fails partway loses the rest of that sentence.)
        super().__init__(voices, sample_rate=sample_rate, max_retry_per_tts=0)
        self._lines = 0
        self._deferred_probes: dict[int, Callable[[], None]] = {}
        self._checks: dict[int, asyncio.Future[Any]] = {}  # account checks in flight, by voice
        self._held: set[int] = set()  # voices whose probe succeeded, kept out until _release_held()
        self._closing = False  # aclose() started: nothing comes back any more (LiveKit's _closed is set last)
        self._out_handlers: list[tuple[tts.TTS, Callable[..., None]]] = []
        self.on("tts_availability_changed", self._on_availability_changed)
        for voice in voices:
            if isinstance(voice, ElevenLabsVoice):
                handler = functools.partial(self._on_out_for_show, voice)
                voice.on("out_for_show", handler)
                self._out_handlers.append((voice, handler))

    def stream(self, *, conn_options: APIConnectOptions = DEFAULT_FALLBACK_API_CONNECT_OPTIONS) -> FallbackSynthesizeStream:
        return _VoiceChainStream(tts=self, conn_options=conn_options)

    @contextlib.contextmanager
    def line(self) -> Iterator[None]:
        """The sentences of one line are spoken inside this; recoveries wait for its end."""
        self._lines += 1
        try:
            yield
        finally:
            self._lines -= 1
            if not self._lines:
                self._release_held()  # first: a voice that is back needs no probe
                probes, self._deferred_probes = self._deferred_probes, {}
                for probe in probes.values():
                    probe()

    def emit(self, event: Any, *args: Any) -> None:
        if event == "tts_availability_changed" and args and not self._announce(args[0]):
            return
        super().emit(event, *args)

    def _announce(self, ev: AvailabilityChangedEvent) -> bool:
        """Whether a voice going down or coming back is announced now. LiveKit marks a voice
        available, and says so, the moment its recovery probe succeeds, even in the middle of a
        line: such a comeback is held (the voice kept out) until _release_held()."""
        if not ev.available:
            return True
        index = self._tts_instances.index(ev.tts)
        # out for the show (e.g. a probe whose stream ended as the voice closed), or the voices are
        # being closed (a probe that succeeds while aclose() waits for the account checks)
        if getattr(ev.tts, "out_for_show", "") or self._closing:
            self._status[index].available = False
            return False
        if self._lines or index in self._checks:
            self._status[index].available = False
            self._held.add(index)
            return False
        return True

    def _release_held(self) -> None:
        """Brings back the voices whose probe succeeded, once no line is being spoken and their
        account check (if one was started) has answered."""
        for index in sorted(self._held):
            if self._lines or index in self._checks:
                continue
            self._held.discard(index)
            if not (self._closed or self._closing):  # a voice out for the show by now stays out (_announce)
                self._status[index].available = True
                self.emit("tts_availability_changed",
                          AvailabilityChangedEvent(tts=self._tts_instances[index], available=True))

    def _wants_probe(self, voice: tts.TTS) -> bool:
        index = self._tts_instances.index(voice)
        return not (self._closed or self._closing or getattr(voice, "out_for_show", "")
                    or self._status[index].available or index in self._held)

    def _probe_after_line(self, voice: tts.TTS, probe: Callable[[], None]) -> bool:
        if not self._lines:
            return False
        self._deferred_probes[self._tts_instances.index(voice)] = probe  # the latest text wins
        return True

    def _on_availability_changed(self, ev: Any) -> None:
        voice = ev.tts
        if ev.available or self._closed or self._closing or not isinstance(voice, ElevenLabsVoice) or voice.out_for_show:
            return
        index = self._tts_instances.index(voice)
        if index in self._checks:
            return
        task = asyncio.ensure_future(voice.check_account())
        self._checks[index] = task
        task.add_done_callback(functools.partial(self._check_done, index))

    def _check_done(self, index: int, task: asyncio.Future[Any]) -> None:
        if self._checks.get(index) is task:
            del self._checks[index]
        if not task.cancelled() and task.exception() is not None:
            logger.warning("checking the ElevenLabs account failed: %r", task.exception())
        self._release_held()

    def _on_out_for_show(self, voice: tts.TTS, reason: str) -> None:
        index = self._tts_instances.index(voice)
        status = self._status[index]
        status.available = False  # tried again only if every voice is down
        self._deferred_probes.pop(index, None)
        for probe in (status.recovering_stream_task, status.recovering_synthesize_task):
            if probe is not None and not probe.done():
                # Else closing the voice ends the probe's stream without an error, and LiveKit
                # takes that for a recovery: ElevenLabs would be back right after this notice.
                probe.cancel()
        self.emit("voice_out_for_show", VoiceOutForShow(tts=voice, reason=reason))

    async def aclose(self) -> None:
        self._closing = True  # first: a probe or check that ends during the awaits below changes nothing
        self._held.clear()
        for task in list(self._checks.values()):
            await utils.aio.cancel_and_wait(task)
        for voice, handler in self._out_handlers:
            with contextlib.suppress(Exception):
                voice.off("out_for_show", handler)
        self._out_handlers.clear()
        self._deferred_probes.clear()
        await super().aclose()


class _VoiceChainStream(FallbackSynthesizeStream):
    def _try_recovery(self, tts_: tts.TTS) -> None:
        chain: VoiceChain = self._fallback_adapter  # type: ignore[assignment]  (only VoiceChain makes these)
        if not chain._wants_probe(tts_):
            return
        text = _probe_text(self._pushed_tokens)
        if not text:
            return

        def probe() -> None:
            if not chain._wants_probe(tts_):  # back, out for the show, or closed by now
                return
            full, self._pushed_tokens = self._pushed_tokens, [text]
            try:
                # copies the text right away, and starts nothing while a probe of tts_ is in flight
                FallbackSynthesizeStream._try_recovery(self, tts_)
            finally:
                self._pushed_tokens = full

        if not chain._probe_after_line(tts_, probe):
            probe()


def _probe_text(tokens: list[str]) -> str:
    text = " ".join("".join(tokens).split())
    if len(text) <= PROBE_MAX_CHARS:
        return text
    cut = text[:PROBE_MAX_CHARS]
    return cut.rsplit(" ", 1)[0] if " " in cut else cut


async def _one(text: str) -> AsyncGenerator[str, None]:
    yield text


async def speak_by_sentence(
    text: AsyncIterable[str],
    voice: Callable[[AsyncIterable[str]], AsyncGenerator[rtc.AudioFrame, None]],
    *,
    chain: tts.TTS | None = None,
) -> AsyncGenerator[rtc.AudioFrame, None]:
    """Speaks a line one sentence per voice request: voice(text) -> audio, e.g. the default tts_node.

    LiveKit's FallbackAdapter hands a request to the backup voice only if the failing voice had
    sent none of its audio yet. With one request per line, ElevenLabs failing after the first
    sentence (characters running out between sentences, a dropped socket, a 5 s stall) silenced
    the rest of the line, while captions and memory still showed it all. Now the next sentence
    goes to the backup; only the rest of a sentence that was already playing is lost. A sentence
    is requested as soon as the previous one has been generated, which is well before it has
    finished playing, so this adds no gap between sentences.
    """
    splitter = tokenize.blingfire.SentenceTokenizer(min_sentence_len=8).stream()

    async def feed() -> None:
        try:
            async for chunk in text:
                splitter.push_text(chunk)
        finally:
            splitter.end_input()

    feeder = asyncio.create_task(feed())
    try:
        with chain.line() if isinstance(chain, VoiceChain) else contextlib.nullcontext():
            async for sentence in splitter:
                if not sentence.token.strip():
                    continue
                async with contextlib.aclosing(voice(_one(sentence.token))) as frames:
                    async for frame in frames:
                        yield frame
        await feeder  # an error in the text stream
    finally:
        await utils.aio.cancel_and_wait(feeder)
        await splitter.aclose()


def _elevenlabs_tts(model: str, settings: Settings, event: EventConfig, *, primary: bool) -> ElevenLabsVoice:
    # Each sentence arrives as its own request (speak_by_sentence) and is sent and flushed at once.
    # eleven_v3/v4 models go through ElevenLabs' text-to-dialogue websocket (the plugin picks it),
    # which takes no speed or style settings: the voice's own defaults apply. The plugin reads the
    # key from ELEVEN_API_KEY.
    return ElevenLabsVoice(
        voice_id=elevenlabs_voice(settings, event, primary=primary),
        model=model,
        encoding=ELEVENLABS_ENCODING,
        word_tokenizer=tokenize.blingfire.SentenceTokenizer(min_sentence_len=8),
    )


def build_tts(settings: Settings, event: EventConfig) -> TtsBundle:
    """The voice chain, best first; the FallbackAdapter moves down it when a voice fails."""
    model = settings.tts_model
    if _via_elevenlabs(model):
        # Default with ELEVEN_API_KEY: ElevenLabs (most human, 0.10-0.13 s to first audio from LiveKit
        # Cloud), then Cartesia (~0.15 s), then OpenAI (~1 s). Without the key Emcee must still talk.
        eleven = _elevenlabs_tts(model, settings, event, primary=True) if _elevenlabs_key() else None
        if eleven is None:
            logger.warning("EMCEE_TTS_MODEL=%s needs ELEVEN_API_KEY; speaking with %s instead", model, INFERENCE_TTS_FALLBACK)
        cloud = _inference_tts(INFERENCE_TTS_FALLBACK, settings, event, primary=False)
        oa = _openai_tts(OPENAI_TTS_FALLBACK, settings, event, primary=False)
        chain: list[tts.TTS] = [t for t in (eleven, cloud, _sentences(oa)) if t is not None]
        bundle = TtsBundle(tts=chain[0], primary="elevenlabs", openai_voice=oa, inference_tts=cloud,
                           inference_model=INFERENCE_TTS_FALLBACK, elevenlabs_tts=eleven)
    elif _via_inference(model):
        # Cartesia Sonic-3 via LiveKit Inference (~0.15 s to first audio); OpenAI backs it up.
        cloud = _inference_tts(model, settings, event, primary=True)
        oa = _openai_tts(OPENAI_TTS_FALLBACK, settings, event, primary=False)
        chain = [cloud, _sentences(oa)]
        bundle = TtsBundle(tts=cloud, primary="inference", openai_voice=oa, inference_tts=cloud,
                           inference_model=model)
    else:
        # OpenAI gpt-4o-mini-tts (~1 s to first audio); Cartesia backs it up.
        oa = _openai_tts(model, settings, event, primary=True)
        cloud = _inference_tts(INFERENCE_TTS_FALLBACK, settings, event, primary=False)
        chain = [_sentences(oa), cloud]
        bundle = TtsBundle(tts=chain[0], primary="openai", openai_voice=oa, inference_tts=cloud,
                           inference_model=INFERENCE_TTS_FALLBACK)
    if settings.fallbacks:
        bundle.tts = VoiceChain(chain, sample_rate=SAMPLE_RATE)
    return bundle


# --------------------------------------------------------------------------------------
# turn-taking, room
# --------------------------------------------------------------------------------------


def build_turn_detector(settings: Settings) -> inference.TurnDetector:
    # Pinned, so `agent.py dev` and `agent.py start` behave identically. The lowered "unlikely"
    # threshold stops the model from making Emcee wait the maximum after a clear question;
    # an early cut costs nothing because split sentences are re-joined (EmceeShow).
    return inference.TurnDetector(version=settings.turn_detector, unlikely_threshold=settings.turn_unlikely_threshold)


def turn_handling(settings: Settings, turn_detector: Any) -> dict[str, Any]:
    if settings.allow_interruptions:
        interruption: dict[str, Any] = {
            "enabled": True,
            "mode": "vad",  # explicit, so `dev` and `start` behave the same
            "min_duration": 0.6,
            "min_words": 2,
            "resume_false_interruption": True,
            "false_interruption_timeout": 1.5,
        }
    else:
        # Emcee always finishes its (short) line. While it talks, speech-to-text hears silence,
        # so its own voice bleeding back from the PA is never transcribed.
        interruption = {"enabled": False, "discard_audio_if_uninterruptible": True}
    return {
        "turn_detection": turn_detector,
        "endpointing": {"min_delay": settings.min_endpointing_s, "max_delay": settings.max_endpointing_s},
        "interruption": interruption,
        # Off: it would run the LLM on every host line, including the ones Emcee must ignore.
        "preemptive_generation": {"enabled": False},
    }


def build_noise_cancellation(mode: str) -> Any:
    mode = (mode or "").strip().lower()
    if mode in {"", "off", "none", "false", "0"}:
        return None
    try:
        from livekit.plugins import noise_cancellation
    except Exception as e:  # noqa: BLE001
        logger.warning("noise cancellation unavailable (%s); continuing without it", e)
        return None
    if mode == "nc":
        return noise_cancellation.NC()
    return noise_cancellation.BVC()  # voice isolation: keeps the host, drops crowd chatter


def room_options(settings: Settings) -> room_io.RoomOptions:
    return room_io.RoomOptions(
        participant_identity=settings.mic_identity,  # only ever listen to the mic bridge
        close_on_disconnect=False,  # a console reload must not end the show
        text_input=False,  # no chat messages bypassing the addressed-check
        audio_input=room_io.AudioInputOptions(
            noise_cancellation=build_noise_cancellation(settings.noise_cancellation),
            auto_gain_control=False,  # a mixer feed is already levelled; AGC would pump up PA bleed
        ),
        text_output=room_io.TextOutputOptions(sync_transcription=True),  # captions follow the voice
    )


def turn_detector_ready() -> tuple[bool, str]:
    """For the pre-flight check: the local turn detector ships inside livekit-local-inference."""
    settings = Settings.from_env()
    try:
        build_turn_detector(settings)
        return True, f"inference.TurnDetector({settings.turn_detector}) loads"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"
