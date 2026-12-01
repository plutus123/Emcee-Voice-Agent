"""Emcee on stage: the LiveKit agent, its turn gate, operator commands and show memory.

How a finished host line is handled (EmceeAgent.on_user_turn_completed -> EmceeShow.on_host_turn)
------------------------------------------------------------------------------------------------
The hook decides instantly and ALWAYS ends with StopResponse: LiveKit never creates Emcee's reply
from inside its user-turn pipeline. This module writes the host line to memory itself and starts
Emcee's answer itself (session.generate_reply / session.say). Why: with interruptions disabled
(the stage default) LiveKit interrupts a reply it created whenever a newer host turn was committed
in the meantime, and interrupting an uninterruptible reply raises -- which would stop all further
turn processing for the rest of the show. It also means no slow decision ever holds a speech
handle open (which would mute speech-to-text while nobody is talking).

    Emcee's own voice (PA bleed tail)             -> dropped, not remembered
    named, but the host is still talking / only
      said the name ("Emcee, ...")                -> held, merged with the continuation
    named, or "always" mode                       -> remembered, generate_reply()
    possible follow-up, or an ambiguous "your MC" -> remembered; yes/no classifier in the
                                                     background while a reply is drafted;
                                                     spoken with say() only on YES
    otherwise                                     -> remembered, Emcee stays quiet

Respond now (operator) waits for the host's line when one is still on its way, and answers that
line whatever the gate says: it comes through this same hook. Answering at once would answer the
line before it, and LiveKit drops a host line that completes while one of Emcee's (uninterruptible)
lines is current. So it waits while the host is still talking (sound with words), while LiveKit
holds words it has not handed over, and briefly after a sound that may still turn into words; it
never ends the host's turn itself while they talk, so the whole line arrives once. With nothing on
its way it answers at once. While Emcee is already answering the newest line, a press does nothing;
while Emcee speaks any other line, the answer is queued behind it at once (a host line that lands
meanwhile is lost either way). After RESPOND_NOW_MAX_WAIT_S of talking it stops waiting and answers
what it has heard.

The operator console talks to this module over one RPC method (``emcee.command``) and receives a
live feed (host lines with Emcee's decision, Emcee lines, notices) on the ``emcee.events`` text
stream topic. Mode and show state are mirrored as participant attributes so pages that reload
pick them up immediately.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterable, Coroutine
from dataclasses import dataclass, replace
from typing import Any

from livekit import api, rtc
from livekit.agents import (
    Agent,
    AgentSession,
    CloseReason,
    JobContext,
    ModelSettings,
    StopResponse,
    llm,
    stt,
    tts,
)

from .addressing import EchoGuard, GateDecision, Mode, NameDetector, TurnGate, Verdict
from .brevity import REMINDER, SentenceCap
from .classifier import FollowupClassifier
from .config import Settings, load_event, parse_lineup
from .persona import CUES, ShowState, build_instructions
from .pipeline import (
    SttBundle,
    TtsBundle,
    VoiceChain,
    build_llm,
    build_stt,
    build_tts,
    build_turn_detector,
    room_options,
    session_conn_options,
    speak_by_sentence,
    turn_handling,
)
from .store import ShowStore, choose_memory, pack_room_memory, unpack_room_memory

logger = logging.getLogger("emcee")

RPC_METHOD = "emcee.command"
EVENTS_TOPIC = "emcee.events"
OPERATOR = "[Operator cue] "
OPERATOR_ROLES = {"console", "control"}
ECHO_TAIL_S = 1.5  # PA + room + network delay: host speech starting this soon after Emcee may be bleed
UTTERANCE_GAP_S = 1.2  # speech segments closer than this belong to one utterance
NAME_ONLY_HOLD_S = 1.2  # "Emcee?" and then silence: answer after this long
SETTLE_MARGIN_S = 0.6  # once the host carried on: quiet for max-endpointing + this before answering
CARRY_MAX_AGE_S = 30.0
# Respond now (see _respond_after_host_line). Measured on 1 Dec with LiveKit Inference's Deepgram
# nova-3 and Emcee's VAD (16 synthetic host lines): the first words arrived 0.8-1.3 s after the host
# started talking, and while they talked, words came at most 1.3 s apart.
FIRST_WORDS_S = 1.5  # a sound with no words for this long is not the host talking (applause, music)
RECENT_WORDS_S = 2.0  # no words for this long: the host has stopped, even if the sound goes on
WORDS_AFTER_SPEECH_S = 2.0  # a speech-to-text that writes only once the host stops: its words are in by then
RESPOND_NOW_MAX_WAIT_S = 8.0  # the longest Respond now waits for the host to finish their line
# A pause long enough for the speech detector (0.4 s) can make LiveKit end the turn mid-line
# ("Yeah. Hi, Emcee. <pause> Like, are you excited?"): Respond now gives the host this long after
# their last word to carry on before it answers (speaking resumes 0.1 s into the next word).
RESUME_GRACE_S = 0.7
END_TURN_TRANSCRIPT_S = 0.5  # ending the host's turn ourselves: the longest wait for a final still on its way
HEARTBEAT_S = 240.0  # re-save state while alive, so a restart mid-show is always "recent"
RPC_MAX_BYTES = 14_000  # LiveKit RPC payload limit is 15 KiB
ROOM_SAVE_INTERVAL_S = 8.0  # the room copy of the memory is refreshed at most this often
# The room copy lags the disk copy by up to ROOM_SAVE_INTERVAL_S, so on the same machine the disk
# copy (complete, never trimmed) wins unless the room copy is clearly newer: written elsewhere.
ROOM_NEWER_MARGIN_S = ROOM_SAVE_INTERVAL_S + 5.0
IDLE_CHECK_S = 30.0
# Emcee's words are registered when the LLM writes them, seconds before the end of a long cue
# is spoken; bleed of that end must still be recognised (a 70-word cue plays for ~25 s).
ECHO_WINDOW_S = 45.0
PROVIDER_KIND = {"stt": "Speech-to-text", "llm": "Brain (LLM)", "tts": "Voice"}
_GONE_RPC = {rtc.RpcError.ErrorCode.RECIPIENT_DISCONNECTED, rtc.RpcError.ErrorCode.RECIPIENT_NOT_FOUND}
_SLOW_RPC = {rtc.RpcError.ErrorCode.RESPONSE_TIMEOUT, rtc.RpcError.ErrorCode.CONNECTION_TIMEOUT}


def _chunk_text(chunk: Any) -> str | None:
    if isinstance(chunk, str):
        return chunk
    if isinstance(chunk, llm.ChatChunk) and chunk.delta is not None and chunk.delta.content:
        return chunk.delta.content
    return None


def livekit_turn(session: Any) -> tuple[str, str, bool] | None:
    """LiveKit's own view of the host's turn: (final, interim, handing_over). The words it has
    transcribed but not ended a turn with yet (livekit-agents 1.9 keeps them in its
    AudioRecognition and clears them when it ends the turn), and whether a turn it just ended is
    still on its way to on_host_turn (it clears the words before the hook runs). None if this can't
    be read (session not running, or another LiveKit version: tests/test_respond_now.py pins it)."""
    activity = getattr(session, "_activity", None)
    recognition = getattr(activity, "_audio_recognition", None)
    final = getattr(recognition, "_audio_transcript", None)
    interim = getattr(recognition, "_audio_interim_transcript", None)
    if not isinstance(final, str) or not isinstance(interim, str):
        return None
    handover = getattr(activity, "_user_turn_completed_atask", None)
    return final.strip(), interim.strip(), isinstance(handover, asyncio.Future) and not handover.done()


def _has_operator_cue(ctx: llm.ChatContext) -> bool:
    for item in ctx.items[-3:]:
        if getattr(item, "type", None) == "message" and item.role == "system":
            if (item.text_content or "").startswith(OPERATOR.strip()):
                return True
    return False


def provider_notice(kind: str, adapter: Any, ev: Any) -> str:
    """Console line for a FallbackAdapter member going down or coming back. The voice chain has
    three members (ElevenLabs, Cartesia, OpenAI): only the last one failing means nothing is left."""
    provider = getattr(ev, kind, None)
    name = getattr(provider, "model", "") or getattr(provider, "label", "") or kind
    members = list(getattr(adapter, "_tts_instances", None) or getattr(adapter, "_stt_instances", None)
                   or getattr(adapter, "_llm_instances", None) or [])
    index = next((i for i, m in enumerate(members) if m is provider), 0)
    what = PROVIDER_KIND[kind]
    if getattr(ev, "available", False):
        return f"{what}: {name} is working again"
    if index == 0:
        return f"{what}: {name} failed; switched to the backup (may be slower or sound different)"
    if index < len(members) - 1:
        return f"{what}: the backup ({name}) failed too; switched to the next backup (may be slower or sound different)"
    return f"{what}: the backup ({name}) failed too; check the venue internet"


def out_for_show_notice(adapter: Any, ev: Any) -> str:
    """Console line when a voice is out for the rest of the session (ElevenLabs: key rejected or
    characters used up), naming the voice that speaks instead."""
    members = list(getattr(adapter, "_tts_instances", None) or [])
    statuses = list(getattr(adapter, "_status", None) or [])
    instead = next((getattr(m, "model", "") for m, s in zip(members, statuses)
                    if m is not ev.tts and getattr(s, "available", False)), "")
    return f"Voice: {ev.reason}, so Emcee speaks with {instead or 'its backup voice'} from now on"


def reply_cap(*, cue: bool) -> SentenceCap:
    # The word budget keeps banter snappy (the host gets the floor back fast); up to three real
    # sentences so a host-asked intro still reaches the performer's name. Operator cues (intro,
    # closing, announcements) get a little more room.
    return SentenceCap(max_sentences=4, max_words=70) if cue else SentenceCap(max_sentences=3, max_words=40)


class EmceeAgent(Agent):
    def __init__(self, show: "EmceeShow", *, instructions: str, chat_ctx: llm.ChatContext | None) -> None:
        super().__init__(instructions=instructions, chat_ctx=chat_ctx)
        self._show = show

    async def on_user_turn_completed(self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage) -> None:
        await self._show.on_host_turn(self, new_message)  # always raises StopResponse

    async def llm_node(
        self, chat_ctx: llm.ChatContext, tools: list[Any], model_settings: ModelSettings
    ) -> AsyncIterable[llm.ChatChunk | str]:
        """gpt-4o-mini with a brevity reminder (this reply only) and a hard stop at a sentence end."""
        ctx = chat_ctx.copy()
        ctx.add_message(role="system", content=REMINDER.format(name=self._show.event.cohost_name))
        cap = reply_cap(cue=_has_operator_cue(chat_ctx))
        async with contextlib.aclosing(Agent.default.llm_node(self, ctx, tools, model_settings)) as stream:
            async for chunk in stream:
                text = _chunk_text(chunk)
                if text is None:
                    yield chunk  # usage / tool / flush chunks pass through untouched
                    continue
                spoken = cap.feed(text)
                if spoken:
                    yield spoken
                if cap.done:
                    break

    async def tts_node(self, text: AsyncIterable[str], model_settings: ModelSettings) -> AsyncIterable[rtc.AudioFrame]:
        """Text-to-speech one sentence per voice request (pipeline.speak_by_sentence: a voice that
        fails between sentences hands the rest of the line to the backup). Also tells the echo
        guard what Emcee is saying."""
        echo = self._show.gate.echo

        async def tap() -> AsyncIterable[str]:
            pending = ""
            async for chunk in text:
                pending += chunk
                cut = max(pending.rfind(" "), pending.rfind("\n"))
                if cut > 0:  # only hand over whole words
                    echo.add_agent_text(pending[:cut])
                    pending = pending[cut:]
                yield chunk
            if pending.strip():
                echo.add_agent_text(pending)

        def voice(sentence: AsyncIterable[str]) -> AsyncGenerator[rtc.AudioFrame, None]:
            return Agent.default.tts_node(self, sentence, model_settings)

        chain = self._show.tts.tts if self._show.tts is not None else None
        async with contextlib.aclosing(speak_by_sentence(tap(), voice, chain=chain)) as frames:
            async for frame in frames:
                yield frame


@dataclass
class _Carry:
    text: str
    held_at: float  # time.time()
    name_only: bool  # only the name, and the host had gone quiet: answer soon if nothing follows


@dataclass
class _RespondNow:
    """Respond now, pressed while the host's line was still on its way (see on_host_turn)."""

    instructions: str
    pressed_at: float  # time.time()
    arrived: asyncio.Future[None]  # set by on_host_turn when that line is answered (or was Emcee's echo)
    task: asyncio.Task[Any] | None = None
    capped: bool = False  # stopped waiting (RESPOND_NOW_MAX_WAIT_S): answer whatever LiveKit hands over


class EmceeShow:
    """Everything Emcee knows and does during one show (one LiveKit room / job)."""

    def __init__(self, ctx: JobContext, settings: Settings, vad: Any) -> None:
        self.ctx = ctx
        self.settings = settings
        self.vad = vad
        self.event = load_event(settings.event_file)
        self.store = ShowStore(settings.state_dir, ctx.job.room.name or "room", settings.max_history_items)
        self._room_task: asyncio.Task[Any] | None = None  # writes the room copy of the memory
        self._room_dirty = False
        self._room_saved_at = 0.0
        self._room_warned = False
        self._room_lock = asyncio.Lock()  # room writes go out one at a time, in order
        self._resolving: set[str] = set()  # identities of agents being checked as rival Emcees
        self._provider_handlers: list[tuple[Any, str, Any]] = []

        saved = self._load_recent_state()
        try:
            self.mode = Mode.parse(str(saved.get("mode") or settings.mode))
        except ValueError:
            self.mode = Mode.ADDRESSED
        self.show = ShowState.from_dict(saved.get("show"))
        self._initial_history: list[dict[str, Any]] = [h for h in saved.get("history") or [] if isinstance(h, dict)]

        self.gate = TurnGate(
            self._detector(),
            EchoGuard(window_s=ECHO_WINDOW_S),
            followup_window_s=settings.followup_window_s,
            followup_classifier=settings.followup_classifier,
        )
        self.classifier = FollowupClassifier(
            cohost_name=self.event.cohost_name, model=settings.llm_model, timeout_s=settings.classifier_timeout_s
        )
        self.feed: deque[dict[str, Any]] = deque(maxlen=150)

        self.session: AgentSession | None = None
        self.agent: EmceeAgent | None = None
        self.stt: SttBundle | None = None
        self.tts: TtsBundle | None = None
        self.llm: llm.LLM | None = None

        # timing signals (wall clock, time.time())
        self._speaking_since: float | None = None
        self._last_spoke_end: float | None = None
        self._last_agent_line = ""
        self._user_speaking = False
        self._segments: deque[list[float | None]] = deque(maxlen=64)  # VAD speech segments [start, end]
        self._last_speech_start = 0.0
        self._last_user_activity = 0.0
        self._last_final_at = 0.0
        self._last_interim_at = 0.0
        self._last_turn_at = 0.0  # LiveKit last handed over a host line (on_host_turn)
        self._reply_clock: float | None = None  # host stopped talking -> Emcee starts speaking
        self._last_e2e: float | None = None
        self._last_user_metrics: dict[str, Any] = {}

        # decisions still in flight
        self._carry: _Carry | None = None
        self._carry_task: asyncio.Task[Any] | None = None
        self._followup_task: asyncio.Task[Any] | None = None
        self._respond_now: _RespondNow | None = None
        self._answer: Any = None  # SpeechHandle of Emcee's answer to a host line (Respond now's "already answering")
        self._answer_turn_at = 0.0  # _last_turn_at when that answer started
        self._answer_starting = False  # on_host_turn is starting a Respond-now answer (awaiting memory)

        self._closing = False
        self._restart_times: deque[float] = deque(maxlen=20)
        self._save_handle: asyncio.TimerHandle | None = None
        self._tasks: set[asyncio.Task[Any]] = set()

        self._commands = {
            "get_state": self._cmd_get_state,
            "set_mode": self._cmd_set_mode,
            "respond_now": self._cmd_respond_now,
            "say": self._cmd_say,
            "cue": self._cmd_cue,
            "stop": self._cmd_stop,
            "set_show": self._cmd_set_show,
            "reload_event": self._cmd_reload_event,
            "clear_memory": self._cmd_clear_memory,
            "new_show": self._cmd_new_show,
            "ping": self._cmd_ping,
        }

    # ==================================================================================
    # lifecycle
    # ==================================================================================
    def _load_recent_state(self) -> dict[str, Any]:
        """The newest of the memory on disk and the copy in the room (an Emcee that ran on
        another machine, e.g. a different LiveKit Cloud replica, left that one)."""
        disk = self.store.load()
        room = unpack_room_memory(self.ctx.job.room.metadata) if self.settings.room_memory else {}
        saved, stale_disk = choose_memory(
            disk, room, fresh_since=self.settings.fresh_since, room_newer_margin_s=ROOM_NEWER_MARGIN_S
        )
        if stale_disk:
            self.store.archive()  # from before run_show.py --fresh
            disk = {}
        if not saved:
            return {}
        age_min = (time.time() - float(saved.get("saved_at") or 0)) / 60
        if age_min > self.settings.restore_window_min:
            dest = self.store.archive() if disk else None
            logger.info("saved show state is %.0f min old (archived: %s); starting fresh", age_min, dest)
            return {}
        if saved is room:
            logger.info("restoring the show memory kept in the room (%d lines)", len(saved.get("history") or []))
        return saved

    async def start(self) -> None:
        await self.ctx.connect()
        room = self.ctx.room
        # Watch for rival Emcees from the first moment (also ones whose marker arrives late).
        room.on("participant_connected", self._on_participant_connected)
        room.on("participant_attributes_changed", self._on_attributes_changed)
        rivals = self._rival_emcees()
        alive = await asyncio.gather(*(self._is_alive(r) for r in rivals))
        if any(a is True for a in alive):
            logger.warning("another %s is already live in room %s; this one leaves", self.event.cohost_name, room.name)
            self._closing = True
            self.ctx.shutdown(reason="duplicate emcee")
            return
        for rival, state in zip(rivals, alive):
            if state is None:  # didn't answer in time: keep checking with the shared tie-break
                self._watch_rival(rival)
        for p in list(room.remote_participants.values()):
            if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT and p.identity not in rivals:
                self._watch_rival(p.identity)  # an agent not (yet) marked as an Emcee

        room.local_participant.register_rpc_method(RPC_METHOD, self._on_rpc)
        self.ctx.add_shutdown_callback(self._on_shutdown)

        await self._publish_attributes()
        await self._start_session(self._restore_ctx(self._initial_history))
        if not self._initial_history and self.show == ShowState.from_dict(None):
            self._save_now()  # a fresh start replaces any older copy left in the room right away
        self._spawn(self._heartbeat())
        self._spawn(self._idle_watch())
        restored = f", remembering {len(self._initial_history)} earlier lines" if self._initial_history else ""
        self._notice(f"{self.event.cohost_name} is live in room {room.name} (mode: {self.mode.value}{restored})")
        if self.settings.greet_on_start and not self._initial_history:
            self._reply(None, OPERATOR + CUES["intro"], answer=False)

    async def _start_session(self, chat_ctx: llm.ChatContext | None) -> None:
        s = self.settings
        self.stt = build_stt(s, self.event, self.show)
        self.tts = build_tts(s, self.event)
        self.llm = build_llm(s)
        session: AgentSession = AgentSession(
            stt=self.stt.stt,
            llm=self.llm,
            tts=self.tts.tts,
            vad=self.vad,
            turn_handling=turn_handling(s, build_turn_detector(s)),
            user_away_timeout=None,
            conn_options=session_conn_options(),
        )
        for emitter, event_name, handler in self._provider_handlers:  # from a replaced session
            with contextlib.suppress(Exception):
                emitter.off(event_name, handler)
        self._provider_handlers = []
        for kind, component, adapter in (
            ("stt", self.stt.stt, stt.FallbackAdapter),
            ("llm", self.llm, llm.FallbackAdapter),
            ("tts", self.tts.tts, tts.FallbackAdapter),
        ):
            if isinstance(component, adapter):
                handler = (lambda ev, kind=kind, component=component: self._on_provider_change(kind, component, ev))
                component.on(f"{kind}_availability_changed", handler)
                self._provider_handlers.append((component, f"{kind}_availability_changed", handler))
        if isinstance(self.tts.tts, VoiceChain):
            out = (lambda ev, chain=self.tts.tts: self._notice(out_for_show_notice(chain, ev)))
            self.tts.tts.on("voice_out_for_show", out)
            self._provider_handlers.append((self.tts.tts, "voice_out_for_show", out))
        session.on("agent_state_changed", self._on_agent_state)
        session.on("user_state_changed", self._on_user_state)
        session.on("user_input_transcribed", self._on_transcribed)
        session.on("conversation_item_added", self._on_item)
        session.on("close", self._on_close)
        session.on("error", self._on_error)
        self.agent = EmceeAgent(self, instructions=build_instructions(self.event, self.show), chat_ctx=chat_ctx)
        self.session = session
        self._speaking_since = None
        self._user_speaking = False  # the new session's speech detector starts from silence
        self._answer = None
        await session.start(agent=self.agent, room=self.ctx.room, room_options=room_options(s))

    async def _restart_session(self) -> None:
        now = time.monotonic()
        self._restart_times.append(now)
        if sum(1 for t in self._restart_times if now - t < 300) > 6:
            self._notice(f"{self.event.cohost_name} keeps failing; giving up. Check the agent logs and the internet.")
            self.ctx.shutdown(reason="too many session failures")
            return
        self._notice(f"{self.event.cohost_name} hit an error; restarting its voice pipeline in 3 seconds…")
        self._cancel_followup()
        await asyncio.sleep(3)
        if self._closing:
            return
        if self.tts is not None:
            await self.tts.aclose()  # else the old voices' probes and ElevenLabs' warm socket run on
        memory = (
            self.agent.chat_ctx.copy(exclude_instructions=True, exclude_config_update=True)
            if self.agent
            else self._restore_ctx(self._initial_history)
        )
        try:
            await self._start_session(memory)
            self._notice(f"{self.event.cohost_name} is back.")
        except Exception:  # noqa: BLE001
            logger.exception("session restart failed")
            self._spawn(self._restart_session())

    async def _heartbeat(self) -> None:
        while not self._closing:
            await asyncio.sleep(HEARTBEAT_S)
            self._save_now()

    async def _idle_watch(self) -> None:
        """No operator console for idle_exit_min (the show is over, or only a stage display was
        left on): save and leave, so a cloud session doesn't run all night. Connecting the
        console summons Emcee again, and it comes back remembering the show."""
        limit_s = self.settings.idle_exit_min * 60
        if limit_s <= 0:
            return
        last_operator = time.monotonic()
        while not self._closing:
            await asyncio.sleep(IDLE_CHECK_S)
            if any((p.attributes or {}).get("emcee.role") in OPERATOR_ROLES
                   for p in self.ctx.room.remote_participants.values()):
                last_operator = time.monotonic()
            elif time.monotonic() - last_operator >= limit_s:
                logger.info("no operator console for %.0f min: saving and leaving the room", self.settings.idle_exit_min)
                self.ctx.shutdown(reason="no operator")
                return

    def _on_provider_change(self, kind: str, adapter: Any, ev: Any) -> None:
        self._notice(provider_notice(kind, adapter, ev))

    async def _on_shutdown(self, reason: str) -> None:
        self._closing = True
        self._cancel_followup()
        if self._save_handle is not None:
            self._save_handle.cancel()
        duplicate = reason == "duplicate emcee"  # the Emcee that stays owns the room copy
        state = self._save_now(room=False)
        task = self._room_task
        if task is not None and not task.done():
            if self._room_lock.locked() and not duplicate:
                await asyncio.wait({task}, timeout=5.0)  # let a write in flight land before the final one
            task.cancel()
        if self.settings.room_memory and not duplicate:
            await self._write_room_memory(state)
        await self.classifier.aclose()
        logger.info("show state saved (%s)", reason)

    # ==================================================================================
    # the turn gate
    # ==================================================================================
    async def on_host_turn(self, agent: EmceeAgent, msg: llm.ChatMessage) -> None:
        self._last_turn_at = time.time()
        self._cancel_followup()  # a newer host line supersedes a pending yes/no check
        text = (msg.text_content or "").strip()
        metrics = dict(msg.metrics or {})
        stopped = metrics.get("stopped_speaking_at")
        # Not metrics["started_speaking_at"]: LiveKit keeps that from the first sound after the
        # last committed turn, so a laugh during Emcee's line would date a much later line.
        overlapped, since = self._timing(self._utterance_start(stopped))

        # The host addressed Emcee, paused, and carried on: re-join the halves into one line.
        carried = self._take_carry()
        if carried:
            text = f"{carried} {text}".strip()
            msg.content = [text]  # the remembered line reads as one sentence

        decision = self.gate.decide(
            text, mode=self.mode, seconds_since_agent_spoke=since, overlapped_agent_speech=overlapped
        )
        if carried and decision.verdict in (Verdict.LISTEN, Verdict.ASK_CLASSIFIER) and self.mode is not Mode.MANUAL:
            decision = GateDecision(Verdict.REPLY, "named (continued)")

        respond = self._respond_now
        if decision.verdict is Verdict.ECHO:
            self._report(msg.id, text, "echo", decision.reason)
            if respond is not None and not respond.arrived.done():
                respond.arrived.set_result(None)  # nothing more to wait for: Respond now answers at once
            raise StopResponse()  # Emcee's own voice: forget it entirely

        if respond is not None and not respond.capped:
            await self._resume_grace(stopped)
            if self._respond_now is not respond:
                respond = None  # cancelled meanwhile (Stop, a reset, an operator line): the gate decides
        if respond is not None:
            # The operator pressed Respond now while this line was still on its way: answer it,
            # whatever the gate thinks (the operator decided), and remember it like any line.
            if not respond.capped and (self._still_talking(stopped) or self._livekit_has_words()):
                # LiveKit ended the turn mid-line (the rest is still being said, or LiveKit already
                # holds its words): keep this part; the next turn joins it, answered once, whole.
                self._hold(text, name_only=False)
                self._report(msg.id, text, "hold", "operator: Respond now · waiting for the rest")
                raise StopResponse()
            self._respond_now = None  # claimed: the wait's own fallback answer does not run
            self._answer_starting = True  # a press meanwhile is "already answering"
            try:
                await self._remember(agent, msg)
                self._last_user_metrics = metrics
                self._report(msg.id, text, "reply", "operator: Respond now")
                self._respond_now_answers(respond, "cap" if respond.capped else "line")
            finally:
                self._answer_starting = False
                if not respond.arrived.done():
                    respond.arrived.set_result(None)
            raise StopResponse()

        if decision.verdict is Verdict.REPLY:
            still_talking = self._still_talking(stopped)
            name_only = self.gate.detector.is_name_only(text)
            if still_talking or name_only:
                # Answering now would talk over the rest of the question (and lose it: while
                # Emcee speaks, the host's words are not transcribed). Hold and answer it whole.
                self._hold(text, name_only=name_only and not still_talking)
                self._report(msg.id, text, "hold", "addressed, waiting for the rest")
                raise StopResponse()

        context = self._context_lines(agent) if decision.verdict is Verdict.ASK_CLASSIFIER else []
        await self._remember(agent, msg)

        if decision.verdict is Verdict.REPLY:
            self._last_user_metrics = metrics
            self._report(msg.id, text, "reply", decision.reason)
            self._reply(stopped)
        elif decision.verdict is Verdict.ASK_CLASSIFIER and self._still_talking(stopped):
            self._report(msg.id, text, "listen", f"{decision.reason} · host kept talking")
        elif decision.verdict is Verdict.ASK_CLASSIFIER:
            self._last_user_metrics = metrics
            self._start_followup(agent, msg.id, text, decision.reason, stopped, context)
        else:
            self._report(msg.id, text, decision.verdict.value, decision.reason)
        raise StopResponse()

    async def _resume_grace(self, stopped: float | None) -> None:
        """LiveKit may end a turn at a pause in the line: give the host until RESUME_GRACE_S after
        their last word to carry on (then on_host_turn holds this part for the rest)."""
        end = (stopped or self._last_user_activity or time.time()) + RESUME_GRACE_S
        while not self._user_speaking and time.time() < end:
            await asyncio.sleep(0.05)

    def _timing(self, started: float | None) -> tuple[bool, float | None]:
        """(did the host start talking while Emcee's voice could still be in the mic?, seconds since Emcee spoke)"""
        if self._speaking_since is not None:
            return True, 0.0
        if self._last_spoke_end is None:
            return False, None
        ref = started if started else time.time()
        return ref <= self._last_spoke_end + ECHO_TAIL_S, max(0.0, ref - self._last_spoke_end)

    def _utterance_start(self, stopped_at: float | None) -> float | None:
        """Start of the utterance that ended at ``stopped_at``: the VAD segment it ended in, joined
        with the segments right before it (short pauses), but not with an isolated earlier sound."""
        ref = (stopped_at or time.time()) + 0.05
        segs = [s for s in self._segments if s[0] is not None and s[0] <= ref]
        if not segs:
            return None
        start = segs[-1][0]
        for seg_start, seg_end in reversed(segs[:-1]):
            if seg_end is None or start - seg_end > UTTERANCE_GAP_S:
                break
            start = seg_start
        return start

    def _still_talking(self, stopped_at: float | None) -> bool:
        """The host already started talking again, or speech-to-text is still working on words
        (an interim transcript newer than the last final one)."""
        if self._user_speaking:
            return True
        # (recent only: an interim that speech-to-text never finalises must not hold Emcee forever)
        return self._last_interim_at > self._last_final_at and time.time() - self._last_interim_at < 2.0

    async def _remember(self, agent: EmceeAgent, msg: llm.ChatMessage) -> None:
        # No awaits between copy() and update_chat_ctx(): nothing can sneak in between.
        ctx = agent.chat_ctx.copy()
        self._trim(ctx)
        ctx.insert(msg)
        await agent.update_chat_ctx(ctx)
        self._schedule_save()

    async def _remember_text(self, text: str) -> None:
        agent = self.agent
        if agent is None:
            return
        ctx = agent.chat_ctx.copy()
        self._trim(ctx)
        ctx.add_message(role="user", content=text)
        await agent.update_chat_ctx(ctx)
        self._schedule_save()

    def _reply(self, clock_from: float | None, instructions: str | None = None, *, answer: bool = True) -> None:
        """Start Emcee's answer (outside LiveKit's user-turn pipeline; see module docstring).
        answer=False: an operator cue or Say, not an answer to the host (see _answering_newest_line)."""
        session = self.session
        if session is None or self._closing:
            return
        self._reply_clock = clock_from or time.time()
        try:
            if instructions:
                handle = session.generate_reply(instructions=instructions)
            else:
                handle = session.generate_reply()
        except RuntimeError as e:  # session closing / restarting
            logger.warning("could not start a reply: %s", e)
            return
        if answer:
            self._track_answer(handle)

    def _track_answer(self, handle: Any) -> None:
        self._answer, self._answer_turn_at = handle, self._last_turn_at

    def _report(self, msg_id: str | None, text: str, verdict: str, reason: str) -> None:
        logger.info("host [%s · %s] %s", verdict, reason, text)
        self._emit({"type": "host_line", "id": msg_id, "text": text, "verdict": verdict, "reason": reason})
        if verdict != "hold":
            self.store.log("host", text=text, verdict=verdict, reason=reason)

    # -- held lines ("Emcee, ... <pause> ... who opened the show?") ---------------------
    def _hold(self, text: str, *, name_only: bool) -> None:
        self._carry = _Carry(text=text, held_at=time.time(), name_only=name_only)
        if self._carry_task is not None:
            self._carry_task.cancel()
        self._carry_task = self._spawn(self._settle_carry())

    def _take_carry(self) -> str | None:
        carry, self._carry = self._carry, None
        task, self._carry_task = self._carry_task, None
        if task is not None and task is not asyncio.current_task():
            task.cancel()
        if carry is None or time.time() - carry.held_at > CARRY_MAX_AGE_S:
            return None
        return carry.text

    async def _settle_carry(self) -> None:
        """No continuation came: answer the held line once the host has clearly stopped."""
        long_quiet = self.settings.max_endpointing_s + SETTLE_MARGIN_S
        while True:
            await asyncio.sleep(0.15)
            carry = self._carry
            if carry is None:
                return
            if self._user_speaking or self._respond_now is not None:  # (Respond now answers it)
                continue
            now = time.time()
            if carry.name_only and self._last_speech_start <= carry.held_at:
                if now - carry.held_at >= NAME_ONLY_HOLD_S:
                    break
            elif now - max(self._last_user_activity, carry.held_at) >= long_quiet:
                break  # long enough for LiveKit to have committed a continuation if there was one
        text = self._take_carry()
        if not text or self.agent is None or self._closing:
            return
        await self._remember_text(text)
        if self.mode is Mode.MANUAL:
            self._report(None, text, "listen", "manual mode (held line)")
            return
        self._report(None, text, "reply", "named (no continuation)")
        self._reply(self._last_user_activity)

    async def _flush_carry(self, reason: str) -> None:
        text = self._take_carry()
        if text:
            await self._remember_text(text)
            self._report(None, text, "listen", reason)

    # -- follow-ups: classifier in the background, reply drafted meanwhile ----------------
    def _start_followup(
        self, agent: EmceeAgent, msg_id: str, text: str, reason: str, stopped_at: float | None, context: list[str]
    ) -> None:
        self._cancel_followup()
        self._followup_task = self._spawn(
            self._followup(agent, msg_id, text, reason, stopped_at or time.time(), context, time.time())
        )

    def _cancel_followup(self) -> None:
        task, self._followup_task = self._followup_task, None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def _followup(
        self, agent: EmceeAgent, msg_id: str, text: str, reason: str, stopped_at: float, context: list[str], t0: float
    ) -> None:
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        draft = asyncio.ensure_future(self._draft_reply(agent, queue))
        handed_over = False
        try:
            yes, why = await self.classifier.is_addressed(host_line=text, context=context)
            kept_talking = self._user_speaking or self._last_speech_start > t0
            go = yes and not kept_talking and self.mode is Mode.ADDRESSED and self.session is not None
            go = go and not self._closing
            detail = f"{reason} · {why}" + (" · host kept talking" if yes and kept_talking else "")
            self._report(msg_id, text, "reply" if go else "listen", detail)
            if not go or self.session is None:
                return
            first = await queue.get()
            if self._user_speaking or self._last_speech_start > t0 or self.mode is not Mode.ADDRESSED:
                # the host started talking while the reply was being written: don't talk over them
                self._report(msg_id, text, "listen", f"{reason} · host kept talking")
                return
            if first is None:  # the draft failed: answer the normal way
                self._reply(stopped_at)
                return
            self._reply_clock = stopped_at
            self._track_answer(self.session.say(self._drafted(first, queue, draft)))
            handed_over = True
        finally:
            if not handed_over and not draft.done():
                draft.cancel()

    async def _draft_reply(self, agent: EmceeAgent, queue: asyncio.Queue[str | None]) -> None:
        """Emcee's answer straight from the LLM, written while the classifier decides."""
        try:
            if self.llm is None:
                return
            ctx = agent.chat_ctx.copy(exclude_instructions=True, exclude_config_update=True)
            ctx.add_message(role="system", content=agent.instructions, created_at=0.0)
            ctx.add_message(role="system", content=REMINDER.format(name=self.event.cohost_name))
            cap = reply_cap(cue=False)
            stream = self.llm.chat(chat_ctx=ctx)
            try:
                async for chunk in stream:
                    piece = _chunk_text(chunk)
                    if piece:
                        spoken = cap.feed(piece)
                        if spoken:
                            queue.put_nowait(spoken)
                        if cap.done:
                            break
            finally:
                await stream.aclose()
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.warning("drafting a follow-up reply failed: %s", e)
        finally:
            queue.put_nowait(None)

    async def _drafted(
        self, first: str, queue: asyncio.Queue[str | None], draft: asyncio.Future[Any]
    ) -> AsyncIterable[str]:
        try:
            yield first
            while (piece := await queue.get()) is not None:
                yield piece
        finally:
            if not draft.done():
                draft.cancel()  # e.g. the operator pressed Stop

    # -- memory helpers ---------------------------------------------------------------------
    def _trim(self, ctx: llm.ChatContext) -> bool:
        limit = max(10, self.settings.max_history_items)
        if len(ctx.items) <= limit:
            return False
        ctx.truncate(max_items=limit)
        return True

    def _context_lines(self, agent: EmceeAgent) -> list[str]:
        lines: list[str] = []
        for item in agent.chat_ctx.items[-16:]:
            if getattr(item, "type", "") == "message" and item.role in ("user", "assistant"):
                t = (item.text_content or "").strip()
                if t:
                    who = "Host" if item.role == "user" else self.event.cohost_name
                    lines.append(f"{who}: {t[:300]}")
        return lines[-8:]

    def _detector(self) -> NameDetector:
        return NameDetector(self.event.all_aliases, fuzzy_names=[self.event.cohost_name])

    # ==================================================================================
    # session events
    # ==================================================================================
    def _on_agent_state(self, ev: Any) -> None:
        now = time.time()
        if ev.new_state == "speaking":
            self._speaking_since = now
            if self._reply_clock is not None:
                self._last_e2e = max(0.0, now - self._reply_clock)
                self._reply_clock = None
        elif ev.old_state == "speaking":
            self._speaking_since = None
            self._last_spoke_end = now

    def _on_user_state(self, ev: Any) -> None:
        now = time.time()
        self._user_speaking = ev.new_state == "speaking"
        self._last_user_activity = now
        if self._user_speaking:
            start = getattr(ev, "speech_timestamp", None) or now
            self._last_speech_start = start
            self._segments.append([start, None])
        elif ev.old_state == "speaking" and self._segments and self._segments[-1][1] is None:
            self._segments[-1][1] = now

    def _on_transcribed(self, ev: Any) -> None:
        if (ev.transcript or "").strip():
            now = time.time()
            first = max(self._last_final_at, self._last_interim_at) < self._last_speech_start
            self._last_user_activity = now
            if ev.is_final:
                self._last_final_at = now
            else:
                self._last_interim_at = now
            if first and self._respond_now is not None and self._user_speaking:
                logger.info("Respond now: first words %.2f s after the host started", now - self._last_speech_start)

    def _on_item(self, ev: Any) -> None:
        item = ev.item
        if not isinstance(item, llm.ChatMessage):
            return
        text = (item.text_content or "").strip()
        if item.role == "assistant" and text:
            self._last_agent_line = text
            m = dict(item.metrics or {})
            u = self._last_user_metrics
            e2e = m.get("e2e_latency")
            if e2e is None:
                e2e, self._last_e2e = self._last_e2e, None
            timing = {
                "stt_s": u.get("transcription_delay"),
                "turn_s": u.get("end_of_turn_delay"),
                "llm_ttft_s": m.get("llm_node_ttft"),
                "tts_ttfb_s": m.get("tts_node_ttfb"),
                "e2e_s": e2e,
            }
            self._last_user_metrics = {}
            fmt = {k: (f"{v:.2f}s" if isinstance(v, (int, float)) else "-") for k, v in timing.items()}
            logger.info(
                "emcee spoke · e2e %(e2e_s)s · stt %(stt_s)s · turn %(turn_s)s · llm %(llm_ttft_s)s · tts %(tts_ttfb_s)s",
                fmt,
            )
            self._emit({"type": "emcee_line", "id": item.id, "text": text,
                        "interrupted": bool(item.interrupted), "latency_s": e2e, "timing": timing})
            self.store.log("emcee", text=text, interrupted=bool(item.interrupted), timing=timing)
        self._schedule_save()

    def _on_close(self, ev: Any) -> None:
        self._cancel_respond_now()  # its answer would go to a closed session
        reason = getattr(ev.reason, "value", ev.reason)
        logger.warning("agent session closed: %s %s", reason, ev.error or "")
        if self._closing:
            return
        if reason in (CloseReason.ERROR.value, CloseReason.PARTICIPANT_DISCONNECTED.value):
            self._spawn(self._restart_session())

    def _on_error(self, ev: Any) -> None:
        err = ev.error
        source = type(ev.source).__name__
        logger.warning("pipeline error from %s: %s", source, err)
        if getattr(err, "recoverable", True) is False:
            self._notice(f"{source} error: {getattr(err, 'error', err)}"[:300])

    # ==================================================================================
    # duplicate guard: exactly one Emcee per room
    # ==================================================================================
    def _is_emcee(self, p: rtc.RemoteParticipant) -> bool:
        """Another Emcee: an agent with our dispatch name, or any agent publishing Emcee's
        attributes (the laptop's "emcee" and LiveKit Cloud's "emcee-cloud" must not share a room)."""
        if p.kind != rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
            return False
        attrs = p.attributes or {}
        return attrs.get("lk.agent.name", self.settings.agent_name) == self.settings.agent_name or "emcee.cohost" in attrs

    def _rival_emcees(self) -> list[str]:
        return [p.identity for p in self.ctx.room.remote_participants.values() if self._is_emcee(p)]

    async def _is_alive(self, identity: str) -> bool | None:
        """A crashed Emcee can linger in the participant list for a while: only yield to a live
        one. True = answered, False = gone, None = no answer in time (busy or stalled)."""
        try:
            await self.ctx.room.local_participant.perform_rpc(
                destination_identity=identity, method=RPC_METHOD, payload='{"action":"ping"}', response_timeout=3.0
            )
            return True
        except rtc.RpcError as e:
            if e.code in _GONE_RPC:
                return False
            if e.code in _SLOW_RPC:
                return None
            return True  # it answered, e.g. "only the operator can control Emcee"
        except Exception:  # noqa: BLE001
            return None

    def _on_participant_connected(self, p: rtc.RemoteParticipant) -> None:
        if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
            self._watch_rival(p.identity)

    def _on_attributes_changed(self, changed: dict[str, str], participant: rtc.Participant) -> None:
        # an agent that marks itself as an Emcee after we last looked at it
        if (
            isinstance(participant, rtc.RemoteParticipant)
            and participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT
            and "emcee.cohost" in (changed or {})
        ):
            self._watch_rival(participant.identity)

    def _watch_rival(self, identity: str) -> None:
        if identity not in self._resolving and not self._closing:
            self._resolving.add(identity)
            self._spawn(self._resolve_rival(identity))

    async def _resolve_rival(self, identity: str) -> None:
        """Two live Emcees in one room: the one with the larger identity steps aside (its memory
        is on disk and in the room). Both sides run this same rule, so exactly one stays. A
        newcomer that sees us at start-up leaves by itself, hence the initial grace period. An
        agent not marked as an Emcee yet gets a few rounds before it is ignored."""
        try:
            unmarked = 0
            for _ in range(8):
                await asyncio.sleep(4)
                p = self.ctx.room.remote_participants.get(identity)
                if p is None or self._closing:
                    return
                if not self._is_emcee(p):
                    unmarked += 1
                    if unmarked >= 3:
                        return  # some other agent; participant_attributes_changed re-checks it
                    continue
                alive = await self._is_alive(identity)
                if alive is False:
                    return
                if alive is None:
                    continue  # ask again
                if identity < self.ctx.room.local_participant.identity:
                    logger.warning("two Emcees in the room; handing over to %s", identity)
                    self._closing = True
                    self._save_now(room=False)
                    self.ctx.shutdown(reason="duplicate emcee")
                return
        finally:
            self._resolving.discard(identity)

    # ==================================================================================
    # operator commands (RPC)
    # ==================================================================================
    async def _on_rpc(self, data: rtc.RpcInvocationData) -> str:
        caller = self.ctx.room.remote_participants.get(data.caller_identity)
        role = (caller.attributes or {}).get("emcee.role") if caller else None
        if role not in OPERATOR_ROLES:
            raise rtc.RpcError(2003, "only the operator console can control Emcee")
        try:
            cmd = json.loads(data.payload or "{}")
        except json.JSONDecodeError:
            raise rtc.RpcError(2001, "payload must be JSON") from None
        if not isinstance(cmd, dict):
            raise rtc.RpcError(2001, "payload must be a JSON object")
        action = str(cmd.get("action", ""))
        handler = self._commands.get(action)
        if handler is None:
            raise rtc.RpcError(2002, f"unknown action: {action}")
        try:
            result = await handler(cmd) or {}
        except rtc.RpcError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.exception("operator command %s failed", action)
            raise rtc.RpcError(2000, f"{action} failed: {e}"[:200]) from None
        if action not in ("ping", "get_state"):
            logger.info("operator %s: %s", data.caller_identity, action)
        return json.dumps({"ok": True, **result}, ensure_ascii=False)

    def _require_session(self) -> AgentSession:
        if self.session is None:
            raise rtc.RpcError(2004, "Emcee is still starting up")
        return self.session

    async def _operator_speaks(self) -> AgentSession:
        """Before an operator-triggered line: drop pending decisions (a waiting Respond now too:
        the operator took over), keep any held host line."""
        session = self._require_session()
        self._cancel_respond_now()
        self._cancel_followup()
        await self._flush_carry("held line, operator took over")
        return session

    def _state(self, *, with_feed: bool) -> dict[str, Any]:
        state: dict[str, Any] = {
            "mode": self.mode.value,
            "show": self.show.to_dict(),
            "cohost": self.event.cohost_name,
            "agent_state": str(getattr(self.session, "agent_state", "initializing")) if self.session else "initializing",
            "allow_interruptions": self.settings.allow_interruptions,
        }
        if with_feed:
            feed = [dict(e, text=str(e.get("text", ""))[:280]) for e in list(self.feed)[-30:]]
            while feed and len(json.dumps({**state, "feed": feed}, ensure_ascii=False).encode()) > RPC_MAX_BYTES:
                feed.pop(0)
            state["feed"] = feed
        return state

    async def _cmd_ping(self, cmd: dict[str, Any]) -> dict[str, Any]:
        return {}

    async def _cmd_get_state(self, cmd: dict[str, Any]) -> dict[str, Any]:
        return {"state": self._state(with_feed=True)}

    async def _cmd_set_mode(self, cmd: dict[str, Any]) -> dict[str, Any]:
        try:
            self.mode = Mode.parse(str(cmd.get("mode", "")))
        except ValueError as e:
            raise rtc.RpcError(2001, str(e)[:200]) from None
        if self.mode is Mode.MANUAL:
            self._cancel_followup()
        await self._publish_attributes()
        self._schedule_save()
        self._notice(f"Mode set to {self.mode.value}")
        return {"mode": self.mode.value}

    async def _cmd_respond_now(self, cmd: dict[str, Any]) -> dict[str, Any]:
        """Answer the host now. The console shows the returned status: answering, queued (after
        Emcee's current line), waiting (for the host's line still on its way) or already_answering."""
        self._require_session()
        hint = str(cmd.get("hint") or "").strip()[:400]
        instructions = (
            OPERATOR + "The host is waiting for your reaction. Respond right now to the host's most "
            "recent line, in one or two short spoken sentences."
        )
        if hint:
            instructions += f" Angle to take: {hint}"
        waiting = self._respond_now
        if waiting is not None:
            waiting.instructions = instructions  # pressed again while waiting: one answer, latest angle
            return {"status": "waiting"}
        if self._answering_newest_line():
            return {"status": "already_answering"}  # a second answer would be to the same line
        session = await self._operator_speaks()
        if self._emcee_busy():
            # The answer follows Emcee's current line. A host line that completes meanwhile is
            # dropped by LiveKit anyway, so waiting for it would only delay the answer.
            self._reply(None, instructions)
            return {"status": "queued"}
        now = time.time()
        state = self._host_line_state(now)
        if not state:
            self._reply(None, instructions)
            return {"status": "answering"}
        waiting = _RespondNow(instructions, now, asyncio.get_running_loop().create_future())
        self._respond_now = waiting
        logger.info("Respond now: waiting for the host's line (%s)", state)
        waiting.task = self._spawn(self._respond_after_host_line(session, waiting))
        return {"status": "waiting"}

    def _answering_newest_line(self) -> bool:
        """Emcee is already answering the newest host line LiveKit handed over: a reply to it is
        being written or spoken (the gate's, a held line's, a follow-up's or an earlier Respond now)."""
        if self._answer_starting:
            return True
        answer = self._answer
        return answer is not None and not answer.done() and self._answer_turn_at >= self._last_turn_at

    def _emcee_busy(self) -> bool:
        """One of Emcee's lines is being written or spoken: LiveKit drops a host line that ends now."""
        session = self.session
        return self._speaking_since is not None or (session is not None and session.current_speech is not None)

    def _host_line_state(self, now: float) -> str:
        """Is a host line still on its way? "talking": a sound that has words (or is too young to
        have them yet); "held": LiveKit holds words and will hand them over; "stuck": it holds words
        but won't hand them over by itself (a sound with no words keeps its speech detector busy, or
        the final transcript never came); "sound": a sound since the last line that speech-to-text
        may still turn into words; "": nothing is coming."""
        words_at = max(self._last_final_at, self._last_interim_at)
        start = self._last_speech_start
        if self._user_speaking and (
            now - start < FIRST_WORDS_S or (words_at >= start and now - words_at < RECENT_WORDS_S)
        ):
            return "talking"
        turn = livekit_turn(self.session)
        if turn is None:  # can't look inside LiveKit: recent words since the last line it handed over
            if words_at > self._last_turn_at and now - words_at < self.settings.max_endpointing_s + 1.0:
                return "held"
        else:
            final, interim, handing_over = turn
            if handing_over:
                return "held"
            if final:
                quiet = now - self._last_user_activity > self.settings.max_endpointing_s + 0.5
                return "stuck" if self._user_speaking or quiet else "held"
            # (an interim without its final: Deepgram finalises within about a second; a very old
            # one is left from a final that came back empty, and is no line)
            if interim and now - words_at < RESPOND_NOW_MAX_WAIT_S:
                return "held" if now - words_at < RECENT_WORDS_S else "stuck"
        if start > self._last_turn_at and words_at < start:  # a sound since the last line, no words yet
            if now - start < FIRST_WORDS_S:
                return "sound"
            if self.stt is not None and self.stt.words_after_speech() and (
                self._user_speaking or now - self._last_user_activity < WORDS_AFTER_SPEECH_S
            ):
                return "sound"  # this speech-to-text writes only once the host has stopped
        return ""

    def _livekit_has_words(self) -> bool:
        turn = livekit_turn(self.session)
        if turn is None:
            return max(self._last_final_at, self._last_interim_at) > self._last_turn_at
        return bool(turn[0] or turn[1])

    async def _respond_after_host_line(self, session: AgentSession, waiting: _RespondNow) -> None:
        """Wait for the host's line; on_host_turn answers it when LiveKit hands it over.

        LiveKit hands a line over once its turn detector says the host is done (0.3-1.5 s after
        their last word); a new sound cancels that check, and a line that completes while one of
        Emcee's lines is current is dropped. So the answer must not start while words are still on
        their way, and the turn is never ended here while the host talks (that would cut the line
        in two). Only when LiveKit holds words but does not hand them over (a sound with no words
        keeps its speech detector busy, or the final transcript never came) is the turn ended here.
        After RESPOND_NOW_MAX_WAIT_S it stops waiting and answers what was heard."""
        why = "no line"
        try:
            give_up = waiting.pressed_at + RESPOND_NOW_MAX_WAIT_S
            settle = self.settings.max_endpointing_s + 0.5
            ended_at = 0.0
            while not waiting.arrived.done() and self.session is session and not self._closing:
                now = time.time()
                state = self._host_line_state(now)
                if not state:
                    break
                if now >= give_up:
                    why = "cap"
                    waiting.capped = True
                    logger.warning("Respond now: host line still %s after %.0f s; answering what was heard",
                                   state, RESPOND_NOW_MAX_WAIT_S)
                    ending = self._livekit_has_words()
                    if ending:
                        await self._end_host_turn(session)
                    if ending or state in ("held", "stuck"):  # a line is (being) handed over: answer it
                        with contextlib.suppress(asyncio.TimeoutError):
                            await asyncio.wait_for(asyncio.shield(waiting.arrived), settle)
                    break
                if state == "stuck" and now - ended_at > settle:
                    ended_at = now
                    await self._end_host_turn(session)
                    continue
                await asyncio.wait({waiting.arrived}, timeout=0.1)
        finally:
            if self._respond_now is waiting:  # not answered by on_host_turn
                self._respond_now = None
                self._answer_starting = True
                try:
                    text = self._take_carry()  # the part of the line held for its rest, which never came
                    if text and self.agent is not None and not self._closing:
                        await self._remember_text(text)
                        self._report(None, text, "reply", "operator: Respond now")
                        why = "line" if why == "no line" else why
                    self._respond_now_answers(waiting, why)
                finally:
                    self._answer_starting = False

    async def _end_host_turn(self, session: AgentSession) -> None:
        """Make LiveKit end the host's turn now (the newest interim counts as said); it hands the
        line over through on_host_turn after its usual end-of-turn delay."""
        wait = END_TURN_TRANSCRIPT_S
        try:
            await asyncio.wait_for(
                session.commit_user_turn(transcript_timeout=wait, stt_flush_duration=wait), timeout=wait + 0.5
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.warning("Respond now: could not end the host's turn (%s)", e or type(e).__name__)

    def _respond_now_answers(self, waiting: _RespondNow, why: str) -> None:
        waited = time.time() - waiting.pressed_at
        logger.info("Respond now: answering %.2f s after the press (%s)", waited, why)
        self._emit({"type": "respond_now", "status": "answering", "why": why, "waited_s": round(waited, 2)}, keep=False)
        self._reply(waiting.pressed_at, waiting.instructions)

    def _cancel_respond_now(self) -> None:
        waiting, self._respond_now = self._respond_now, None
        if waiting is not None and waiting.task is not None and waiting.task is not asyncio.current_task():
            waiting.task.cancel()

    async def _cmd_say(self, cmd: dict[str, Any]) -> dict[str, Any]:
        text = str(cmd.get("text") or "").strip()[:1000]
        if not text:
            raise rtc.RpcError(2001, "nothing to say")
        session = await self._operator_speaks()
        if cmd.get("verbatim", True):
            self._reply_clock = time.time()
            session.say(text)
        else:
            self._reply(
                None,
                OPERATOR + "Say the following to the audience in your own words, as one or two lively "
                f"spoken sentences: {text}",
                answer=False,
            )
        return {}

    async def _cmd_cue(self, cmd: dict[str, Any]) -> dict[str, Any]:
        cue = str(cmd.get("cue") or "")
        instructions = CUES.get(cue)
        if instructions is None:
            raise rtc.RpcError(2002, f"unknown cue: {cue}")
        await self._operator_speaks()
        self._reply(None, OPERATOR + instructions, answer=False)
        return {}

    async def _cmd_stop(self, cmd: dict[str, Any]) -> dict[str, Any]:
        session = self._require_session()
        self._cancel_respond_now()
        self._cancel_followup()
        await self._flush_carry("held line, operator pressed Stop")
        session.interrupt(force=True)
        return {}

    async def _cmd_set_show(self, cmd: dict[str, Any]) -> dict[str, Any]:
        updates = {k: cmd[k] for k in ShowState.__dataclass_fields__ if k in cmd}
        self.show = ShowState.from_dict({**self.show.to_dict(), **updates})
        await self._refresh_brain()
        on_stage = f" · now on stage: {self.show.now_on_stage}" if self.show.now_on_stage else ""
        self._notice("Show notes updated" + on_stage)
        return {"show": self.show.to_dict()}

    async def _cmd_reload_event(self, cmd: dict[str, Any]) -> dict[str, Any]:
        if isinstance(cmd.get("lineup"), list):
            # Hosted console: the running order as currently deployed with the pages. (A cloud
            # Emcee's own event.yaml is the copy baked into its image at deploy time.)
            event = replace(self.event, lineup=parse_lineup(cmd["lineup"]))
            source = "the console"
        else:
            try:
                event = load_event(self.settings.event_file)
            except Exception as e:  # noqa: BLE001
                raise rtc.RpcError(2001, f"{self.settings.event_file.name} has an error: {e}"[:200]) from None
            source = self.settings.event_file.name
        self.event = event
        self.gate.detector = self._detector()
        old = self.classifier
        self.classifier = FollowupClassifier(
            cohost_name=event.cohost_name, model=self.settings.llm_model, timeout_s=self.settings.classifier_timeout_s
        )
        self._spawn(old.aclose())
        if self.tts is not None:
            self.tts.refresh_voice(self.settings, event)
        await self._refresh_brain()
        self._notice(f"Reloaded the show notes from {source}: {len(event.lineup)} act(s) in the running order")
        if source == "the console":
            return {"acts": len(event.lineup)}  # the console already has the lineup it sent
        return {"event": event.public_dict()}

    async def _cmd_clear_memory(self, cmd: dict[str, Any]) -> dict[str, Any]:
        if self.agent is None:
            raise rtc.RpcError(2004, "Emcee is still starting up")
        self._stop_speaking()
        self._cancel_respond_now()
        self._cancel_followup()
        self._take_carry()
        await self.agent.update_chat_ctx(llm.ChatContext.empty())
        self.gate.echo.clear()
        self._last_agent_line = ""
        self._initial_history = []
        self.feed.clear()  # a console opened from now on no longer gets the earlier lines
        await self._save_everywhere_now()
        self._notice("Memory cleared: Emcee has forgotten the conversation so far (show notes kept)")
        return {}

    async def _cmd_new_show(self, cmd: dict[str, Any]) -> dict[str, Any]:
        """Start the show fresh: forget the rehearsal's conversation, show notes and mode (the
        hosted equivalent of run_show.py --fresh). The running order in event.yaml is kept."""
        if self.agent is None:
            raise rtc.RpcError(2004, "Emcee is still starting up")
        self._stop_speaking()  # a rehearsal line still playing would land in the fresh memory
        self._cancel_respond_now()
        self._cancel_followup()
        self._take_carry()
        try:
            self.mode = Mode.parse(self.settings.mode)
        except ValueError:
            self.mode = Mode.ADDRESSED
        self.show = ShowState.from_dict(None)
        await self.agent.update_chat_ctx(llm.ChatContext.empty())
        self.gate.echo.clear()
        self._last_agent_line = ""
        self._initial_history = []
        self.feed.clear()  # a console opened from now on no longer gets the rehearsal's lines
        await self._refresh_brain()
        await self._save_everywhere_now()  # a restart now must not bring the rehearsal back
        self._notice(f"New show: {self.event.cohost_name}'s memory, mode ({self.mode.value}) and show notes were reset")
        return {"mode": self.mode.value, "show": self.show.to_dict()}

    async def _refresh_brain(self) -> None:
        if self.agent is not None:
            await self.agent.update_instructions(build_instructions(self.event, self.show))
        if self.stt is not None:
            self.stt.refresh_vocabulary(self.event, self.show)
        await self._publish_attributes()
        self._schedule_save()

    # ==================================================================================
    # talking to the pages
    # ==================================================================================
    async def _publish_attributes(self) -> None:
        try:
            await self.ctx.room.local_participant.set_attributes(
                {
                    "emcee.mode": self.mode.value,
                    "emcee.show": json.dumps(self.show.to_dict(), ensure_ascii=False),
                    "emcee.cohost": self.event.cohost_name,
                }
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("could not publish attributes: %s", e)

    def _emit(self, evt: dict[str, Any], *, keep: bool = True) -> None:
        """Send an event to the operator pages; keep=False: a passing status, not a feed line."""
        evt.setdefault("ts", time.time())
        if keep:
            self.feed.append(evt)
        operators = [
            p.identity
            for p in self.ctx.room.remote_participants.values()
            if (p.attributes or {}).get("emcee.role") in OPERATOR_ROLES
        ]
        if operators:
            self._spawn(self._send(json.dumps(evt, ensure_ascii=False), operators))

    async def _send(self, payload: str, to: list[str]) -> None:
        try:
            await self.ctx.room.local_participant.send_text(payload, topic=EVENTS_TOPIC, destination_identities=to)
        except Exception as e:  # noqa: BLE001
            logger.debug("could not send event: %s", e)

    def _notice(self, text: str) -> None:
        logger.info(text)
        self._emit({"type": "notice", "text": text})

    # ==================================================================================
    # memory on disk
    # ==================================================================================
    def _schedule_save(self) -> None:
        if self._save_handle is not None:
            self._save_handle.cancel()
        self._save_handle = asyncio.get_event_loop().call_later(1.0, self._save_now)

    def _save_now(self, *, room: bool = True) -> dict[str, Any]:
        self._save_handle = None
        state = self.store.save(mode=self.mode.value, show=self.show.to_dict(), history=self._history())
        if room and self.settings.room_memory and not self._closing:
            self._room_dirty = True
            if self._room_task is None or self._room_task.done():
                self._room_task = self._spawn(self._room_saver())
        return state

    async def _save_everywhere_now(self) -> None:
        """Both copies, now: skips the room copy's throttle (for resets that must stick). The
        room write runs in the background (in order, after any write in flight: the lock), so
        the operator's command answers at once even when LiveKit's API is slow."""
        if self._save_handle is not None:
            self._save_handle.cancel()
            self._save_handle = None
        state = self._save_now(room=False)
        if self.settings.room_memory:
            self._room_dirty = False  # a queued refresh would only write this same state again
            self._spawn(self._write_room_memory(state))
            await asyncio.sleep(0)  # let it take the lock now, ahead of any later refresh

    def _stop_speaking(self) -> None:
        if self.session is not None:
            with contextlib.suppress(Exception):
                self.session.interrupt(force=True)

    async def _room_saver(self) -> None:
        """Refresh the room copy of the memory: at most every ROOM_SAVE_INTERVAL_S, always with
        the latest state, never more than one write in flight."""
        while self._room_dirty and not self._closing:
            wait = ROOM_SAVE_INTERVAL_S - (time.monotonic() - self._room_saved_at)
            if wait > 0:
                await asyncio.sleep(wait)
            if self._closing:
                return
            self._room_dirty = False
            state = self.store.snapshot(mode=self.mode.value, show=self.show.to_dict(), history=self._history())
            await self._write_room_memory(state)

    async def _write_room_memory(self, state: dict[str, Any]) -> None:
        async with self._room_lock:
            await self._write_room_memory_locked(state)

    async def _write_room_memory_locked(self, state: dict[str, Any]) -> None:
        metadata = pack_room_memory(self.ctx.room.metadata or "", state)
        if metadata is None:
            if not self._room_warned:
                self._room_warned = True
                logger.warning("room metadata is used by something else; the memory stays on disk only")
            return
        try:
            await asyncio.wait_for(
                self.ctx.api.room.update_room_metadata(
                    api.UpdateRoomMetadataRequest(room=self.ctx.room.name, metadata=metadata)
                ),
                timeout=5.0,
            )
            self._room_saved_at = time.monotonic()
        except Exception as e:  # noqa: BLE001 - the copy on disk is still there
            if getattr(e, "status", None) == 404:  # the room already closed (end of a show)
                logger.info("room closed: show memory kept on disk only")
            elif not self._room_warned:
                self._room_warned = True
                logger.warning("could not keep the show memory in the room: %s", e)

    def _history(self) -> list[dict[str, Any]]:
        if self.agent is None:
            return self._initial_history
        out: list[dict[str, Any]] = []
        for item in self.agent.chat_ctx.items:
            if getattr(item, "type", None) == "message" and item.role in ("user", "assistant"):
                t = (item.text_content or "").strip()
                if t:
                    out.append({"role": item.role, "text": t, "created_at": item.created_at})
        return out

    def _restore_ctx(self, history: list[dict[str, Any]]) -> llm.ChatContext | None:
        if not history:
            return None
        ctx = llm.ChatContext.empty()
        for h in history[-self.settings.max_history_items :]:
            role, text = h.get("role"), str(h.get("text") or "").strip()
            if role in ("user", "assistant") and text:
                ctx.add_message(role=role, content=text)
        return ctx

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task
