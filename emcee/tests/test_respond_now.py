"""Respond now while the host's last words are still on their way (seen live on 1 Dec: the final
transcript landed 0.3-0.7 s after the press, Emcee answered the line before, and LiveKit dropped
the new line: "skipping reply to user input, current speech generation cannot be interrupted").

Runs a real LiveKit AgentSession with Emcee's own turn settings and a scripted mic, speech
detector, speech-to-text, brain and voice, so LiveKit's turn handling is part of the test."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from livekit import rtc
from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, AgentSession, APIConnectOptions, llm, stt, tts, vad
from livekit.agents.language import LanguageCode
from livekit.agents.voice import io

import cohost.emcee as emcee
from cohost.config import Settings
from cohost.pipeline import SttBundle, TtsBundle

MIC_RATE = 16000
VOICE_RATE = 24000
REPLY = "I'm great, thanks for asking!"
REPLY_AUDIO_S = 1.5  # long enough that a line landing during the reply meets it still playing
LATE_LINE = "Hey. How are you?"
SKIPPED = "skipping reply to user input"


async def _relay(heard: asyncio.Queue[Any], audio_in: Any, events_out: Any) -> None:
    """Pass on what the test says was heard, until the session stops sending audio."""
    async def drain() -> None:
        async for _ in audio_in:
            pass

    closed = asyncio.ensure_future(drain())
    try:
        while True:
            nxt = asyncio.ensure_future(heard.get())
            await asyncio.wait({nxt, closed}, return_when=asyncio.FIRST_COMPLETED)
            if not nxt.done():
                nxt.cancel()
                return
            events_out.send_nowait(nxt.result())
    finally:
        closed.cancel()


class Ears:
    """What the scripted speech detector and speech-to-text 'hear': the test says it."""

    def __init__(self) -> None:
        self.vad: asyncio.Queue[vad.VADEvent] = asyncio.Queue()
        self.stt: asyncio.Queue[stt.SpeechEvent] = asyncio.Queue()

    def _speech(self, kind: vad.VADEventType) -> None:
        self.vad.put_nowait(vad.VADEvent(type=kind, samples_index=0, timestamp=time.time(),
                                         speech_duration=0.0, silence_duration=0.0, frames=[]))

    def host_starts(self) -> None:
        self._speech(vad.VADEventType.START_OF_SPEECH)

    def host_stops(self) -> None:
        self._speech(vad.VADEventType.END_OF_SPEECH)

    def words(self, text: str, *, final: bool) -> None:
        kind = stt.SpeechEventType.FINAL_TRANSCRIPT if final else stt.SpeechEventType.INTERIM_TRANSCRIPT
        self.stt.put_nowait(stt.SpeechEvent(type=kind, alternatives=[stt.SpeechData(language=LanguageCode("en"), text=text)]))


class ScriptedVAD(vad.VAD):
    def __init__(self, ears: Ears) -> None:
        super().__init__(capabilities=vad.VADCapabilities(update_interval=0.032))
        self.ears = ears

    def stream(self) -> vad.VADStream:
        return _VADStream(self)


class _VADStream(vad.VADStream):
    async def _main_task(self) -> None:
        await _relay(self._vad.ears.vad, self._input_ch, self._event_ch)


class ScriptedSTT(stt.STT):
    def __init__(self, ears: Ears) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=True, interim_results=True))
        self.ears = ears

    async def _recognize_impl(self, buffer: Any, *, language: Any = None, conn_options: Any = None) -> stt.SpeechEvent:
        raise NotImplementedError

    def stream(self, *, language: Any = None, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS) -> stt.RecognizeStream:
        return _STTStream(stt=self, conn_options=conn_options)


class _STTStream(stt.RecognizeStream):
    async def _run(self) -> None:
        await _relay(self._stt.ears.stt, self._input_ch, self._event_ch)


class Brain(llm.LLM):
    """Answers REPLY at once and keeps the conversation it was shown each time (and, apart, the
    instructions it was given)."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[float, list[str]]] = []
        self.instructions: list[str] = []

    def chat(self, *, chat_ctx: llm.ChatContext, tools: Any = None,
             conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS, **_: Any) -> llm.LLMStream:
        messages = [m for m in chat_ctx.items if getattr(m, "type", "") == "message"]
        seen = [f"{m.role}: {m.text_content}" for m in messages if m.role in ("user", "assistant")]
        self.calls.append((time.time(), seen))
        self.instructions.append(" ".join(m.text_content or "" for m in messages if m.role not in ("user", "assistant")))
        return _Thought(self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options)


class _Thought(llm.LLMStream):
    async def _run(self) -> None:
        self._event_ch.send_nowait(llm.ChatChunk(id="test", delta=llm.ChoiceDelta(role="assistant", content=REPLY)))


class Voice(tts.TTS):
    def __init__(self) -> None:
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False), sample_rate=VOICE_RATE, num_channels=1)

    def synthesize(self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS) -> tts.ChunkedStream:
        return _Spoken(tts=self, input_text=text, conn_options=conn_options)


class _Spoken(tts.ChunkedStream):
    async def _run(self, output_emitter: Any) -> None:
        output_emitter.initialize(request_id="test", sample_rate=VOICE_RATE, num_channels=1, mime_type="audio/pcm")
        output_emitter.push(b"\0\0" * int(VOICE_RATE * REPLY_AUDIO_S))
        output_emitter.flush()


class Mic(io.AudioInput):
    """The mic bridge: 20 ms of silence every 20 ms (the scripted detectors decide what was said)."""

    def __init__(self) -> None:
        super().__init__(label="test-mic")

    async def __anext__(self) -> rtc.AudioFrame:
        await asyncio.sleep(0.02)
        return rtc.AudioFrame(b"\0\0" * (MIC_RATE // 50), MIC_RATE, 1, MIC_RATE // 50)


class Speaker(io.AudioOutput):
    """Plays Emcee's voice in real time, reporting playback like the room does."""

    def __init__(self) -> None:
        super().__init__(label="test-speaker", capabilities=io.AudioOutputCapabilities(pause=False))
        self._pushed = 0.0
        self._playing: asyncio.Task[None] | None = None

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        if not self._pushed:
            self.on_playback_started(created_at=time.time())
        self._pushed += frame.duration

    def flush(self) -> None:
        super().flush()
        if self._pushed:
            duration, self._pushed = self._pushed, 0.0
            self._playing = asyncio.ensure_future(self._play(duration))

    async def _play(self, duration: float) -> None:
        await asyncio.sleep(duration)
        self.on_playback_finished(playback_position=duration, interrupted=False)

    def clear_buffer(self) -> None:
        if self._playing is not None and not self._playing.done():
            self._playing.cancel()
            self.on_playback_finished(playback_position=0.0, interrupted=True)


async def _nothing(*_: Any, **__: Any) -> None:
    return None


@pytest_asyncio.fixture
async def stage(tmp_path, monkeypatch):
    """A started Emcee (EmceeShow._start_session, as in a show) on the scripted mic and voice."""
    ears, brain = Ears(), Brain()
    mic, speaker = Mic(), Speaker()

    class TestSession(AgentSession):
        def __init__(self, **kwargs: Any) -> None:  # closing waits 2 s for a last transcript; not here
            super().__init__(**kwargs, session_close_transcript_timeout=0.1)

        async def start(self, agent: Any, **_: Any) -> None:  # no room: the scripted mic and speaker
            self.input.audio = mic
            self.output.audio = speaker
            await super().start(agent=agent, record=False)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-never-used")  # the follow-up classifier's client; never called
    monkeypatch.setattr(emcee, "AgentSession", TestSession)
    monkeypatch.setattr(emcee, "build_stt", lambda *a: SttBundle(stt=ScriptedSTT(ears)))
    monkeypatch.setattr(emcee, "build_tts", lambda *a: TtsBundle(tts=Voice(), primary="openai"))
    monkeypatch.setattr(emcee, "build_llm", lambda *a: brain)
    monkeypatch.setattr(emcee, "build_turn_detector", lambda *a: None)
    settings = replace(
        Settings.from_env(), state_dir=tmp_path, room_memory=False, fallbacks=False, followup_classifier=False,
        allow_interruptions=False, min_endpointing_s=0.3, max_endpointing_s=1.5, greet_on_start=False,
        mode="addressed", restore_window_min=0,
    )
    room = SimpleNamespace(name="respond-now-test", remote_participants={}, local_participant=SimpleNamespace(
        identity="emcee-test", set_attributes=_nothing, send_text=_nothing))
    ctx = SimpleNamespace(job=SimpleNamespace(room=SimpleNamespace(name=room.name, metadata="")), room=room,
                          shutdown=lambda **_: None, add_shutdown_callback=lambda cb: None)
    show = emcee.EmceeShow(ctx, settings, ScriptedVAD(ears))
    earlier = llm.ChatContext.empty()
    earlier.add_message(role="user", content="Welcome everyone to the Shine-on talent show!")
    earlier.add_message(role="assistant", content="What a crowd tonight!")
    await show._start_session(earlier)
    await asyncio.sleep(0.3)  # mic and recognisers running
    yield SimpleNamespace(show=show, ears=ears, brain=brain)
    show._closing = True
    await show.session.aclose()


async def _until(check, timeout: float = 6.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.02)


def _memory(show: emcee.EmceeShow) -> list[str]:
    return [f"{m.role}: {m.text_content}" for m in show.agent.chat_ctx.items
            if getattr(m, "type", "") == "message" and m.role in ("user", "assistant")]


def _done_speaking(show: emcee.EmceeShow) -> bool:
    return show._last_spoke_end is not None and show._speaking_since is None


@pytest.mark.asyncio
@pytest.mark.parametrize("final_after_press", [0.3, 0.7])
async def test_respond_now_answers_the_line_whose_transcript_is_still_on_its_way(stage, caplog, final_after_press):
    show, ears, brain = stage.show, stage.ears, stage.brain
    caplog.set_level(logging.WARNING)
    ears.host_starts()
    ears.words("Hey how", final=False)
    await asyncio.sleep(0.6)
    ears.words("Hey. How are you", final=False)
    await asyncio.sleep(0.3)
    ears.host_stops()
    await asyncio.sleep(0.1)
    pressed = time.time()
    await show._cmd_respond_now({})  # the operator presses R as the host finishes the line
    await asyncio.sleep(final_after_press)
    ears.words(LATE_LINE, final=True)  # ...and its final transcript lands after the press
    await _until(lambda: brain.calls)
    await _until(lambda: _done_speaking(show))
    await asyncio.sleep(0.3)

    answered_at, seen = brain.calls[0]
    assert len(brain.calls) == 1
    assert seen[-1] == f"user: {LATE_LINE}"  # the answer is to the new line, not the one before
    assert SKIPPED not in caplog.text
    assert f"user: {LATE_LINE}" in _memory(show)  # remembered (memory, saved history)
    lines = [e for e in show.feed if e.get("type") == "host_line"]
    assert lines and lines[-1]["text"] == LATE_LINE and lines[-1]["verdict"] == "reply"
    assert "Respond now" in lines[-1]["reason"]
    assert answered_at - pressed < final_after_press + 0.5  # answered as soon as the line landed


@pytest.mark.asyncio
async def test_respond_now_with_nothing_pending_answers_at_once(stage, caplog):
    show, brain = stage.show, stage.brain
    caplog.set_level(logging.WARNING)
    pressed = time.time()
    await show._cmd_respond_now({})
    await _until(lambda: brain.calls)
    answered_at, seen = brain.calls[0]
    assert answered_at - pressed < 0.25  # no wait for a transcript when the host isn't talking
    assert seen[-1] == "assistant: What a crowd tonight!"
    await _until(lambda: _done_speaking(show))
    assert SKIPPED not in caplog.text


@pytest.mark.asyncio
async def test_pressing_twice_while_waiting_gives_one_answer_with_the_latest_angle(stage):
    show, ears, brain = stage.show, stage.ears, stage.brain
    commits = []
    commit = show.session.commit_user_turn
    show.session.commit_user_turn = lambda **kw: commits.append(kw) or commit(**kw)
    ears.host_starts()
    ears.words("Emcee, who is", final=False)
    await asyncio.sleep(0.4)
    ears.host_stops()
    await show._cmd_respond_now({})
    await show._cmd_respond_now({"hint": "tease the next act"})
    await asyncio.sleep(0.3)
    ears.words("Emcee, who is next?", final=True)
    await _until(lambda: brain.calls)
    await _until(lambda: _done_speaking(show))
    await asyncio.sleep(0.5)
    assert len(brain.calls) == 1
    assert brain.calls[0][1][-1] == "user: Emcee, who is next?"
    assert "tease the next act" in brain.instructions[0]  # the latest angle
    assert len(commits) == 1  # the second press joined the wait already running


@pytest.mark.asyncio
async def test_stop_cancels_a_respond_now_that_is_still_waiting(stage):
    show, ears, brain = stage.show, stage.ears, stage.brain
    ears.host_starts()
    ears.words("so anyway", final=False)
    await asyncio.sleep(0.3)
    await show._cmd_respond_now({})
    await show._cmd_stop({})
    ears.host_stops()
    ears.words("so anyway, that was fun", final=True)
    await asyncio.sleep(2.5)
    assert brain.calls == []  # Stop means silence, also for a Respond now still waiting
    assert "user: so anyway, that was fun" in _memory(show)  # the line itself is still remembered


@pytest.mark.asyncio
async def test_when_the_pending_words_were_emcees_own_voice_it_answers_without_remembering_them(stage):
    show, ears, brain = stage.show, stage.ears, stage.brain
    bleed = "Give it up for the Starlight Movers!"
    await show._cmd_say({"text": bleed, "verbatim": True})
    await _until(lambda: _done_speaking(show))
    ears.host_starts()  # the PA tail of Emcee's line, picked up by the host mic
    ears.words("give it up for the starlight", final=False)
    await asyncio.sleep(0.3)
    ears.host_stops()
    await show._cmd_respond_now({})
    await asyncio.sleep(0.3)
    ears.words(bleed, final=True)
    await _until(lambda: brain.calls)
    await _until(lambda: _done_speaking(show))
    assert len(brain.calls) == 1
    assert f"user: {bleed}" not in brain.calls[0][1] and f"user: {bleed}" not in _memory(show)
    assert [e["verdict"] for e in show.feed if e.get("type") == "host_line"] == ["echo"]
