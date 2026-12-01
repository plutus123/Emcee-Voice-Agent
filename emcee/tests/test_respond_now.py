"""Respond now: the operator's "answer the host now" button, against LiveKit's real turn handling.

Seen live on 1 Dec: the operator pressed R as the host finished a line, Emcee answered the line
before it, and LiveKit dropped the new line ("skipping reply to user input, current speech
generation cannot be interrupted"). Then a reviewer found the first fix still lost the line when
any sound started while LiveKit's turn detector was deciding, and answered fragments when R was
pressed mid-line.

Runs a real LiveKit AgentSession with Emcee's own turn settings (min/max endpointing 0.3/1.5 s)
and a scripted mic, speech detector, speech-to-text, turn detector, brain and voice, so LiveKit's
turn handling is part of the test. Each scenario checks how many answers there are, what the
answer's context ends with, that LiveKit dropped nothing, that the line is in memory and in the
console feed, and how long the press took to reach the brain."""

from __future__ import annotations

import asyncio
import json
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
from livekit.plugins import openai as lk_openai

import cohost.emcee as emcee
from cohost.config import Settings
from cohost.pipeline import SttBundle, TtsBundle

MIC_RATE = 16000
VOICE_RATE = 24000
REPLY = "I'm great, thanks for asking!"
REPLY_AUDIO_S = 1.5  # long enough that a line landing during the reply meets it still playing
LATE_LINE = "Hey. How are you?"
SKIPPED = "skipping reply to user input"
SURE, UNSURE = 0.9, 0.02  # turn detector: "the host is done" / "they will go on" (threshold 0.15)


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


class TurnDetector:
    """LiveKit's turn detector, scripted: a fixed end-of-turn probability. Below the 'unlikely'
    threshold (Emcee's 0.15) LiveKit waits max-endpointing (1.5 s) after the host's last word
    before handing the line over, else min-endpointing (0.3 s)."""

    model = "scripted-turn-detector"
    provider = "test"

    def __init__(self, probability: float) -> None:
        self.probability = probability
        self.calls = 0

    async def unlikely_threshold(self, language: Any) -> float:
        return 0.15

    async def supports_language(self, language: Any) -> bool:
        return True

    async def predict_end_of_turn(self, chat_ctx: llm.ChatContext, *, timeout: float | None = None) -> float:
        self.calls += 1
        return self.probability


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
    """Emcee's voice: every line plays for `seconds`."""

    def __init__(self, seconds: float = REPLY_AUDIO_S) -> None:
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False), sample_rate=VOICE_RATE, num_channels=1)
        self.seconds = seconds

    def synthesize(self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS) -> tts.ChunkedStream:
        return _Spoken(tts=self, input_text=text, conn_options=conn_options)


class _Spoken(tts.ChunkedStream):
    async def _run(self, output_emitter: Any) -> None:
        output_emitter.initialize(request_id="test", sample_rate=VOICE_RATE, num_channels=1, mime_type="audio/pcm")
        output_emitter.push(b"\0\0" * int(VOICE_RATE * self._tts.seconds))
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
async def make_stage(tmp_path, monkeypatch):
    """Start an Emcee (EmceeShow._start_session, as in a show) on the scripted mic and voice."""
    made: list[SimpleNamespace] = []

    async def make(*, detector: float | None = None, reply_s: float = REPLY_AUDIO_S, mode: str = "addressed",
                   words_after_speech: bool = False) -> SimpleNamespace:
        ears, brain = Ears(), Brain()
        mic, speaker = Mic(), Speaker()
        turns = TurnDetector(detector) if detector is not None else None
        sent: list[dict[str, Any]] = []

        class TestSession(AgentSession):
            def __init__(self, **kwargs: Any) -> None:  # closing waits 2 s for a last transcript; not here
                super().__init__(**kwargs, session_close_transcript_timeout=0.1)

            async def start(self, agent: Any, **_: Any) -> None:  # no room: the scripted mic and speaker
                self.input.audio = mic
                self.output.audio = speaker
                await super().start(agent=agent, record=False)

        async def send_text(payload: str, **_: Any) -> None:  # what the operator console receives
            sent.append(json.loads(payload))

        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-never-used")  # the follow-up classifier's client; never called
        monkeypatch.setattr(emcee, "AgentSession", TestSession)
        monkeypatch.setattr(emcee, "build_stt", lambda *a: SttBundle(stt=ScriptedSTT(ears)))
        monkeypatch.setattr(SttBundle, "words_after_speech", lambda self: words_after_speech)
        monkeypatch.setattr(emcee, "build_tts", lambda *a: TtsBundle(tts=Voice(reply_s), primary="openai"))
        monkeypatch.setattr(emcee, "build_llm", lambda *a: brain)
        monkeypatch.setattr(emcee, "build_turn_detector", lambda *a: turns)
        settings = replace(
            Settings.from_env(), state_dir=tmp_path / f"show{len(made)}", room_memory=False, fallbacks=False,
            followup_classifier=False, allow_interruptions=False, min_endpointing_s=0.3, max_endpointing_s=1.5,
            greet_on_start=False, mode=mode, restore_window_min=0,
        )
        console = SimpleNamespace(identity="mic-bridge", attributes={"emcee.role": "console"})
        room = SimpleNamespace(name="respond-now-test", remote_participants={"mic-bridge": console},
                               local_participant=SimpleNamespace(identity="emcee-test", set_attributes=_nothing,
                                                                 send_text=send_text))
        ctx = SimpleNamespace(job=SimpleNamespace(room=SimpleNamespace(name=room.name, metadata="")), room=room,
                              shutdown=lambda **_: None, add_shutdown_callback=lambda cb: None)
        show = emcee.EmceeShow(ctx, settings, ScriptedVAD(ears))
        earlier = llm.ChatContext.empty()
        earlier.add_message(role="user", content="Welcome everyone to the Shine-on talent show!")
        earlier.add_message(role="assistant", content="What a crowd tonight!")
        await show._start_session(earlier)
        await asyncio.sleep(0.3)  # mic and recognisers running
        st = SimpleNamespace(show=show, ears=ears, brain=brain, turns=turns, sent=sent)
        made.append(st)
        return st

    yield make
    for st in made:
        st.show._closing = True
        await st.show.session.aclose()


@pytest_asyncio.fixture
async def stage(make_stage):
    return await make_stage()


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


async def _settled(st: SimpleNamespace, extra: float = 0.6) -> None:
    """The first answer was asked for and has been spoken; long enough after for a second one."""
    await _until(lambda: st.brain.calls, timeout=12)
    await _until(lambda: _done_speaking(st.show) and st.show.session.current_speech is None, timeout=12)
    await asyncio.sleep(extra)


def _hosts(show: emcee.EmceeShow) -> list[dict[str, Any]]:
    return [e for e in show.feed if e.get("type") == "host_line"]


def _answered(st: SimpleNamespace, caplog: Any, pressed: float, line: str, *, within: float, after: float = 0.0) -> float:
    """Exactly one answer, to `line`, which is remembered and in the console feed, with nothing
    dropped by LiveKit; `after` <= press-to-brain time < `within`. Returns that time."""
    show, brain = st.show, st.brain
    assert len(brain.calls) == 1, f"{len(brain.calls)} answers: {[c[1][-1] for c in brain.calls]}"
    at, seen = brain.calls[0]
    assert seen[-1] == f"user: {line}", f"answered after {seen[-1]!r}"
    assert SKIPPED not in caplog.text, "LiveKit dropped a host line"
    assert f"user: {line}" in _memory(show)
    shown = [e for e in _hosts(show) if e["verdict"] != "hold"]
    assert shown and shown[-1]["text"] == line and shown[-1]["verdict"] == "reply", shown
    assert "Respond now" in shown[-1]["reason"]
    waited = at - pressed
    assert after <= waited < within, f"answered {waited:.2f} s after the press"
    return waited


async def _press(show: emcee.EmceeShow, **cmd: Any) -> tuple[float, str]:
    pressed = time.time()
    res = await show._cmd_respond_now(cmd)
    return pressed, res.get("status", "")


async def _line_then_silence(ears: Ears) -> None:
    """The host says LATE_LINE (two interims) and stops; its final transcript is still to come."""
    ears.host_starts()
    ears.words("Hey how", final=False)
    await asyncio.sleep(0.6)
    ears.words("Hey. How are you", final=False)
    await asyncio.sleep(0.3)
    ears.host_stops()
    await asyncio.sleep(0.1)


# ===========================================================================================
# 1. pressed just after the line (the live case): its final transcript lands after the press
# ===========================================================================================
@pytest.mark.asyncio
@pytest.mark.parametrize("final_after_press", [0.3, 0.7])
async def test_respond_now_answers_the_line_whose_transcript_is_still_on_its_way(make_stage, caplog, final_after_press):
    st = await make_stage(detector=SURE)
    caplog.set_level(logging.WARNING)
    await _line_then_silence(st.ears)
    pressed, status = await _press(st.show)  # the operator presses R as the host finishes the line
    assert status == "waiting"
    await asyncio.sleep(final_after_press)
    st.ears.words(LATE_LINE, final=True)  # ...and its final transcript lands after the press
    await _settled(st)
    _answered(st, caplog, pressed, LATE_LINE, after=final_after_press, within=final_after_press + 0.5)
    assert st.turns.calls >= 1  # LiveKit's turn detector really decided the end of the turn


@pytest.mark.asyncio
@pytest.mark.parametrize("final_after_press", [0.3, 0.7])
async def test_with_an_unsure_turn_detector_the_line_is_answered_when_livekit_hands_it_over(make_stage, caplog, final_after_press):
    """The detector expects more, so LiveKit waits max-endpointing (1.5 s after the last word)."""
    st = await make_stage(detector=UNSURE)
    caplog.set_level(logging.WARNING)
    await _line_then_silence(st.ears)
    pressed, _ = await _press(st.show)
    await asyncio.sleep(final_after_press)
    st.ears.words(LATE_LINE, final=True)
    await _settled(st)
    _answered(st, caplog, pressed, LATE_LINE, after=1.2, within=1.9)  # 1.5 s after the last word
    assert st.turns.calls >= 1


# ===========================================================================================
# 2-3. a pause or a laugh while LiveKit's turn detector is deciding
# ===========================================================================================
@pytest.mark.asyncio
async def test_pressed_in_a_mid_line_pause_the_whole_line_is_answered_once_the_host_finishes(make_stage, caplog):
    st = await make_stage(detector=UNSURE, reply_s=4.0)
    show, ears = st.show, st.ears
    caplog.set_level(logging.WARNING)
    ears.host_starts()
    ears.words("Yeah. Hi", final=False)
    await asyncio.sleep(0.4)
    ears.words("Yeah. Hi, Emcee", final=False)
    await asyncio.sleep(0.4)
    ears.host_stops()
    await asyncio.sleep(0.1)
    pressed, _ = await _press(show)  # in the pause
    await asyncio.sleep(0.3)
    ears.words("Yeah. Hi, Emcee.", final=True)
    await asyncio.sleep(0.5)
    ears.host_starts()  # the host carries on, inside the turn detector's wait
    ears.words("Like, are you", final=False)
    await asyncio.sleep(1.2)
    ears.words("Like, are you excited regarding", final=False)
    await asyncio.sleep(1.0)
    ears.host_stops()
    finished = time.time()
    await asyncio.sleep(0.3)
    ears.words("Like, are you excited regarding the performance?", final=True)
    await _settled(st)
    whole = "Yeah. Hi, Emcee. Like, are you excited regarding the performance?"
    _answered(st, caplog, pressed, whole, after=finished - pressed, within=finished - pressed + 2.0)


@pytest.mark.asyncio
async def test_a_laugh_while_the_turn_detector_decides_still_gets_the_line_answered(make_stage, caplog):
    st = await make_stage(detector=UNSURE, reply_s=4.0)
    show, ears = st.show, st.ears
    caplog.set_level(logging.WARNING)
    ears.host_starts()
    ears.words("Hey. How", final=False)
    await asyncio.sleep(0.4)
    ears.words("Hey. How are you", final=False)
    await asyncio.sleep(0.4)
    ears.host_stops()
    await asyncio.sleep(0.1)
    pressed, _ = await _press(show)
    await asyncio.sleep(0.3)
    ears.words(LATE_LINE, final=True)
    await asyncio.sleep(0.5)
    ears.host_starts()  # 0.3 s of laughter in the room: no words
    await asyncio.sleep(0.3)
    ears.host_stops()
    laugh_over = time.time()
    await _settled(st)
    _answered(st, caplog, pressed, LATE_LINE, after=laugh_over - pressed, within=laugh_over - pressed + 2.0)


# ===========================================================================================
# 4. pressed while the host is still talking: wait for the end, answer the whole line once
# ===========================================================================================
@pytest.mark.asyncio
@pytest.mark.parametrize("detector", [SURE, UNSURE])
@pytest.mark.parametrize("talks_on", [1.0, 3.0])
async def test_pressed_while_the_host_talks_on_answers_the_whole_line_once_they_finish(make_stage, caplog, detector, talks_on):
    st = await make_stage(detector=detector, reply_s=4.0)
    show, ears = st.show, st.ears
    caplog.set_level(logging.WARNING)
    ears.host_starts()
    ears.words("So tonight", final=False)
    await asyncio.sleep(0.4)
    pressed, status = await _press(show)
    assert status == "waiting"
    steps = int(talks_on / 0.5)
    half = (steps - 1) // 2
    for i in range(steps):  # words every 0.5 s: a final for the first sentence mid-line, then the second
        await asyncio.sleep(0.5)
        if i < half:
            ears.words("So tonight we have", final=False)
        elif i == half:
            ears.words("So tonight we have a very special guest.", final=True)
        else:
            ears.words("She came from Pune" if i < steps - 1 else "She came from Pune to sing", final=False)
    ears.host_stops()
    finished = time.time()
    await asyncio.sleep(0.5)  # a slow final: LiveKit ends the turn first (0.3 s, sure detector)
    ears.words("She came from Pune to sing for us.", final=True)
    await _settled(st)
    whole = "So tonight we have a very special guest. She came from Pune to sing for us."
    # (sure detector: LiveKit hands over the first part at the end, the rest 0.3 s after its slow
    # final, and Respond now gives the host RESUME_GRACE_S after that final to carry on)
    limit = finished - pressed + (2.0 if detector == UNSURE else 1.5)
    _answered(st, caplog, pressed, whole, after=finished - pressed, within=limit)


# ===========================================================================================
# 5. pressed before speech-to-text sent any words
# ===========================================================================================
@pytest.mark.asyncio
async def test_pressed_before_any_words_answers_the_line_that_follows(make_stage, caplog):
    st = await make_stage(detector=SURE)
    show, ears = st.show, st.ears
    caplog.set_level(logging.WARNING)
    ears.host_starts()
    await _until(lambda: show._user_speaking)
    pressed, status = await _press(show)
    assert status == "waiting"
    await asyncio.sleep(0.2)
    ears.host_stops()
    await asyncio.sleep(0.2)
    ears.words("Emcee?", final=True)
    await _settled(st)
    _answered(st, caplog, pressed, "Emcee?", after=0.4, within=1.3)


# ===========================================================================================
# 6. nothing on its way: answer at once
# ===========================================================================================
@pytest.mark.asyncio
async def test_respond_now_with_nothing_pending_answers_at_once(stage, caplog):
    show, brain = stage.show, stage.brain
    caplog.set_level(logging.WARNING)
    pressed, status = await _press(show)
    assert status == "answering"
    await _until(lambda: brain.calls)
    answered_at, seen = brain.calls[0]
    assert answered_at - pressed < 0.25  # no wait for a transcript when the host isn't talking
    assert seen[-1] == "assistant: What a crowd tonight!"
    await _until(lambda: _done_speaking(show))
    assert SKIPPED not in caplog.text


@pytest.mark.asyncio
async def test_pressed_after_livekit_handed_the_line_over_answers_at_once(make_stage, caplog):
    """The button's everyday use: the gate only listened to the line, then the operator wants an answer."""
    st = await make_stage(detector=SURE)
    show, ears = st.show, st.ears
    caplog.set_level(logging.WARNING)
    ears.host_starts()
    ears.words("So that was our first act", final=False)
    await asyncio.sleep(0.4)
    ears.host_stops()
    ears.words("So that was our first act.", final=True)
    await _until(lambda: _hosts(show))  # handed over; the gate listened
    await asyncio.sleep(0.3)
    pressed, status = await _press(show)
    assert status == "answering"
    await _settled(st)
    assert len(st.brain.calls) == 1 and st.brain.calls[0][1][-1] == "user: So that was our first act."
    assert st.brain.calls[0][0] - pressed < 0.25
    assert SKIPPED not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("later", [0.2, 3.0])
async def test_a_line_livekit_dropped_while_emcee_spoke_does_not_make_a_press_wait(stage, caplog, later):
    show, ears, brain = stage.show, stage.ears, stage.brain
    caplog.set_level(logging.WARNING)
    await show._cmd_say({"text": "Give it up for the dancers!", "verbatim": True})
    await _until(lambda: show._speaking_since is not None)
    ears.words("wait, Emcee", final=False)  # words in flight when Emcee started
    await asyncio.sleep(0.2)
    ears.words("wait, Emcee, one more thing", final=True)  # LiveKit drops this line under Emcee's
    await _until(lambda: _done_speaking(show) and show.session.current_speech is None)
    assert SKIPPED in caplog.text
    await asyncio.sleep(later)
    pressed, status = await _press(show)
    assert status == "answering"
    await _until(lambda: brain.calls)
    assert brain.calls[0][0] - pressed < 0.25


# ===========================================================================================
# 7. a sound with no words (applause, music): answer once the first-words window has passed
# ===========================================================================================
@pytest.mark.asyncio
@pytest.mark.parametrize("into_the_noise", [0.5, 2.0])
async def test_noise_with_no_words_waits_only_for_the_first_words_window(make_stage, caplog, into_the_noise):
    st = await make_stage(detector=SURE)
    show, ears, brain = st.show, st.ears, st.brain
    caplog.set_level(logging.WARNING)
    ears.host_starts()  # applause: the speech detector hears "speech", speech-to-text no words
    await _until(lambda: show._user_speaking)
    started = time.time()
    await asyncio.sleep(into_the_noise)
    pressed, _ = await _press(show)
    await _until(lambda: brain.calls, timeout=8)
    waited = brain.calls[0][0] - pressed
    # measured: Deepgram's first words come 0.8-1.3 s after the host starts; no longer than 1.5 s
    window_left = max(0.0, started + 1.5 - pressed)
    assert waited < window_left + 0.25, f"waited {waited:.2f} s"
    assert brain.calls[0][1][-1] == "assistant: What a crowd tonight!"
    ears.host_stops()
    await _settled(st)
    assert len(brain.calls) == 1


# ===========================================================================================
# 8. pressed while Emcee speaks another line: queue the answer at once (as before round 5)
# ===========================================================================================
@pytest.mark.asyncio
@pytest.mark.parametrize("line_in_flight", [False, True])
async def test_pressed_while_emcee_speaks_queues_the_answer_at_once(stage, caplog, line_in_flight):
    show, ears, brain = stage.show, stage.ears, stage.brain
    caplog.set_level(logging.WARNING)
    if line_in_flight:
        ears.host_starts()
        ears.words("Emcee, who is", final=False)
        await asyncio.sleep(0.3)
        ears.host_stops()
    await show._cmd_say({"text": "Let's hear it for the Starlight Movers!", "verbatim": True})
    await _until(lambda: show._speaking_since is not None)
    pressed, status = await _press(show)
    assert status == "queued"
    if line_in_flight:
        await asyncio.sleep(0.3)
        ears.words("Emcee, who is next?", final=True)  # lost under Emcee's line, as without the press
    await _until(lambda: brain.calls)
    assert brain.calls[0][0] - pressed < 0.25
    await _settled(stage)
    assert len(brain.calls) == 1
    assert show._respond_now is None


# ===========================================================================================
# 9. pressed while Emcee is already answering the newest line: one answer
# ===========================================================================================
@pytest.mark.asyncio
async def test_pressed_just_after_the_gate_answered_a_named_line_gives_one_answer(make_stage, caplog):
    st = await make_stage(detector=SURE)
    show, ears = st.show, st.ears
    caplog.set_level(logging.WARNING)
    ears.host_starts()
    ears.words("Emcee, how", final=False)
    await asyncio.sleep(0.4)
    ears.host_stops()
    ears.words("Emcee, how are you?", final=True)
    await _until(lambda: _hosts(show))  # the gate is answering it (named)
    await asyncio.sleep(0.1)
    _, status = await _press(show)
    assert status == "already_answering"
    await _settled(st, extra=1.0)
    assert len(st.brain.calls) == 1
    assert _memory(show)[-2:] == ["user: Emcee, how are you?", f"assistant: {REPLY}"]


@pytest.mark.asyncio
async def test_pressing_again_while_emcee_answers_the_respond_now_line_gives_one_answer(make_stage, caplog):
    st = await make_stage(detector=SURE)
    show, ears = st.show, st.ears
    caplog.set_level(logging.WARNING)
    await _line_then_silence(ears)
    pressed, _ = await _press(show)
    await asyncio.sleep(0.3)
    ears.words(LATE_LINE, final=True)
    await _until(lambda: show._respond_now is None and st.brain.calls)
    await asyncio.sleep(0.2)
    _, status = await _press(show, hint="be brief")
    assert status == "already_answering"
    await _settled(st, extra=1.0)
    _answered(st, caplog, pressed, LATE_LINE, within=1.0)


# ===========================================================================================
# 10. the host talks on (or music with words keeps going): stop waiting at the cap
# ===========================================================================================
@pytest.mark.asyncio
async def test_a_host_who_talks_on_is_answered_at_the_cap_with_what_was_heard(make_stage, caplog):
    st = await make_stage(detector=SURE)
    show, ears = st.show, st.ears
    caplog.set_level(logging.WARNING)
    ears.host_starts()
    ears.words("And now", final=False)
    await asyncio.sleep(0.4)
    pressed, status = await _press(show)
    assert status == "waiting"
    words = "And now"
    while time.time() - pressed < emcee.RESPOND_NOW_MAX_WAIT_S + 2.5 and not st.brain.calls:
        await asyncio.sleep(0.5)
        words += " la"
        ears.words(words, final=False)  # a long song with words: never a pause
    await _until(lambda: st.brain.calls, timeout=3)
    at, seen = st.brain.calls[0]
    assert emcee.RESPOND_NOW_MAX_WAIT_S <= at - pressed < emcee.RESPOND_NOW_MAX_WAIT_S + 2.0
    assert seen[-1].startswith("user: And now la la")  # what was heard so far, remembered
    told = [e for e in st.sent if e.get("type") == "respond_now"]
    assert told and told[-1]["why"] == "cap"  # the console says it stopped waiting
    ears.host_stops()
    await _settled(st)
    assert len(st.brain.calls) == 1


# ===========================================================================================
# 11. Stop, Clear memory, New show (and an operator line) cancel a waiting press
# ===========================================================================================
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
@pytest.mark.parametrize("command", ["clear_memory", "new_show"])
async def test_a_reset_cancels_a_waiting_respond_now(stage, command):
    show, ears, brain = stage.show, stage.ears, stage.brain
    ears.host_starts()
    ears.words("rehearsal line", final=False)
    await asyncio.sleep(0.3)
    ears.host_stops()
    _, status = await _press(show)
    assert status == "waiting"
    await show._commands[command]({})
    await asyncio.sleep(0.3)
    ears.words("rehearsal line, are we all set?", final=True)  # no name: the gate alone only listens
    await asyncio.sleep(3.0)
    assert brain.calls == []  # the reset means silence: no answer to a rehearsal line
    assert not any(e["verdict"] == "reply" for e in _hosts(show))
    assert show._respond_now is None


@pytest.mark.asyncio
async def test_a_cue_replaces_a_waiting_respond_now(stage):
    show, ears, brain = stage.show, stage.ears, stage.brain
    ears.host_starts()
    ears.words("Hey. How are", final=False)
    await asyncio.sleep(0.3)
    ears.host_stops()
    await show._cmd_respond_now({})
    await asyncio.sleep(0.2)
    await show._cmd_cue({"cue": "applause"})
    await _settled(stage, extra=2.5)
    assert len(brain.calls) == 1  # the cue only: no Respond-now answer after it
    assert show._respond_now is None


# ===========================================================================================
# 12. the pending words were Emcee's own voice (PA bleed)
# ===========================================================================================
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
    pressed, _ = await _press(show)
    await asyncio.sleep(0.3)
    ears.words(bleed, final=True)
    await _until(lambda: brain.calls)
    assert brain.calls[0][0] - pressed < 0.3 + 0.5  # answered as soon as the echo was recognised
    await _until(lambda: _done_speaking(show))
    assert len(brain.calls) == 1
    assert f"user: {bleed}" not in brain.calls[0][1] and f"user: {bleed}" not in _memory(show)
    assert [e["verdict"] for e in _hosts(show)] == ["echo"]


# ===========================================================================================
# 13. the backup speech-to-text writes only once the host stops (no words while they talk)
# ===========================================================================================
@pytest.mark.asyncio
async def test_with_a_speech_to_text_that_writes_after_the_line_the_late_final_is_answered(make_stage, caplog):
    st = await make_stage(detector=SURE, words_after_speech=True)
    show, ears = st.show, st.ears
    caplog.set_level(logging.WARNING)
    ears.host_starts()
    await asyncio.sleep(1.0)  # talking for a second already: no words yet, and none will come before the end
    pressed, status = await _press(show)
    assert status == "waiting"
    await asyncio.sleep(0.2)
    ears.host_stops()
    await asyncio.sleep(1.4)
    ears.words(LATE_LINE, final=True)  # 1.6 s after the press
    await _settled(st)
    _answered(st, caplog, pressed, LATE_LINE, after=1.6, within=2.3)


def test_the_backup_speech_to_text_is_recognised_as_writing_after_the_line():
    primary = ScriptedSTT(Ears())
    backup = lk_openai.STT(model="gpt-4o-transcribe", api_key="sk-test-never-used", use_realtime=True)
    adapter = stt.FallbackAdapter([primary, backup])
    bundle = SttBundle(stt=adapter, members=[primary, backup])
    assert bundle.words_after_speech() is False  # Deepgram (the primary) writes while the host talks
    adapter._status[0].available = False  # the primary is down: the backup is in use
    assert bundle.words_after_speech() is True
    assert SttBundle(stt=backup, members=[backup]).words_after_speech() is True


# ===========================================================================================
# more: two presses while waiting; what the console is told; LiveKit internals still readable
# ===========================================================================================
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
    statuses = [(await show._cmd_respond_now({}))["status"], (await show._cmd_respond_now({"hint": "tease the next act"}))["status"]]
    await asyncio.sleep(0.3)
    ears.words("Emcee, who is next?", final=True)
    await _settled(stage)
    assert statuses == ["waiting", "waiting"]
    assert len(brain.calls) == 1
    assert brain.calls[0][1][-1] == "user: Emcee, who is next?"
    assert "tease the next act" in brain.instructions[0]  # the latest angle
    assert commits == []  # LiveKit ended the turn itself: the wait never cut it short


@pytest.mark.asyncio
async def test_the_console_is_told_when_a_waiting_press_is_answered(stage):
    show, ears = stage.show, stage.ears
    await _line_then_silence(ears)
    await _press(show)
    await asyncio.sleep(0.3)
    ears.words(LATE_LINE, final=True)
    await _settled(stage)
    told = [e for e in stage.sent if e.get("type") == "respond_now"]
    assert [(e["status"], e["why"]) for e in told] == [("answering", "line")]
    assert not any(e.get("type") == "respond_now" for e in show.feed)  # a passing status, not a feed line


@pytest.mark.asyncio
async def test_livekit_still_keeps_its_turn_where_emcee_reads_it(stage):
    """emcee.livekit_turn reads LiveKit 1.9 internals; a LiveKit upgrade that moves them must fail
    here, not silently make Respond now answer early."""
    show, ears = stage.show, stage.ears
    assert emcee.livekit_turn(show.session) == ("", "", False)
    ears.host_starts()
    ears.words("Hey. How are", final=False)
    await _until(lambda: emcee.livekit_turn(show.session) == ("", "Hey. How are", False))
    ears.words("Hey. How are you?", final=True)
    await _until(lambda: emcee.livekit_turn(show.session) == ("Hey. How are you?", "", False))
    handing_over: list[Any] = []
    on_host_turn = show.on_host_turn

    async def watch(agent: Any, msg: Any) -> None:  # LiveKit cleared its words before this hook runs
        handing_over.append(emcee.livekit_turn(show.session))
        await on_host_turn(agent, msg)

    show.on_host_turn = watch
    ears.host_stops()
    await _until(lambda: _hosts(show))
    assert handing_over == [("", "", True)]
    await _until(lambda: emcee.livekit_turn(show.session) == ("", "", False))


# ===========================================================================================
# more: a held named line, a slow or missing final, a failing end of turn
# ===========================================================================================
@pytest.mark.asyncio
async def test_pressed_while_the_gate_holds_a_named_line_answers_the_rest_with_it(make_stage, caplog):
    """'Emcee,' was held (the host went on); R lands as they stop. LiveKit ends the next turn a
    moment before on_host_turn sees it: the answer must not start in between."""
    st = await make_stage(detector=SURE)
    show, ears = st.show, st.ears
    caplog.set_level(logging.WARNING)
    ears.host_starts()
    ears.words("Emcee", final=False)
    await asyncio.sleep(0.3)
    ears.host_stops()
    await asyncio.sleep(0.05)
    ears.words("Emcee,", final=True)
    await _until(lambda: show._carry is not None)  # only the name: held
    await asyncio.sleep(0.3)
    ears.host_starts()
    ears.words("who opened", final=False)
    await asyncio.sleep(0.4)
    ears.words("who opened the show", final=False)
    await asyncio.sleep(0.3)
    ears.host_stops()
    pressed, _ = await _press(show)
    await asyncio.sleep(0.3)
    ears.words("who opened the show?", final=True)
    await _settled(st)
    _answered(st, caplog, pressed, "who opened the show?", after=0.3, within=1.3)
    assert "user: Emcee," in st.brain.calls[0][1][-3:]  # the held name, remembered just before


@pytest.mark.asyncio
async def test_a_final_slower_than_usual_is_still_answered_whole(make_stage, caplog):
    st = await make_stage(detector=SURE)
    show, ears = st.show, st.ears
    caplog.set_level(logging.WARNING)
    await _line_then_silence(ears)
    pressed, _ = await _press(show)
    await asyncio.sleep(1.6)
    ears.words(LATE_LINE, final=True)  # 2 s after the last interim
    await _settled(st)
    _answered(st, caplog, pressed, LATE_LINE, after=1.6, within=2.3)


@pytest.mark.asyncio
async def test_an_interim_whose_final_never_comes_is_answered_as_said(make_stage, caplog):
    st = await make_stage(detector=SURE)
    show, ears = st.show, st.ears
    caplog.set_level(logging.WARNING)
    await _line_then_silence(ears)  # ...and speech-to-text never sends the final
    pressed, _ = await _press(show)
    await _settled(st)
    waited = _answered(st, caplog, pressed, "Hey. How are you", after=1.5, within=3.5)
    assert waited < emcee.RESPOND_NOW_MAX_WAIT_S


@pytest.mark.asyncio
async def test_when_ending_the_turn_fails_the_press_is_still_answered_once(make_stage, caplog):
    st = await make_stage(detector=SURE)
    show, ears = st.show, st.ears
    caplog.set_level(logging.WARNING)

    def broken(**_: Any) -> Any:
        raise ValueError("boom")

    show.session.commit_user_turn = broken
    await _line_then_silence(ears)  # no final: Respond now has to end the turn itself, and can't
    pressed, _ = await _press(show)
    await _settled(st)
    assert len(st.brain.calls) == 1 and show._respond_now is None
    assert st.brain.calls[0][0] - pressed < emcee.RESPOND_NOW_MAX_WAIT_S + 0.5
    assert "could not end the host's turn (boom)" in caplog.text


@pytest.mark.asyncio
async def test_a_part_held_for_its_rest_is_left_to_respond_now(stage):
    """The held-line timer (_settle_carry) answers a held line once the host is quiet; a part that
    Respond now holds for its rest must be answered by Respond now alone, once, whole."""
    show, ears, brain = stage.show, stage.ears, stage.brain
    end_turn = show._end_host_turn

    async def slow_end_turn(session: Any) -> None:  # LiveKit takes its time: the timer would fire first
        await asyncio.sleep(1.5)
        await end_turn(session)

    show._end_host_turn = slow_end_turn
    await _line_then_silence(ears)  # ...and the final for "Hey. How are you" never comes
    _, status = await _press(show)
    assert status == "waiting"
    show._hold("So tonight we have a very special guest.", name_only=False)  # as Respond now's own hold does
    await _settled(stage, extra=1.0)
    assert len(brain.calls) == 1, [c[1][-1] for c in brain.calls]
    assert brain.calls[0][1][-1] == "user: So tonight we have a very special guest. Hey. How are you"


@pytest.mark.asyncio
async def test_a_press_while_the_answer_to_the_line_is_starting_does_nothing(stage):
    show, ears, brain = stage.show, stage.ears, stage.brain
    remember = show._remember
    statuses: list[str] = []

    async def slow_remember(agent: Any, msg: Any) -> None:  # the second press lands meanwhile
        statuses.append((await show._cmd_respond_now({}))["status"])
        await remember(agent, msg)

    show._remember = slow_remember
    await _line_then_silence(ears)
    await _press(show)
    await asyncio.sleep(0.3)
    ears.words(LATE_LINE, final=True)
    await _settled(stage)
    assert statuses == ["already_answering"]
    assert len(brain.calls) == 1 and brain.calls[0][1][-1] == f"user: {LATE_LINE}"


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["new_show", "clear_memory"])
async def test_a_reset_also_forgets_the_lines_a_newly_opened_console_is_sent(stage, command):
    """The pages may be open to anyone with the address: after New show (the documented after-show
    step) or Clear memory, a console opened later must not get the show's lines."""
    show, ears, brain = stage.show, stage.ears, stage.brain
    secret = "Emcee, our sponsor's private discount code is SHINE-2026"
    ears.host_starts()
    ears.words(secret, final=False)
    await asyncio.sleep(0.4)
    ears.host_stops()
    ears.words(secret, final=True)
    await _settled(stage)
    assert any(e.get("text") == secret for e in (await show._cmd_get_state({}))["state"]["feed"])
    already_sent = len([e for e in stage.sent if e.get("text") == secret])
    await show._commands[command]({})
    feed = (await show._cmd_get_state({}))["state"]["feed"]
    assert [e["type"] for e in feed] == ["notice"], feed  # only the reset's own notice
    assert not any(secret in str(e.get("text")) for e in feed)
    assert already_sent == 1  # (an open console keeps what it was sent: nothing is taken back from it)


@pytest.mark.asyncio
async def test_a_press_waiting_when_the_voice_pipeline_fails_goes_with_it(stage, caplog):
    """The session restarts after an error (3 s or more): an answer then would come out of the blue."""
    from livekit.agents.voice.events import CloseReason

    show, ears, brain = stage.show, stage.ears, stage.brain
    caplog.set_level(logging.INFO)
    ears.host_starts()
    ears.words("so anyway", final=False)
    await asyncio.sleep(0.3)
    _, status = await _press(show)
    assert status == "waiting"
    old = show.session
    old._close_soon(reason=CloseReason.ERROR)  # what LiveKit does after an unrecoverable error
    await _until(lambda: show._respond_now is None, timeout=1.0)  # dropped with the session, not later
    await _until(lambda: show.session is not old, timeout=10)
    await _until(lambda: any(str(e.get("text", "")).endswith("is back.") for e in show.feed), timeout=10)
    await asyncio.sleep(1.0)
    assert show._respond_now is None
    assert brain.calls == []
    pressed, status = await _press(show)  # a press after the restart works as usual
    assert status == "answering"
    await _until(lambda: brain.calls)
    assert brain.calls[0][0] - pressed < 0.25


@pytest.mark.asyncio
async def test_a_line_livekit_ends_at_a_short_pause_is_answered_whole(make_stage, caplog):
    """The turn detector is sure "Yeah. Hi, Emcee." is a whole turn, so LiveKit hands it over at the
    pause; the host carries on 0.5 s after their last word. Respond now answers the whole line once."""
    st = await make_stage(detector=SURE, reply_s=4.0)
    show, ears = st.show, st.ears
    caplog.set_level(logging.WARNING)
    ears.host_starts()
    ears.words("Yeah. Hi, Emcee", final=False)
    await asyncio.sleep(0.4)
    ears.host_stops()
    await asyncio.sleep(0.1)
    pressed, _ = await _press(show)
    await asyncio.sleep(0.1)
    ears.words("Yeah. Hi, Emcee.", final=True)  # LiveKit ends the turn right away
    await asyncio.sleep(0.3)
    ears.host_starts()  # ...and the host goes on
    ears.words("Like, are you", final=False)
    await asyncio.sleep(1.0)
    ears.words("Like, are you excited regarding", final=False)
    await asyncio.sleep(0.8)
    ears.host_stops()
    finished = time.time()
    await asyncio.sleep(0.2)
    ears.words("Like, are you excited regarding the performance?", final=True)
    await _settled(st)
    whole = "Yeah. Hi, Emcee. Like, are you excited regarding the performance?"
    _answered(st, caplog, pressed, whole, after=finished - pressed, within=finished - pressed + 1.2)


@pytest.mark.asyncio
@pytest.mark.parametrize("bleed_from", ["the start of the line", "its last 0.3 s"])
async def test_pa_bleed_after_emcees_line_does_not_hold_the_answer(stage, caplog, bleed_from):
    """While Emcee speaks only speech-to-text gets silence: the speech detector still hears the PA,
    so just after Emcee's line it can still say "speaking", with no words. That is not the host
    talking: a press then answers within the first-words window, never waiting for the cap."""
    show, ears, brain = stage.show, stage.ears, stage.brain
    caplog.set_level(logging.WARNING)
    await show._cmd_say({"text": "Give it up for the Starlight Movers!", "verbatim": True})
    await _until(lambda: show._speaking_since is not None)
    if bleed_from == "its last 0.3 s":
        await asyncio.sleep(REPLY_AUDIO_S - 0.3)
    ears.host_starts()  # Emcee's own voice, picked up by the host mic
    await _until(lambda: _done_speaking(show) and show.session.current_speech is None)
    bleed_started = show._last_speech_start
    await asyncio.sleep(0.3)
    assert show._user_speaking  # the detector still hears the PA tail
    pressed, _ = await _press(show)
    await _until(lambda: brain.calls, timeout=5)
    waited = brain.calls[0][0] - pressed
    assert waited < max(0.0, bleed_started + 1.5 - pressed) + 0.25, f"waited {waited:.2f} s"
    assert brain.calls[0][1][-1] == "assistant: Give it up for the Starlight Movers!"  # no host line in between
    ears.host_stops()
    await _settled(stage)
    assert len(brain.calls) == 1
