"""The voice chain when ElevenLabs fails, against a local fake ElevenLabs (no real characters).

The fake speaks ElevenLabs' text-to-dialogue websocket and GET /v1/user/subscription well enough
for the real livekit-plugins-elevenlabs. It bills each sentence it voices and refuses one that
needs more characters than are left (quota_exceeded, then it closes the socket, as ElevenLabs
documents). It can also drop the socket on a given sentence, refuse the key (accept the socket,
send invalid_api_key, then close it; the real service closes ~1.4 s later), answer some sentences
or the account check late, or close every socket at once."""

from __future__ import annotations

import asyncio
import base64
import json
import contextlib
import time
from collections.abc import AsyncIterable
from types import SimpleNamespace

import aiohttp
import pytest
import pytest_asyncio
from aiohttp import web
from livekit import rtc
from livekit.agents import tts, utils
from livekit.agents.tokenize import blingfire
from livekit.agents.tts.fallback_adapter import AvailabilityChangedEvent
from livekit.plugins.elevenlabs import tts as el_tts

from cohost import pipeline
from cohost.emcee import out_for_show_notice
from cohost.pipeline import ElevenLabsVoice, TtsBundle, VoiceChain, speak_by_sentence

SR = 24000
FIRST, SECOND = "Absolutely, it was!", "Give it up for Performer One, everybody!"
LINE = f"{FIRST} {SECOND}"
THIRD = "What a night this is turning out to be, friends."
LONG = ("And now, ladies and gentlemen, please put your hands together for the one, the only, "
        "the absolutely incredible Starlight Movers, who travelled all the way here tonight!")


class FakeElevenLabs:
    def __init__(self) -> None:
        self.credits = self.limit = 10_000
        self.key_ok = True
        self.refuse_handshake = False
        self.drop_on = ""  # drop the socket once, on the first sentence containing this
        self.close_delay = 0.2  # a refused key: the error at once, the close this much later
        self.close_at_once = False  # accept every socket, then close it at once (the key is fine)...
        self.keep_open: set[int] = set()  # ...except these (1 = the first connection), which stay open
        self.slow: dict[str, float] = {}  # a sentence containing the key is answered this much later
        self.account_delay = 0.0  # GET /v1/user/subscription answers this much later...
        self.account_status = 200  # ...with this status (e.g. 503: the account can't be read)
        self.connects = 0
        self.connect_times: list[float] = []
        self.open_sockets = 0
        self.account_checks = 0
        self.received: list[tuple[float, str]] = []  # (when, sentence) for everything it was sent
        self.billed: list[str] = []
        self.base_url = ""
        self._runner: web.AppRunner | None = None

    async def start(self) -> None:
        app = web.Application()
        app.router.add_get("/v1/text-to-dialogue/multi-stream-input", self._dialogue)
        app.router.add_get("/v1/user/subscription", self._subscription)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.base_url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1"

    async def stop(self) -> None:
        await self._runner.cleanup()

    def texts(self, since: float = 0.0) -> list[str]:
        return [text for at, text in self.received if at >= since]

    async def _subscription(self, request: web.Request) -> web.Response:
        self.account_checks += 1
        await asyncio.sleep(self.account_delay)
        if not self.key_ok:
            return web.json_response({"detail": {"status": "invalid_api_key", "code": "invalid_api_key"}}, status=400)
        if self.account_status != 200:
            return web.Response(status=self.account_status, text="upstream unavailable")
        return web.json_response({"tier": "free", "character_count": self.limit - self.credits,
                                  "character_limit": self.limit, "next_character_count_reset_unix": 0})

    async def _dialogue(self, request: web.Request) -> web.StreamResponse:
        self.connects += 1
        self.connect_times.append(time.monotonic())
        if self.refuse_handshake:
            return web.json_response({"detail": {"status": "invalid_api_key"}}, status=401)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.open_sockets += 1
        try:
            if not self.key_ok:
                await ws.send_json({"message": "Invalid API key", "error": "invalid_api_key", "code": 1008})
                await asyncio.sleep(self.close_delay)
                await ws.close(code=1008)
                return ws
            if self.close_at_once and self.connects not in self.keep_open:
                await ws.close()
                return ws
            async for msg in ws:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                data = json.loads(msg.data)
                ctx = data.get("context_id")
                if data.get("close_context"):
                    await ws.send_json({"context_id": ctx, "is_final": True})
                    continue
                text = "".join(i.get("text", "") for i in data.get("inputs") or []).strip()
                if not text:
                    continue  # a context's first message, a keep-alive or an empty flush
                self.received.append((time.monotonic(), text))
                if self.drop_on and self.drop_on in text:
                    self.drop_on = ""
                    await ws.close(code=1011)
                    return ws
                if len(text) > self.credits:
                    await ws.send_json({"message": "This request exceeds your quota.", "error": "quota_exceeded",
                                        "code": 1008})
                    await ws.close(code=1008)
                    return ws
                self.credits -= len(text)
                self.billed.append(text)
                await asyncio.sleep(next((s for part, s in self.slow.items() if part in text), 0.0))
                pcm = b"\x01\x00" * (240 * len(text))  # 10 ms of audio per character
                with contextlib.suppress(ConnectionResetError):  # the client gave up meanwhile
                    await ws.send_json({"context_id": ctx, "audio": base64.b64encode(pcm).decode()})
            return ws
        finally:
            self.open_sockets -= 1


class Backup(tts.TTS):
    """Stands in for Cartesia: notes what it was asked to say; 10 ms of audio per character."""

    def __init__(self) -> None:
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False), sample_rate=SR, num_channels=1)
        self.said: list[str] = []

    @property
    def model(self) -> str:
        return "fake-cartesia"

    @property
    def provider(self) -> str:
        return "fake"

    def synthesize(self, text, *, conn_options=pipeline.DEFAULT_API_CONNECT_OPTIONS):
        return _BackupStream(tts=self, input_text=text, conn_options=conn_options)


class _BackupStream(tts.ChunkedStream):
    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        text = self._input_text.strip()
        self._tts.said.append(text)
        output_emitter.initialize(request_id="backup", sample_rate=SR, num_channels=1, mime_type="audio/pcm")
        output_emitter.push(b"\x02\x00" * (240 * len(text)))
        output_emitter.flush()


@pytest_asyncio.fixture
async def eleven():
    server = FakeElevenLabs()
    await server.start()
    http = aiohttp.ClientSession()
    made: list[tuple[VoiceChain, ElevenLabsVoice]] = []

    def chain():
        voice = ElevenLabsVoice(voice_id="TX3LPaxmHKxFdv7VOQHJ", model="eleven_v4_turbo", encoding="pcm_24000",
                                word_tokenizer=blingfire.SentenceTokenizer(min_sentence_len=8),
                                api_key="fake-key", base_url=server.base_url, http_session=http)
        backup = Backup()
        voices = VoiceChain([voice, backup], sample_rate=SR)
        events: list[tuple[str, str]] = []
        voices.on("tts_availability_changed",
                  lambda ev: events.append(("available" if ev.available else "failed", ev.tts.model)))
        voices.on("voice_out_for_show", lambda ev: events.append(("out", ev.reason)))
        made.append((voices, voice))
        return voices, voice, backup, events

    yield server, chain
    for voices, voice in made:
        await TtsBundle(tts=voices, primary="elevenlabs", elevenlabs_tts=voice).aclose()
    await http.close()
    await server.stop()


async def speak(voices: VoiceChain, line: str | AsyncIterable[str] = LINE) -> float:
    """Says a line the way Emcee does (speak_by_sentence, each sentence through the default
    tts_node's stream handling, text arriving word by word); returns the seconds of audio."""
    conn = pipeline.session_conn_options().tts_conn_options

    async def voice(text):
        async with voices.stream(conn_options=conn) as stream:
            async def forward():
                async for chunk in text:
                    stream.push_text(chunk)
                stream.end_input()

            task = asyncio.create_task(forward())
            try:
                async for ev in stream:
                    yield ev.frame
            finally:
                await utils.aio.cancel_and_wait(task)

    audio = 0.0
    async for frame in speak_by_sentence(words(line) if isinstance(line, str) else line, voice, chain=voices):
        audio += frame.duration
    return audio


async def words(text: str) -> AsyncIterable[str]:
    """Text as an LLM writes it: word by word."""
    for word in text.split(" "):
        yield word + " "
        await asyncio.sleep(0.005)


async def settle(voices: VoiceChain) -> None:
    """Waits for the background work a line leaves behind: account checks and recovery probes."""
    for _ in range(200):
        probes = [s.recovering_stream_task for s in voices._status]
        if not voices._checks and all(t is None or t.done() for t in probes):
            break
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.05)


@pytest.mark.asyncio
@pytest.mark.parametrize("account_delay", [0.0, 0.5])  # 0.5: the account answers after the probe
async def test_a_voice_dropping_between_sentences_hands_the_rest_of_the_line_to_the_backup(eleven, account_delay):
    server, chain = eleven
    server.drop_on = "Performer One"
    server.account_delay = account_delay
    voices, voice, backup, events = chain()
    audio = await speak(voices)
    line_end = time.monotonic()
    assert server.billed == [FIRST]  # ElevenLabs said the first sentence...
    assert backup.said == [SECOND]  # ...and the backup the rest (before: silence after FIRST)
    assert audio == pytest.approx(0.01 * len(FIRST + SECOND), abs=0.05)  # both sentences were heard
    if account_delay:  # the probe is through but the account hasn't answered: not back yet
        await asyncio.wait_for(asyncio.shield(voices._status[0].recovering_stream_task), 2)
        assert not voices._status[0].available and events == [("failed", "eleven_v4_turbo")]
        await speak(voices, "What a night!")
        assert backup.said[-1] == "What a night!"  # and not probed again meanwhile (below)
    await settle(voices)
    probes = server.texts(since=line_end)  # recovery waited for the end of the line
    assert len(probes) == 1 and len(probes[0]) <= pipeline.PROBE_MAX_CHARS
    assert events == [("failed", "eleven_v4_turbo"), ("available", "eleven_v4_turbo")]
    assert not voice.out_for_show  # plenty of characters left: only a hiccup
    await speak(voices, "Thank you, thank you!")
    assert server.billed[-1] == "Thank you, thank you!"  # back on ElevenLabs from the next line


@pytest.mark.asyncio
async def test_recovery_probes_are_short_and_wait_for_the_line_to_end(eleven):
    server, chain = eleven
    server.drop_on = "Absolutely"  # fails on the first sentence: the backup says the whole line
    voices, voice, backup, events = chain()
    started = time.monotonic()
    await speak(voices, f"{LINE} {THIRD}")
    line_end = time.monotonic()
    assert backup.said == [FIRST, SECOND, THIRD]  # no switching back to ElevenLabs mid-line
    assert server.texts(since=started) == [FIRST]  # no recovery probe while the line was spoken
    await settle(voices)
    probes = server.texts(since=line_end)
    assert probes == ["What a night this is turning out to be,"]  # whole words, <= PROBE_MAX_CHARS
    assert events[-1] == ("available", "eleven_v4_turbo")


@pytest.mark.asyncio
async def test_used_up_characters_take_elevenlabs_out_for_the_rest_of_the_session(eleven):
    server, chain = eleven
    server.credits = len(FIRST) + 10  # enough for the first sentence only
    voices, voice, backup, events = chain()
    voices.prewarm()
    await asyncio.sleep(0.1)
    await speak(voices)
    assert server.billed == [FIRST] and backup.said == [SECOND]
    await settle(voices)
    reason = "the ElevenLabs characters for this month are used up (10 left)"
    assert voice.out_for_show == reason and ("out", reason) in events
    assert out_for_show_notice(voices, SimpleNamespace(tts=voice, reason=reason)) == (
        f"Voice: {reason}, so Emcee speaks with fake-cartesia from now on")
    connects, sent = server.connects, len(server.received)
    await speak(voices, "Thank you, thank you!")
    await speak(voices, "Let's hear it for Performer Two!")
    await settle(voices)
    await asyncio.sleep(0.3)
    assert backup.said[-2:] == ["Thank you, thank you!", "Let's hear it for Performer Two!"]
    assert (server.connects, len(server.received)) == (connects, sent)  # no probes, no warm socket
    assert ("available", "eleven_v4_turbo") not in events  # no flip-flopping back to ElevenLabs


@pytest.mark.asyncio
@pytest.mark.parametrize("account_delay, probe_delay", [
    (0.3, 0.6),  # the account answers while the recovery probe is still in flight
    (0.6, 0.0),  # ...or after the probe succeeded
])
async def test_elevenlabs_stays_out_when_its_account_answers_after_the_line(eleven, account_delay, probe_delay):
    """The quota runs out on a line's last sentence, and the account check started then answers
    only after the line, with the recovery probe in flight or already through (a real check takes
    0.75-1.9 s from a laptop). ElevenLabs must not come back after it was taken out."""
    server, chain = eleven
    server.credits = len(FIRST) + 150  # LONG (170 characters) is refused; a probe of it would not be
    server.account_delay = account_delay
    server.slow = {"ladies": probe_delay}  # only the probe: "And now, ladies and gentlemen, please"
    voices, voice, backup, events = chain()
    await speak(voices, f"{FIRST} {LONG}")
    assert server.billed == [FIRST] and backup.said == [LONG]
    probe = voices._status[0].recovering_stream_task
    await settle(voices)
    assert voice.out_for_show.startswith("the ElevenLabs characters for this month are used up")
    assert events == [("failed", "eleven_v4_turbo"), ("out", voice.out_for_show)]  # no "working again"
    if probe_delay:
        assert probe.cancelled()  # cut off: closing the voice would have ended it "successfully"
    # whatever LiveKit reports later, a voice out for the show stays out
    voices.emit("tts_availability_changed", AvailabilityChangedEvent(tts=voice, available=True))
    assert not voices._status[0].available and len(events) == 2
    billed = len(server.billed)
    await speak(voices, "Thank you, thank you!")
    await speak(voices, "Let's hear it for Performer Two!")
    await settle(voices)
    assert len(server.billed) == billed and backup.said[-2:] == ["Thank you, thank you!", "Let's hear it for Performer Two!"]
    assert len(events) == 2


@pytest.mark.asyncio
async def test_a_voice_that_recovers_mid_line_comes_back_only_after_the_line(eleven):
    """exp_edge3's case: ElevenLabs is slow, not down. The recovery probe left by line 1 is answered
    while line 2 is spoken back to back: all of line 2 stays in the backup's voice, ElevenLabs is
    announced back once, after line 2, and is probed only once."""
    server, chain = eleven
    server.drop_on = "Absolutely"  # line 1 fails at once: the backup says all of it
    server.slow = {"Performer One": 0.4}  # the probe (line 1's last sentence) is answered late
    voices, voice, backup, events = chain()
    await speak(voices)
    probe = voices._status[0].recovering_stream_task

    async def line_2():
        assert probe is not None and not probe.done()  # line 2 starts while the probe is in flight
        async for word in words(LINE):
            yield word
        await asyncio.wait_for(asyncio.shield(probe), 3)  # ElevenLabs answers it mid-line...
        async for word in words(THIRD):  # ...before SECOND and THIRD are sent to a voice
            yield word

    await speak(voices, line_2())
    assert backup.said == [FIRST, SECOND, FIRST, SECOND, THIRD]  # line 2 in one voice
    await settle(voices)
    assert events == [("failed", "eleven_v4_turbo"), ("available", "eleven_v4_turbo")]  # announced once
    assert server.billed == [SECOND]  # one probe (before: a second one when line 2 ended)
    await speak(voices, "Thank you, thank you!")
    assert server.billed[-1] == "Thank you, thank you!"  # back on ElevenLabs from the next line


@pytest.mark.asyncio
@pytest.mark.parametrize("refuse_handshake", [False, True])
async def test_a_rejected_key_stops_reconnecting_and_skips_elevenlabs(eleven, refuse_handshake):
    server, chain = eleven
    server.key_ok, server.refuse_handshake = False, refuse_handshake
    voices, voice, backup, events = chain()
    voices.prewarm()
    await asyncio.sleep(1.5)
    # before: the warm socket reopened every ~1.4 s (a hot loop if the close came at once)
    assert server.connects == 1
    assert voice.out_for_show == "ElevenLabs rejected the key (ELEVEN_API_KEY)"
    assert events == [("out", voice.out_for_show)]
    await speak(voices, "Thank you, thank you!")
    assert backup.said == ["Thank you, thank you!"] and server.connects == 1  # straight to the backup


@pytest.mark.asyncio
async def test_a_healthy_warm_socket_is_still_renewed_at_once(eleven, monkeypatch):
    server, chain = eleven
    monkeypatch.setattr(el_tts, "_DIALOGUE_IDLE_RETIRE", 0.3)  # the plugin retires an idle socket (15 s)
    monkeypatch.setattr(pipeline, "PREWARM_HEALTHY_S", 0.2)
    voices, voice, backup, events = chain()
    voices.prewarm()
    await asyncio.sleep(1.6)
    assert server.connects >= 4 and server.account_checks == 0 and not voice.out_for_show


@pytest.mark.asyncio
async def test_a_warm_socket_that_keeps_dying_early_is_reopened_after_growing_pauses(eleven, monkeypatch):
    """The key is fine, but every socket closes at once and the account can't be read (HTTP 503):
    reopen after 1 s, 2 s, 4 s... up to a minute (here 0.1 s doubling up to 0.4 s), not at once."""
    server, chain = eleven
    server.close_at_once, server.account_status = True, 503
    monkeypatch.setattr(pipeline, "PREWARM_FIRST_DELAY_S", 0.1)
    monkeypatch.setattr(pipeline, "PREWARM_MAX_DELAY_S", 0.4)
    voices, voice, backup, events = chain()
    voices.prewarm()
    for _ in range(200):
        if len(server.connect_times) >= 5:
            break
        await asyncio.sleep(0.02)
    gaps = [b - a for a, b in zip(server.connect_times, server.connect_times[1:])]
    assert len(gaps) >= 4, gaps
    assert gaps[0] >= 0.1 and gaps[1] >= 0.2 and gaps[2] >= 0.4 and gaps[3] >= 0.4, gaps
    assert gaps[3] < 0.7, gaps  # capped at PREWARM_MAX_DELAY_S (uncapped: 0.8)
    assert server.account_checks >= 4 and not voice.out_for_show and events == []


@pytest.mark.asyncio
async def test_closing_the_voices_stops_the_warm_socket(eleven):
    server, chain = eleven
    voices, voice, backup, events = chain()
    voices.prewarm()
    await asyncio.sleep(0.2)
    assert server.open_sockets == 1
    await TtsBundle(tts=voices, primary="elevenlabs", elevenlabs_tts=voice).aclose()  # a session restart
    await asyncio.sleep(0.6)
    assert server.open_sockets == 0 and server.connects == 1 and voice._prewarm_task is None


@pytest.mark.asyncio
async def test_each_sentence_is_its_own_request_made_while_the_line_is_still_being_written():
    requests: list[tuple[str, int]] = []
    words = LINE.split(" ")
    written = 0

    async def voice(text):
        requests.append(("".join([t async for t in text]), written))
        yield rtc.AudioFrame(b"\x00\x00" * 240, SR, 1, 240)

    async def llm():
        nonlocal written
        for word in words:
            written += 1
            yield word + " "
            await asyncio.sleep(0.005)

    frames = [f async for f in speak_by_sentence(llm(), voice)]
    assert [sentence for sentence, _ in requests] == [FIRST, SECOND] and len(frames) == 2
    assert requests[0][1] < len(words)  # the opener went out before the rest was written


def test_probe_text_is_a_few_whole_words():
    assert pipeline._probe_text(["Thank ", "you!"]) == "Thank you!"
    long_say = "Thank you to our sponsors for making tonight possible. " * 19
    assert pipeline._probe_text([long_say]) == "Thank you to our sponsors for making"
    assert pipeline._probe_text(["x" * 100]) == "x" * pipeline.PROBE_MAX_CHARS
    assert pipeline._probe_text([]) == ""


@pytest.mark.asyncio
async def test_after_a_healthy_socket_the_pauses_start_short_again(eleven, monkeypatch):
    """Sockets that die early make the pauses grow (0.1, 0.2, 0.4 s here). A socket that then stays
    up (the plugin retires it when idle) resets them: the next early death waits 0.1 s again."""
    server, chain = eleven
    server.close_at_once, server.account_status = True, 503
    server.keep_open = {5}
    monkeypatch.setattr(el_tts, "_DIALOGUE_IDLE_RETIRE", 0.3)
    monkeypatch.setattr(pipeline, "PREWARM_HEALTHY_S", 0.2)
    monkeypatch.setattr(pipeline, "PREWARM_FIRST_DELAY_S", 0.1)
    monkeypatch.setattr(pipeline, "PREWARM_MAX_DELAY_S", 0.4)
    voices, voice, backup, events = chain()
    voices.prewarm()
    for _ in range(300):
        if len(server.connect_times) >= 7:
            break
        await asyncio.sleep(0.02)
    t = server.connect_times
    assert len(t) >= 7, t
    assert t[3] - t[2] >= 0.4  # grown to the cap before the healthy socket
    assert t[5] - t[4] >= 0.25  # the fifth stayed up until it was retired (~0.3 s; measured from the server side)
    assert t[6] - t[5] < 0.3, t  # then reset: 0.1 s (without the reset: 0.4 s)


@pytest.mark.asyncio
async def test_one_account_check_per_voice_at_a_time(eleven):
    server, chain = eleven
    server.account_delay = 0.5
    voices, voice, backup, events = chain()
    for _ in range(2):  # ElevenLabs reported down twice while its first check is still out
        voices.emit("tts_availability_changed", AvailabilityChangedEvent(tts=voice, available=False))
        await asyncio.sleep(0.05)
    await settle(voices)
    assert server.account_checks == 1


@pytest.mark.asyncio
async def test_no_comeback_is_announced_while_the_voices_close(eleven, monkeypatch):
    """A session restart closes the voices. A probe that succeeds while aclose() waits for
    ElevenLabs' account check used to be announced: 'working again' from voices being thrown away."""
    server, chain = eleven
    voices, voice, backup, events = chain()

    async def check_ended_by_the_close():
        try:
            await asyncio.sleep(30)
        finally:  # the probe succeeds at this very moment (LiveKit's _recover_tts_task)
            voices._status[0].available = True
            voices.emit("tts_availability_changed", AvailabilityChangedEvent(tts=voice, available=True))
        return ""

    monkeypatch.setattr(voice, "check_account", check_ended_by_the_close)
    voices._status[0].available = False
    voices.emit("tts_availability_changed", AvailabilityChangedEvent(tts=voice, available=False))
    await asyncio.sleep(0.05)
    assert 0 in voices._checks
    await TtsBundle(tts=voices, primary="elevenlabs", elevenlabs_tts=voice).aclose()
    await asyncio.sleep(0.05)
    assert events == [("failed", "eleven_v4_turbo")]
    assert voices._status[0].available is False


@pytest.mark.asyncio
async def test_a_probe_that_succeeds_as_livekit_closes_the_voices_is_not_announced(eleven):
    server, chain = eleven
    voices, voice, backup, events = chain()

    async def probe_answered_as_the_voices_close():
        try:
            await asyncio.sleep(30)
        finally:  # LiveKit's aclose() cancels the probe; it succeeded at that very moment
            voices._status[0].available = True
            voices.emit("tts_availability_changed", AvailabilityChangedEvent(tts=voice, available=True))

    voices._status[0].available = False
    voices._status[0].recovering_stream_task = asyncio.ensure_future(probe_answered_as_the_voices_close())
    await asyncio.sleep(0.01)
    await TtsBundle(tts=voices, primary="elevenlabs", elevenlabs_tts=voice).aclose()
    assert events == [] and voices._status[0].available is False


@pytest.mark.asyncio
async def test_a_voice_held_back_when_the_voices_close_stays_out(eleven):
    server, chain = eleven
    voices, voice, backup, events = chain()
    voices._status[0].available = False
    with voices.line():  # a line is being spoken...
        voices._status[0].available = True  # ...when ElevenLabs' probe succeeds: held until the line ends
        voices.emit("tts_availability_changed", AvailabilityChangedEvent(tts=voice, available=True))
        assert voices._held == {0} and voices._status[0].available is False
        await TtsBundle(tts=voices, primary="elevenlabs", elevenlabs_tts=voice).aclose()  # a session restart
        assert not voices._held  # a closed chain holds nothing back
    assert events == [] and voices._status[0].available is False  # and the line's end brings nothing back


@pytest.mark.asyncio
async def test_a_line_that_ends_while_the_voices_close_starts_no_probe(eleven, monkeypatch):
    """voice-e checker: a line that ends while aclose() waits for ElevenLabs' account check runs
    its deferred recovery probe. A closing chain must not start it (_wants_probe honours
    _closing): without that check a probe task of a voice being thrown away is started (and
    then cancelled by LiveKit's own aclose())."""
    server, chain = eleven
    server.drop_on = "Absolutely"  # ElevenLabs fails on the first sentence: the backup says the line
    voices, voice, backup, events = chain()
    gate = asyncio.Event()
    speaking: list[asyncio.Future] = []

    async def line():
        async for word in words(LINE):
            yield word
        await gate.wait()  # the line is still being written when the voices close

    async def check_ended_by_the_close():
        try:
            await asyncio.sleep(30)
        finally:  # the line ends while aclose() waits for this check
            gate.set()
            await asyncio.wait_for(asyncio.shield(speaking[0]), 3)
        return ""

    monkeypatch.setattr(voice, "check_account", check_ended_by_the_close)
    speaking.append(asyncio.ensure_future(speak(voices, line())))
    for _ in range(150):
        if backup.said and 0 in voices._deferred_probes:
            break
        await asyncio.sleep(0.02)
    assert backup.said == [FIRST] and 0 in voices._deferred_probes and 0 in voices._checks
    await TtsBundle(tts=voices, primary="elevenlabs", elevenlabs_tts=voice).aclose()
    assert speaking[0].done() and backup.said == [FIRST, SECOND]
    assert voices._status[0].recovering_stream_task is None  # no probe started by the closing chain
    await asyncio.sleep(0.2)
    assert server.texts() == [FIRST]  # ElevenLabs was sent nothing after its failure
