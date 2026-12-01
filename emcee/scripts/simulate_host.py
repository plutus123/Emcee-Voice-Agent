"""End-to-end rehearsal without a human: a synthetic host talks to Emcee through LiveKit.

It joins a room as the mic bridge, "speaks" scripted host lines (OpenAI TTS audio published as a
microphone track), and checks after each line whether Emcee replied or correctly stayed quiet.

    # terminal 1
    python3 agent.py dev
    # terminal 2
    python3 scripts/simulate_host.py                 # default scenario, fresh test room
    python3 scripts/simulate_host.py --bleed 0.35    # also feed Emcee's own voice back into the "mic"

--bleed mixes Emcee's audio back into the published mic at the given gain with ~120 ms delay, like a
PA speaker bleeding into the stage mic; Emcee must neither reply to itself nor cut itself off.
Exit code is non-zero if any expectation fails.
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

import argparse
import asyncio
import json
import secrets
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from livekit import api, rtc

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env.local")
load_dotenv(ROOT / ".env")

from cohost.config import Settings  # noqa: E402

SR = 24000
FRAME = SR // 100  # 10 ms
CACHE = ROOT / "logs" / "sim_audio"


@dataclass
class Step:
    say: str | list[str | float] | None = None  # host line; a list mixes phrases and pauses (seconds)
    expect_reply: bool | None = None  # None = don't check
    rpc: dict | None = None  # operator command instead of speech
    expect_words: list[str] = field(default_factory=list)  # any of these should appear in the reply
    pause_after: float = 1.0
    note: str = ""


SCENARIO: list[Step] = [
    Step(say="Good evening everyone, and welcome to Shine-on! What a crowd we have tonight.", expect_reply=False,
         note="host talks to audience -> Emcee stays quiet"),
    Step(say="I'm your MC tonight, and we have a fantastic lineup for you.", expect_reply=False,
         note="host calls themself the MC -> ambiguous, classifier says no -> quiet"),
    Step(say="Our first act tonight is a dance crew called the Starlight Movers. Give it up for them!",
         expect_reply=False, note="still not addressed"),
    Step(say="Wow. That performance was phenomenal, don't you think, Emcee?", expect_reply=True,
         note="named -> Emcee agrees"),
    Step(say="What was your favourite part?", expect_reply=True, pause_after=0.3,
         note="un-named follow-up right after Emcee spoke -> classifier says yes"),
    Step(say="Alright everyone, let's keep the energy going. Please welcome our next performer to the stage.",
         expect_reply=False, note="host moves on to the audience -> quiet"),
    Step(say=["Emcee,", 0.9, "remind everyone who opened the show tonight?"], expect_reply=True,
         expect_words=["starlight"], note="name, pause, question -> one answer to the full question (+ memory)"),
    Step(say=["Emcee,", 0.15, "you there?"], expect_reply=True,
         note="name + tiny pause + short question -> one answer, turn processing keeps working"),
    Step(say="What a night, Emcee!", expect_reply=True,
         note="named line that reuses Emcee's words -> not mistaken for echo"),
    Step(rpc={"action": "set_mode", "mode": "manual"}, note="operator: manual mode"),
    Step(say="Emcee, can you say hi to the people at the back?", expect_reply=False,
         note="manual mode -> quiet even when named"),
    Step(rpc={"action": "respond_now"}, expect_reply=True, note="operator presses Respond now"),
    Step(rpc={"action": "set_mode", "mode": "addressed"}, note="operator: back to addressed"),
    Step(rpc={"action": "say", "text": "Thank you all for being such an amazing audience!", "verbatim": True},
         expect_reply=True, expect_words=["amazing audience"], note="operator: say exactly"),
]


def tts_pcm(text: str, voice: str) -> np.ndarray:
    """24 kHz mono int16 PCM for a host line (cached on disk)."""
    import hashlib

    from openai import OpenAI

    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (hashlib.sha1(f"{voice}:{text}".encode()).hexdigest()[:16] + ".pcm")
    if not path.exists():
        with OpenAI().audio.speech.with_streaming_response.create(
            model="gpt-4o-mini-tts", voice=voice, input=text, response_format="pcm",
            instructions="An excited live-event host speaking into a stage microphone.",
        ) as resp:
            resp.stream_to_file(path)
    return np.frombuffer(path.read_bytes(), dtype=np.int16)


class Sim:
    def __init__(self, args: argparse.Namespace, settings: Settings) -> None:
        self.args = args
        self.settings = settings
        self.room = rtc.Room()
        self.source = rtc.AudioSource(SR, 1, queue_size_ms=100)  # small queue: honest latency numbers
        self.host_q: deque[np.ndarray] = deque()
        self.bleed_buf: deque[np.ndarray] = deque()
        self.agent_identity: str | None = None
        self.agent_segments: dict[str, str] = {}
        self.agent_text_events: list[tuple[float, str]] = []
        self.agent_audio_active_at: float = 0.0
        self.agent_audio_frames = 0
        self.decisions: list[dict] = []
        self.host_done_at = 0.0

    # -- connection -----------------------------------------------------------------------
    async def connect(self) -> None:
        tok = (
            api.AccessToken()
            .with_identity(self.settings.mic_identity)
            .with_name("Simulated host")
            .with_attributes({"emcee.role": "console"})
            .with_grants(api.VideoGrants(room_join=True, room=self.args.room, can_publish=True,
                                         can_subscribe=True, can_publish_data=True))
            .with_room_config(api.RoomConfiguration(agents=[api.RoomAgentDispatch(agent_name=self.settings.agent_name)],
                                                    departure_timeout=180, empty_timeout=900))
            .to_jwt()
        )

        @self.room.on("participant_connected")
        def _on_join(p: rtc.RemoteParticipant) -> None:
            if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
                self.agent_identity = p.identity

        @self.room.on("track_subscribed")
        def _on_track(track: rtc.Track, pub: rtc.RemoteTrackPublication, p: rtc.RemoteParticipant) -> None:
            if track.kind == rtc.TrackKind.KIND_AUDIO and p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
                asyncio.create_task(self._consume_agent_audio(track))

        def _on_transcription(reader: rtc.TextStreamReader, identity: str) -> None:
            asyncio.create_task(self._read_transcription(reader, identity))

        self.room.register_text_stream_handler("lk.transcription", _on_transcription)

        def _on_emcee_event(reader: rtc.TextStreamReader, identity: str) -> None:
            async def read() -> None:
                try:
                    self.decisions.append(json.loads(await reader.read_all()))
                except Exception:  # noqa: BLE001
                    pass
            asyncio.create_task(read())

        self.room.register_text_stream_handler("emcee.events", _on_emcee_event)

        await self.room.connect(self.settings_url, tok)
        track = rtc.LocalAudioTrack.create_audio_track("mic", self.source)
        await self.room.local_participant.publish_track(
            track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
        )
        for p in self.room.remote_participants.values():
            if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
                self.agent_identity = p.identity

    @property
    def settings_url(self) -> str:
        import os

        return os.environ["LIVEKIT_URL"]

    async def _consume_agent_audio(self, track: rtc.Track) -> None:
        delay_frames = 12  # ~120 ms PA + room delay
        pending: deque[np.ndarray] = deque()
        async for ev in rtc.AudioStream(track, sample_rate=SR, num_channels=1):
            data = np.frombuffer(ev.frame.data, dtype=np.int16)
            if np.abs(data).max(initial=0) > 300:
                self.agent_audio_active_at = time.monotonic()
                self.agent_audio_frames += 1
            if self.args.bleed > 0:
                pending.append(data.copy())
                while len(pending) > delay_frames:
                    self.bleed_buf.append(pending.popleft())

    async def _read_transcription(self, reader: rtc.TextStreamReader, identity: str) -> None:
        attrs = reader.info.attributes or {}
        seg = attrs.get("lk.segment_id", reader.info.stream_id)
        is_agent = identity == self.agent_identity or identity.startswith("agent")
        async for chunk in reader:
            if is_agent:
                self.agent_segments[seg] = self.agent_segments.get(seg, "") + chunk
                self.agent_text_events.append((time.monotonic(), chunk))

    # -- audio pump: host speech + optional bleed, real time ------------------------------
    async def pump(self) -> None:
        silence = np.zeros(FRAME, dtype=np.int16)
        host: np.ndarray | None = None
        pos = 0
        next_t = time.monotonic()
        while True:
            if host is None and self.host_q:
                host, pos = self.host_q.popleft(), 0
            if host is not None:
                chunk = host[pos : pos + FRAME]
                pos += FRAME
                if len(chunk) < FRAME:
                    chunk = np.concatenate([chunk, silence[: FRAME - len(chunk)]])
                if pos >= len(host):
                    host = None
                    self.host_done_at = time.monotonic()
            else:
                chunk = silence
            out = chunk.astype(np.int32)
            if self.bleed_buf:
                b = self.bleed_buf.popleft()
                if len(b) == FRAME:
                    out = out + (b.astype(np.float32) * self.args.bleed).astype(np.int32)
            out = np.clip(out, -32768, 32767).astype(np.int16)
            frame = rtc.AudioFrame(out.tobytes(), SR, 1, FRAME)
            await self.source.capture_frame(frame)
            next_t += 0.01
            await asyncio.sleep(max(0.0, next_t - time.monotonic()))

    async def wait_quiet(self, quiet_s: float = 2.0, timeout: float = 25.0) -> None:
        """Don't talk over Emcee: wait until it has been silent for `quiet_s`."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and time.monotonic() - self.agent_audio_active_at < quiet_s:
            await asyncio.sleep(0.1)

    async def speak(self, line: str | list[str | float]) -> float:
        parts = [line] if isinstance(line, str) else line
        chunks = []
        for part in parts:
            if isinstance(part, (int, float)):
                chunks.append(np.zeros(int(SR * part), dtype=np.int16))
            else:
                chunks.append(tts_pcm(part, self.args.voice))
        pcm = np.concatenate(chunks)
        self.host_done_at = 0.0
        self.host_q.append(pcm)
        while self.host_done_at == 0.0:
            await asyncio.sleep(0.02)
        return self.host_done_at

    async def rpc(self, payload: dict) -> str:
        assert self.agent_identity, "agent not connected"
        return await self.room.local_participant.perform_rpc(
            destination_identity=self.agent_identity, method="emcee.command",
            payload=json.dumps(payload), response_timeout=10.0,
        )

    async def wait_for_reply(self, since: float, timeout: float) -> tuple[bool, float | None, str]:
        """Did Emcee start talking after `since`? Returns (replied, latency_s, text)."""
        deadline = since + timeout
        first_audio: float | None = None
        while time.monotonic() < deadline:
            if self.agent_audio_active_at > since and first_audio is None:
                first_audio = self.agent_audio_active_at
                deadline = max(deadline, time.monotonic() + 12)  # let it finish talking
            if first_audio and time.monotonic() - self.agent_audio_active_at > 1.5:
                break
            await asyncio.sleep(0.05)
        text = "".join(c for t, c in self.agent_text_events if t > since)
        return first_audio is not None, (first_audio - since) if first_audio else None, text.strip()


async def run(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    sim = Sim(args, settings)
    print(f"room: {args.room}")
    await sim.connect()
    pump = asyncio.create_task(sim.pump())
    t0 = time.monotonic()
    while not sim.agent_identity and time.monotonic() - t0 < 60:
        await asyncio.sleep(0.2)
    if not sim.agent_identity:
        print("Emcee never joined. Is `python3 agent.py dev` running?")
        return 2
    print(f"Emcee joined as {sim.agent_identity}; waiting for it to settle...")
    await asyncio.sleep(4)

    failures = 0
    for i, step in enumerate(SCENARIO, 1):
        await sim.wait_quiet()
        print(f"\n[{i}] {step.note}")
        if step.rpc:
            since = time.monotonic()
            res = await sim.rpc(step.rpc)
            print(f"    operator {step.rpc} -> {res}")
        else:
            shown = step.say if isinstance(step.say, str) else " … ".join(
                str(p) if isinstance(p, str) else f"[{p:.2f}s]" for p in step.say)
            print(f"    HOST: {shown}")
            since = await sim.speak(step.say)
        if step.expect_reply is None:
            await asyncio.sleep(step.pause_after)
            continue
        timeout = 9.0 if step.expect_reply else 7.0
        replied, latency, text = await sim.wait_for_reply(since, timeout)
        ok = replied == step.expect_reply
        if ok and replied and step.expect_words:
            ok = any(w.lower() in text.lower() for w in step.expect_words)
        lat = f"{latency:.2f}s" if latency is not None else "-"
        print(f"    EMCEE: {text or '(silent)'}")
        print(f"    {'PASS' if ok else 'FAIL'}  replied={replied} expected={step.expect_reply} latency={lat}")
        failures += 0 if ok else 1
        await asyncio.sleep(step.pause_after)

    print("\nagent decisions:")
    for d in sim.decisions:
        if d.get("type") == "host_line":
            print(f"   {d.get('verdict'):>8}  {d.get('reason')}  | {d.get('text')}")
        elif d.get("type") == "emcee_line" and d.get("timing"):
            t = {k: (f"{v:.2f}" if isinstance(v, (int, float)) else "-") for k, v in d["timing"].items()}
            print(f"   {'EMCEE':>8}  e2e {t['e2e_s']}s (stt {t['stt_s']} · turn {t['turn_s']}"
                  f" · llm {t['llm_ttft_s']} · tts {t['tts_ttfb_s']})  | {d.get('text', '')[:60]}")
    print(f"\n{len(SCENARIO)} steps, {failures} failure(s)")
    pump.cancel()
    await sim.room.disconnect()
    if not args.keep_room:
        lk = api.LiveKitAPI()
        try:
            await lk.room.delete_room(api.DeleteRoomRequest(room=args.room))
        finally:
            await lk.aclose()
    return 1 if failures else 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--room", default=f"emcee-sim-{secrets.token_hex(3)}")
    p.add_argument("--voice", default="onyx", help="OpenAI voice for the synthetic host")
    p.add_argument("--bleed", type=float, default=0.0, help="gain of Emcee's voice fed back into the mic (0-1)")
    p.add_argument("--keep-room", action="store_true")
    sys.exit(asyncio.run(run(p.parse_args())))


if __name__ == "__main__":
    main()
