"""One command for show day: runs the Emcee agent worker + the stage server, and keeps them up.

    python3 run_show.py --fresh --open   # start of the show: forget rehearsal state, open the console
    python3 run_show.py                  # (re)start mid-show: Emcee remembers the show so far
    python3 run_show.py --dev            # agent in dev mode (verbose logs)
    python3 run_show.py --lan            # stage display reachable from other machines (needs EMCEE_ACCESS_KEY)

* It runs with the project's .venv Python however it was started (`python`, `python3`, a stale
  activation), and stops with the install command if Emcee's packages are missing.
* If either process exits unexpectedly it is restarted (with back-off that resets after a
  healthy run); the two are supervised independently. One that exits within seconds of starting,
  three times before it ever ran, is not restarted again: everything stops and says why.
* On macOS the laptop is kept awake (caffeinate) for as long as this runs.
* Ctrl+C, closing the terminal window, or SIGTERM stops everything gracefully: Emcee saves its
  memory and leaves the room.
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
import importlib.util
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
HEALTHY_RUN_S = 300  # a child that ran this long gets its back-off reset
STOP_GRACE_S = 25
# A child that exits this soon after starting, QUICK_EXITS_TO_GIVE_UP times before it ever ran
# longer, has a setup problem (a missing package, a bad setting, a busy port): restarting it
# forever only hides that. One that ran properly at least once is always restarted.
QUICK_EXIT_S = 20
QUICK_EXITS_TO_GIVE_UP = 3
# What the agent worker and the stage server import (pip name -> module): requirements.txt.
PACKAGES = {"python-dotenv": "dotenv", "PyYAML": "yaml", "livekit-agents": "livekit.agents",
            "livekit-api": "livekit.api", "aiohttp": "aiohttp", "livekit-plugins-openai": "livekit.plugins.openai",
            "livekit-plugins-silero": "livekit.plugins.silero", "livekit-plugins-elevenlabs": "livekit.plugins.elevenlabs",
            "livekit-plugins-noise-cancellation": "livekit.plugins.noise_cancellation"}
# (--clear: also repairs a .venv whose Python link points at a removed Python)
INSTALL = ("python3.12 -m venv --clear .venv && .venv/bin/python -m pip install -r requirements.txt "
           "-c constraints.txt")


def missing_packages() -> list[str]:
    missing = []
    for name, module in PACKAGES.items():
        try:
            found = importlib.util.find_spec(module) is not None
        except ModuleNotFoundError:  # its parent package is missing too
            found = False
        if not found:
            missing.append(name)
    return missing


def restart_delay(restarts: int) -> float:
    return min(30, 2 ** min(restarts, 5))


def say(message: str) -> None:
    """Print, but never let a closed terminal (EIO after a hangup) break the supervisor."""
    try:
        print(message, flush=True)
    except OSError:
        pass


def show_env() -> dict[str, str]:
    """Settings as the children will see them: process env > .env.local > .env."""
    from dotenv import dotenv_values

    merged: dict[str, str] = {}
    for path in (ROOT / ".env", ROOT / ".env.local"):
        merged.update({k: v for k, v in dotenv_values(path).items() if v is not None})
    merged.update(os.environ)
    return merged


class Supervised:
    def __init__(self, name: str, cmd: list[str], color: str) -> None:
        self.name, self.cmd, self.color = name, cmd, color
        self.proc: subprocess.Popen[str] | None = None
        self.started_at = 0.0
        self.restarts = 0
        self.restart_at: float | None = None
        self.stopping = False
        self.quick_exits = 0
        self.ran_once = False  # it stayed up QUICK_EXIT_S at least once
        self.gave_up = False

    def start(self) -> None:
        self.restart_at = None
        self.started_at = time.monotonic()
        self.proc = subprocess.Popen(
            self.cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            start_new_session=True,  # terminal signals reach only the supervisor, which stops us cleanly
        )
        threading.Thread(target=self._pipe, args=(self.proc,), daemon=True).start()

    def _pipe(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout
        for line in proc.stdout:  # keep draining even if the terminal is gone, or the child blocks
            try:
                sys.stdout.write(f"{self.color}[{self.name}]\033[0m {line}")
                sys.stdout.flush()
            except OSError:
                pass

    def tick(self) -> None:
        """Called every second: notice an exit, schedule and perform restarts without blocking."""
        if self.stopping or self.gave_up or self.proc is None:
            return
        if self.restart_at is not None:
            if time.monotonic() >= self.restart_at:
                self.start()
            return
        if self.proc.poll() is None:
            return
        ran = time.monotonic() - self.started_at
        if ran > HEALTHY_RUN_S:
            self.restarts = 0
        if ran >= QUICK_EXIT_S:
            self.ran_once = True
        elif not self.ran_once:
            self.quick_exits += 1
            if self.quick_exits >= QUICK_EXITS_TO_GIVE_UP:
                self.gave_up = True
                say(f"\033[31m[supervisor] {self.name} exited {self.quick_exits} times within {QUICK_EXIT_S} s of "
                    f"starting (last exit code {self.proc.returncode}) and is not restarted again: its own "
                    "lines above say why.\033[0m")
                return
        self.restarts += 1
        delay = restart_delay(self.restarts)
        say(f"\033[31m[supervisor] {self.name} exited with {self.proc.returncode}; restarting in {delay}s "
            f"(restart #{self.restarts})\033[0m")
        self.restart_at = time.monotonic() + delay

    def signal_stop(self) -> None:
        self.stopping = True
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass

    def wait_stopped(self, deadline: float) -> None:
        if not self.proc:
            return
        try:
            self.proc.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            say(f"[supervisor] {self.name} did not stop in time; killing it")
            self.proc.kill()


def archive_state(state_dir: Path) -> None:
    """--fresh: put the previous show's / rehearsal's memory aside (kept as state-<time>.json)."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for state in state_dir.glob("*/state.json"):
        dest = state.with_name(f"state-{stamp}.json")
        os.replace(state, dest)
        say(f"[supervisor] archived {state} -> {dest.name}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dev", action="store_true", help="run the agent in dev mode")
    p.add_argument("--lan", action="store_true", help="serve the stage display to the venue LAN (needs EMCEE_ACCESS_KEY)")
    p.add_argument("--open", action="store_true", help="open the operator console in the browser")
    p.add_argument("--fresh", action="store_true", help="start a new show: archive remembered state from rehearsals")
    args = p.parse_args()

    missing = missing_packages()
    if missing:
        sys.exit(f"✗ Emcee's Python packages are missing ({', '.join(missing)}). Set them up once, then run this "
                 f"again:  cd {shlex.quote(str(ROOT))} && {INSTALL}")
    if not (ROOT / ".env.local").exists() and not (ROOT / ".env").exists():
        sys.exit("No .env.local found next to run_show.py — copy .env.example and fill in your keys.")
    env = show_env()
    port = env.get("EMCEE_STAGE_PORT", "8080").strip() or "8080"
    state_dir = Path(env.get("EMCEE_STATE_DIR", "").strip() or ROOT / "logs")
    if not state_dir.is_absolute():
        state_dir = ROOT / state_dir
    if args.fresh:
        archive_state(state_dir)
        # The memory also lives in the LiveKit room (a console left open keeps the room, and the
        # rehearsal's memory, alive). Tell the agent to ignore anything saved before now; crash
        # restarts below inherit the same cutoff, so mid-show memory is still restored.
        os.environ["EMCEE_FRESH_SINCE"] = f"{time.time():.3f}"

    agent_cmd = [PY, "agent.py", "dev"] if args.dev else [PY, "agent.py", "start"]
    stage_cmd = [PY, "stage_server.py", "--port", port, *(["--lan"] if args.lan else [])]
    procs = [Supervised("agent", agent_cmd, "\033[35m"), Supervised("stage", stage_cmd, "\033[36m")]

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT):
        signal.signal(sig, lambda *_: stop.set())

    caffeinate = None
    gave_up = False
    try:
        for proc in procs:
            proc.start()
        if sys.platform == "darwin" and shutil.which("caffeinate"):
            caffeinate = subprocess.Popen(["caffeinate", "-dis", "-w", str(os.getpid())])
            say("[supervisor] keeping this Mac awake while the show runs (caffeinate)")
        if args.open:
            threading.Timer(2.5, lambda: webbrowser.open(f"http://localhost:{port}/console")).start()
        while not stop.is_set():
            for proc in procs:
                proc.tick()
            if any(proc.gave_up for proc in procs):
                gave_up = True
                break
            stop.wait(1)
    finally:
        # (only on a normal stop: after a give-up the agent may never have joined a room)
        agent_up = procs[0].proc is not None and procs[0].proc.poll() is None and not gave_up
        for proc in procs:  # signal first: the terminal may already be gone
            proc.signal_stop()
        say("\n[supervisor] stopping…" + (" (Emcee saves its memory and leaves the room)" if agent_up else ""))
        deadline = time.monotonic() + STOP_GRACE_S
        for proc in procs:
            proc.wait_stopped(deadline)
        if caffeinate:
            caffeinate.terminate()
    if gave_up:
        sys.exit(1)


if __name__ == "__main__":
    main()
