"""Emcee — the AI co-host for Shine-on (LiveKit Agents 1.9 · OpenAI gpt-4o-mini).

On show day use `python3 run_show.py` (runs this worker + the stage server, restarts on crash).
Run the worker on its own with one of these (rehearsal with verbose logs; production mode; an
emergency join of a room directly, without dispatch):

    python3 agent.py dev
    python3 agent.py start
    python3 agent.py connect --room shineon-stage

The worker registers as "emcee" (EMCEE_AGENT_NAME) and is dispatched into the room by the
console/stage tokens minted by stage_server.py. In LiveKit Cloud the same code runs from the
Dockerfile as "emcee-cloud" (tokens from the Vercel app, see api/). All co-host logic is in cohost/.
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

import logging
import math
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env.local")
load_dotenv(ROOT / ".env")
# LiveKit Cloud image only: the EMCEE_* tuning from .env.local, baked in by
# scripts/deploy_cloud.py (no secrets). Real environment variables still win.
load_dotenv(ROOT / "cloud-settings.env")
sys.path.insert(0, str(ROOT))

from livekit.agents import AgentServer, JobContext, JobProcess, JobRequest, cli  # noqa: E402

from cohost.config import Settings, load_event  # noqa: E402
from cohost.emcee import EmceeShow  # noqa: E402
from cohost.pipeline import load_vad  # noqa: E402

logger = logging.getLogger("emcee")
settings = Settings.from_env()

# One show per machine: never refuse a job because the machine looks busy, keep one process warm.
# Drain: 5 s on the laptop (Ctrl+C saves Emcee's memory and leaves, in about 10 s all told); the cloud image sets
# EMCEE_DRAIN_TIMEOUT=3600 so a redeploy lets a running show finish.
server = AgentServer(num_idle_processes=1, load_threshold=math.inf, drain_timeout=settings.drain_timeout_s)


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = load_vad(settings)


server.setup_fnc = prewarm


async def on_request(req: JobRequest) -> None:
    # Join already marked as an Emcee (the attribute the stage display also shows), so another
    # Emcee in the room (the laptop's "emcee" vs LiveKit Cloud's "emcee-cloud") sees it at once.
    try:
        name = load_event(settings.event_file).cohost_name
    except Exception:  # noqa: BLE001 - a broken event.yaml must not stop Emcee from joining
        name = "Emcee"
    await req.accept(attributes={"emcee.cohost": name})


@server.rtc_session(agent_name=settings.agent_name, on_request=on_request)
async def entrypoint(ctx: JobContext) -> None:
    vad = ctx.proc.userdata.get("vad") or load_vad(settings)
    await EmceeShow(ctx, settings, vad).start()


if __name__ == "__main__":
    cli.run_app(server)
