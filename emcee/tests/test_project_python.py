"""The project-Python guard that opens every entry script, and run_show.py's start-up safeguards.

A Terminal whose `(.venv)` was activated before the project moved, or `python` aliased to a
Homebrew python3, used to run run_show.py without LiveKit: both children failed on import and
were restarted forever. Now each script re-runs itself with emcee/.venv/bin/python when it
exists (nothing changes where it doesn't, e.g. the LiveKit Cloud image)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ENTRY_SCRIPTS = ["run_show.py", "agent.py", "stage_server.py", "scripts/simulate_host.py", "scripts/check_setup.py",
                 "scripts/deploy_cloud.py"]
START, END = "# --- project Python", "# --- end project Python ---\n"


def guard(script: str) -> str:
    text = (ROOT / script).read_text(encoding="utf-8")
    return text[text.index(START): text.index(END) + len(END)]


def test_every_entry_script_opens_with_the_same_guard():
    assert len({guard(s) for s in ENTRY_SCRIPTS}) == 1
    for script in ENTRY_SCRIPTS:
        text = (ROOT / script).read_text(encoding="utf-8")
        before = text[: text.index(START)]
        # only the docstring and `from __future__ import annotations` come first: no other import
        assert not re.search(r"^(import |from (?!__future__))", before, re.M), script


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """A project folder with a bare .venv (no packages), made from the Python behind this one."""
    root = tmp_path_factory.mktemp("project")
    (root / "cohost").mkdir()
    base = getattr(sys, "_base_executable", sys.executable)
    subprocess.run([base, "-m", "venv", "--without-pip", str(root / ".venv")], check=True, timeout=120)
    return root


def tool(folder: Path) -> Path:
    """A script made of the guard alone, which then prints the Python it ended up in."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "tool.py"
    path.write_text("from __future__ import annotations\n\n" + guard("run_show.py") + "\nimport sys\nprint(sys.prefix)\n",
                    encoding="utf-8")
    return path


def prefix_after(python: str | Path, script: Path, **env: str) -> Path:
    clean = {k: v for k, v in os.environ.items() if k not in ("EMCEE_REEXEC", "VIRTUAL_ENV")}
    out = subprocess.run([str(python), str(script)], capture_output=True, text=True, timeout=60,
                         env={**clean, "VIRTUAL_ENV": "/gone/.venv", **env}, cwd=script.parent)
    assert out.returncode == 0, out.stderr
    return Path(out.stdout.strip()).resolve()


def test_another_python_switches_to_the_projects_venv(project):
    venv = (project / ".venv").resolve()
    assert Path(sys.prefix).resolve() != venv  # the test runs in a different Python
    assert prefix_after(sys.executable, tool(project)) == venv  # run_show.py, agent.py, stage_server.py
    assert prefix_after(sys.executable, tool(project / "scripts")) == venv  # scripts/*.py
    assert prefix_after(project / ".venv" / "bin" / "python", tool(project)) == venv  # already there: stays


def test_nothing_happens_without_a_venv_or_a_second_time(tmp_path, project):
    (tmp_path / "cohost").mkdir()  # like the LiveKit Cloud image: the code, no .venv
    assert prefix_after(sys.executable, tool(tmp_path)) == Path(sys.prefix).resolve()
    # never twice (a broken .venv must not loop)
    assert prefix_after(sys.executable, tool(project), EMCEE_REEXEC="1") == Path(sys.prefix).resolve()


def test_run_show_stops_with_the_install_command_when_packages_are_missing(project):
    shutil.copy2(ROOT / "run_show.py", project / "run_show.py")
    started = time.monotonic()
    out = subprocess.run([sys.executable, str(project / "run_show.py"), "--fresh"], capture_output=True, text=True,
                         timeout=60, env={k: v for k, v in os.environ.items() if k != "EMCEE_REEXEC"})
    assert out.returncode == 1 and time.monotonic() - started < 30  # no restart loop
    lines = out.stderr.strip().splitlines()
    assert len(lines) == 1 and "packages are missing (python-dotenv, livekit-agents, livekit-api, aiohttp)" in lines[0]
    assert ".venv/bin/python -m pip install -r requirements.txt" in lines[0]


def test_a_process_that_keeps_exiting_at_start_is_not_restarted_forever(monkeypatch):
    import run_show

    monkeypatch.setattr(run_show, "restart_delay", lambda restarts: 0)
    child = run_show.Supervised("agent", [sys.executable, "-c", "raise SystemExit(3)"], "")
    child.start()
    deadline = time.monotonic() + 20
    while not child.gave_up and time.monotonic() < deadline:
        child.tick()
        time.sleep(0.05)
    assert child.gave_up and child.quick_exits == run_show.QUICK_EXITS_TO_GIVE_UP
    assert child.restarts == run_show.QUICK_EXITS_TO_GIVE_UP - 1


def test_a_process_that_ran_properly_is_always_restarted(monkeypatch):
    import run_show

    monkeypatch.setattr(run_show, "restart_delay", lambda restarts: 0)
    child = run_show.Supervised("agent", [sys.executable, "-c", "raise SystemExit(3)"], "")
    child.ran_once = True  # it stayed up for a while earlier in the show
    child.start()
    deadline = time.monotonic() + 5
    while child.restarts < 4 and time.monotonic() < deadline:
        child.tick()
        time.sleep(0.05)
    assert child.restarts >= 4 and not child.gave_up
    child.signal_stop()
