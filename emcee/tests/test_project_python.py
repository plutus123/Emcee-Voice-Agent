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
    # (no PYTHONPATH: with the venv's packages on it, as in the foreign-Python replay, nothing is missing)
    out = subprocess.run([sys.executable, str(project / "run_show.py"), "--fresh"], capture_output=True, text=True,
                         timeout=60, env={k: v for k, v in os.environ.items() if k not in ("EMCEE_REEXEC", "PYTHONPATH")})
    assert out.returncode == 1 and time.monotonic() - started < 30  # no restart loop
    lines = out.stderr.strip().splitlines()
    assert len(lines) == 1 and "packages are missing (python-dotenv, PyYAML, livekit-agents, livekit-api, aiohttp, " \
        "livekit-plugins-openai, livekit-plugins-silero, livekit-plugins-elevenlabs, " \
        "livekit-plugins-noise-cancellation)" in lines[0]
    # --clear: the same command also repairs a .venv whose Python link points at a removed Python
    assert "-m venv --clear .venv && .venv/bin/python -m pip install -r requirements.txt -c constraints.txt" in lines[0]


def test_every_package_in_requirements_is_checked():
    import run_show

    wanted = {re.split(r"[\[=<>~ ]", line.strip(), maxsplit=1)[0].lower()
              for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
              if line.strip() and not line.lstrip().startswith("#")}
    checked = {name.lower() for name in run_show.PACKAGES}
    assert wanted <= checked
    assert {"livekit-plugins-openai", "livekit-plugins-silero"} <= checked  # from livekit-agents[openai,silero]


def no_cloud_tools(tmp_path: Path) -> dict[str, str]:
    """An environment whose PATH has only fake lk and vercel (they record any call): nothing an
    import test does can reach LiveKit Cloud or Vercel."""
    fake = tmp_path / "fake-bin"
    fake.mkdir(exist_ok=True)
    for name in ("lk", "vercel"):
        (fake / name).write_text(f'#!/bin/sh\necho "{name} $*" >> "{tmp_path}/cloud-calls.log"\nexit 1\n')
        (fake / name).chmod(0o755)
    clean = {k: v for k, v in os.environ.items() if k not in ("EMCEE_REEXEC", "VIRTUAL_ENV", "PATH")}
    return {**clean, "PATH": f"{fake}:/usr/bin:/bin"}


@pytest.mark.parametrize("folder", ["", "scripts"])
@pytest.mark.parametrize("how", ["importlib", "runpy"])
def test_importing_an_entry_script_never_switches_python(project, tmp_path, folder, how):
    """Tests, a REPL or `python3 -c "import run_show"` import entry scripts. Switching then replaced
    the importer with the script, run with the importer's arguments: a bare `pytest` from another
    Python (`uvx pytest`) ran deploy_cloud.py with no flags, which deployed everything."""
    script = tool(project / folder)
    load = {"importlib": "import importlib.util as u; s = u.spec_from_file_location('tool', sys.argv[1]); "
                         "s.loader.exec_module(u.module_from_spec(s))",
            "runpy": "import runpy; runpy.run_path(sys.argv[1])"}[how]
    out = subprocess.run([sys.executable, "-c", f"import sys; {load}; print('import returned')", str(script)],
                         capture_output=True, text=True, timeout=60, env=no_cloud_tools(tmp_path), cwd=project)
    assert out.returncode == 0, out.stderr
    assert Path(out.stdout.splitlines()[0]).resolve() == Path(sys.prefix).resolve()  # still the caller's Python
    assert out.stdout.splitlines()[-1] == "import returned"
    assert not (tmp_path / "cloud-calls.log").exists()


def test_importing_deploy_cloud_from_another_python_deploys_nothing(project, tmp_path):
    shutil.copytree(ROOT / "scripts", project / "scripts", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    code = ("import importlib.util as u; s = u.spec_from_file_location('deploy_cloud', 'scripts/deploy_cloud.py'); "
            "m = u.module_from_spec(s); s.loader.exec_module(m); print('imported', m.CLOUD_AGENT_NAME)")
    # the importer finds the packages this test run has (also when pytest runs on another Python)
    env = {**no_cloud_tools(tmp_path), "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=env, cwd=project)
    assert out.returncode == 0 and out.stdout.strip() == "imported emcee-cloud", out.stdout + out.stderr
    assert not (tmp_path / "cloud-calls.log").exists()


def test_running_as_a_script_still_switches_with_its_arguments(project, tmp_path):
    script = project / "args.py"
    script.write_text("from __future__ import annotations\n\n" + guard("run_show.py")
                      + "\nimport sys\nprint(sys.prefix, *sys.argv[1:])\n", encoding="utf-8")
    out = subprocess.run([sys.executable, str(script), "--fresh", "--open"], capture_output=True, text=True,
                         timeout=60, env=no_cloud_tools(tmp_path), cwd=project)
    prefix, *args = out.stdout.split()
    assert Path(prefix).resolve() == (project / ".venv").resolve() and args == ["--fresh", "--open"]


def test_a_pythonhome_for_another_python_is_not_passed_on(project, tmp_path):
    """-E: this Python starts despite PYTHONHOME (as one whose own home it is would); the .venv's
    Python, started by the guard, must too."""
    out = subprocess.run([sys.executable, "-E", str(tool(project))], capture_output=True, text=True, timeout=60,
                         env={**no_cloud_tools(tmp_path), "PYTHONHOME": str(tmp_path)}, cwd=project)
    assert out.returncode == 0, out.stderr
    assert Path(out.stdout.strip()).resolve() == (project / ".venv").resolve()


def test_a_venv_python_that_cannot_start_gives_the_set_up_command(tmp_path):
    broken = tmp_path / "broken"
    (broken / "cohost").mkdir(parents=True)
    (broken / ".venv" / "bin").mkdir(parents=True)
    (broken / ".venv" / "bin" / "python").write_text("not a program\n")  # exists, but can't be executed
    out = subprocess.run([sys.executable, str(tool(broken))], capture_output=True, text=True, timeout=60,
                         env=no_cloud_tools(tmp_path), cwd=broken)
    lines = out.stderr.strip().splitlines()
    assert out.returncode == 1 and len(lines) == 1, out.stderr
    assert "The project's Python can't start" in lines[0] and "-m venv --clear .venv" in lines[0]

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
