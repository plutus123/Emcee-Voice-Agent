"""run_show.py's supervisor, without real children: what it says when it stops. "Emcee saves its
memory and leaves the room" only when the agent was really up: not after a give-up (a busy stage
port: the agent may never have joined), and not when the agent never started or already exited."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("run_show_under_test", ROOT / "run_show.py")
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)  # (as a module: the project-Python switch runs only for __main__)

SAVES = "Emcee saves its memory and leaves the room"


@pytest.fixture
def supervisor(tmp_path, monkeypatch):
    (tmp_path / ".env.local").write_text("EMCEE_STAGE_PORT=18080\n", encoding="utf-8")
    said: list[str] = []
    handlers: dict = {}
    monkeypatch.setattr(rs, "ROOT", tmp_path)
    monkeypatch.setattr(rs, "missing_packages", lambda: [])
    monkeypatch.setattr(rs, "show_env", lambda: {})
    monkeypatch.setattr(rs, "say", said.append)
    monkeypatch.setattr(rs.signal, "signal", lambda sig, fn: handlers.__setitem__(sig, fn))
    monkeypatch.setattr(rs.shutil, "which", lambda name: None)  # no caffeinate
    monkeypatch.setattr(rs.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["run_show.py"])
    return SimpleNamespace(said=said, handlers=handlers)


def fake_children(monkeypatch, supervisor, *, agent: str, stage_gives_up: bool) -> None:
    """agent: "up" (running), "exited", or "never" (no process); the stage gives up at once, or the
    operator stops the show (SIGTERM) on the first tick."""

    class Proc:
        def __init__(self, code):
            self.code = code

        def poll(self):
            return self.code

    class Child:
        def __init__(self, name, cmd, color):
            self.name, self.gave_up, self.proc = name, False, None

        def start(self):
            if self.name == "agent":
                self.proc = {"up": Proc(None), "exited": Proc(1), "never": None}[agent]
            else:
                self.proc = Proc(None)

        def tick(self):
            if self.name != "stage":
                return
            if stage_gives_up:
                self.gave_up = True  # e.g. its port is busy: three quick exits
            else:
                supervisor.handlers[rs.signal.SIGTERM](rs.signal.SIGTERM, None)

        def signal_stop(self):
            pass

        def wait_stopped(self, deadline):
            pass

    monkeypatch.setattr(rs, "Supervised", Child)


@pytest.mark.parametrize("agent", ["up", "exited", "never"])
def test_a_give_up_never_says_emcee_saves_its_memory(supervisor, monkeypatch, agent):
    fake_children(monkeypatch, supervisor, agent=agent, stage_gives_up=True)
    with pytest.raises(SystemExit) as e:
        rs.main()
    assert e.value.code == 1
    stopping = [m for m in supervisor.said if "stopping" in m]
    assert stopping and not any(SAVES in m for m in stopping), stopping


@pytest.mark.parametrize("agent, says", [("up", True), ("exited", False), ("never", False)])
def test_a_normal_stop_says_it_only_while_the_agent_runs(supervisor, monkeypatch, agent, says):
    fake_children(monkeypatch, supervisor, agent=agent, stage_gives_up=False)
    rs.main()
    stopping = [m for m in supervisor.said if "stopping" in m]
    assert stopping and any(SAVES in m for m in stopping) is says, stopping
