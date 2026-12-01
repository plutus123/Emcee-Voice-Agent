"""README's Quick start is pasted into Terminal as is: on stock macOS zsh (interactivecomments off)
an inline "# ..." becomes arguments of the command, every command in it must exist and run, and
pasting it again on a laptop that is already set up must never overwrite .env.local (the live keys).

The replay runs the block in a scratch folder with stub programs that log their arguments (no real
venv, pip or check), in an interactive zsh like Terminal's, and in bash."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def bash_blocks() -> list[list[str]]:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    return [b.splitlines() for b in re.findall(r"^ *```bash\n(.*?)^ *```", text, re.S | re.M)]


def quickstart() -> list[str]:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    block = re.search(r"^## Quick start\n+```bash\n(.*?)^```", text, re.S | re.M)
    assert block, "Quick start block not found"
    return block.group(1).splitlines()


def test_no_inline_comments_in_any_command_block():
    blocks = bash_blocks()
    assert len(blocks) >= 8 and quickstart() in blocks
    assert [line for block in blocks for line in block if "#" in line] == []


def _stubs(tmp_path: Path) -> tuple[Path, Path]:
    """Stub programs for everything the block runs; each logs its name and arguments. `python3.12
    -m venv .venv` makes a .venv/bin/python stub too, as the real one would."""
    calls = tmp_path / "calls.log"
    stubs = tmp_path / "bin"
    stubs.mkdir()
    log = f'echo "$(basename "$0") $*" >> "{calls}"\n'
    venv = (
        'if [ "$1 $2" = "-m venv" ]; then\n'
        '  for d; do :; done\n'  # the last argument: the venv folder
        '  mkdir -p "$d/bin"\n'
        f'  printf \'#!/bin/sh\\necho "python $*" >> "{calls}"\\n\' > "$d/bin/python"\n'
        '  chmod +x "$d/bin/python"\n'
        'fi\n'
    )
    for name, body in {"python3.12": log + venv, "python3": log, "pip": log, "npm": log}.items():
        (stubs / name).write_text("#!/bin/sh\n" + body)
        (stubs / name).chmod(0o755)
    return stubs, calls


def _replay(shell: str, tmp_path: Path, existing: bool) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    if not shutil.which(shell):
        pytest.skip(f"{shell} not installed")
    proj = tmp_path / "emcee"
    proj.mkdir()
    shutil.copy(ROOT / ".env.example", proj / ".env.example")
    if existing:
        (proj / ".env.local").write_text("SENTINEL=keep-me\n")
    stubs, calls = _stubs(tmp_path)
    lines = quickstart()
    assert lines[0].startswith("cd ")  # dropped: the replay must never cd into a real checkout
    script = "\n".join(lines[1:]) + "\n"
    # zsh as Terminal runs it: interactive, no rc files (so interactivecomments is off); -e: any
    # command that fails stops the replay (a paste would just go on, hiding it)
    cmd = ["zsh", "-f", "-i", "-e"] if shell == "zsh" else ["bash", "--norc", "--noprofile", "-e", "-s"]
    out = subprocess.run(cmd, input=script, cwd=proj, timeout=30, capture_output=True, text=True,
                         env={"PATH": f"{stubs}:/usr/bin:/bin", "HOME": str(tmp_path), "TERM": "dumb"})
    return out, proj, calls


@pytest.mark.parametrize("shell", ["bash", "zsh"])
@pytest.mark.parametrize("existing", [True, False], ids=["configured", "fresh"])
def test_every_command_runs_and_env_local_is_never_overwritten(tmp_path, shell, existing):
    out, proj, calls = _replay(shell, tmp_path, existing)
    assert out.returncode == 0, out.stderr
    for problem in ("not found", "No such file", "no such file", "command not found"):
        assert problem not in out.stderr, out.stderr
    ran = calls.read_text().splitlines()
    assert ran == [
        "python3.12 -m venv .venv",
        "python -m pip install -r requirements-dev.txt -c constraints.txt",
        "python3 scripts/check_setup.py",
    ]
    for wanted in ("requirements-dev.txt", "constraints.txt", "scripts/check_setup.py"):
        assert (ROOT / wanted).exists(), wanted  # what the block names is in the project
    want = "SENTINEL=keep-me\n" if existing else (ROOT / ".env.example").read_text()
    assert (proj / ".env.local").read_text() == want
