"""README's Quick start is pasted into Terminal as is: on stock macOS zsh (interactivecomments off)
an inline "# ..." becomes arguments of the command, and pasting it again on a laptop that is
already set up must never overwrite .env.local (the live keys)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def quickstart() -> list[str]:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    block = re.search(r"^## Quick start\n+```bash\n(.*?)^```", text, re.S | re.M)
    assert block, "Quick start block not found"
    return block.group(1).splitlines()


def test_no_inline_comments():
    assert [line for line in quickstart() if "#" in line] == []


@pytest.mark.parametrize("shell", ["bash", "zsh"])
@pytest.mark.parametrize("existing", [True, False], ids=["configured", "fresh"])
def test_env_local_is_never_overwritten(tmp_path, shell, existing):
    if not shutil.which(shell):
        pytest.skip(f"{shell} not installed")
    proj = tmp_path / "emcee"
    proj.mkdir()
    shutil.copy(ROOT / ".env.example", proj / ".env.example")
    if existing:
        (proj / ".env.local").write_text("SENTINEL=keep-me\n")
    stubs = tmp_path / "bin"  # every program the block runs, harmless
    stubs.mkdir()
    for name in ("python3.12", "python3", "pip", "npm"):
        (stubs / name).write_text("#!/bin/sh\nexit 0\n")
        (stubs / name).chmod(0o755)
    lines = quickstart()
    assert lines[0].startswith("cd ")  # dropped: the replay must never cd into a real checkout
    subprocess.run([shell, "-c", "\n".join(lines[1:])], cwd=proj, timeout=30,
                   env={"PATH": f"{stubs}:/usr/bin:/bin", "HOME": str(tmp_path)})
    want = "SENTINEL=keep-me\n" if existing else (ROOT / ".env.example").read_text()
    assert (proj / ".env.local").read_text() == want
