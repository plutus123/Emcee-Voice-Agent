"""Deploy Emcee to the cloud: the voice agent to LiveKit Cloud, the web app to Vercel.

Run from the emcee folder (~/Desktop/Voice_Agent/emcee):

    python3 scripts/deploy_cloud.py --all         # both (the first run creates everything)
    python3 scripts/deploy_cloud.py --agent       # agent only: after editing cohost/, event.yaml (persona,
                                                  # voice, facts), EMCEE_* tuning or ELEVEN_API_KEY in .env.local
    python3 scripts/deploy_cloud.py --web         # web app only: after editing web/, api/ or the lineup
    python3 scripts/deploy_cloud.py --links       # print the console + stage links (with their keys, unless
                                                  # the pages are open: EMCEE_OPEN_ACCESS=1)
    python3 scripts/deploy_cloud.py --rotate-keys # new access keys, then redeploys the web app

With no flag it only prints this help: deploying always takes an explicit --all, --agent or --web.

Needs emcee/.env.local (LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET / OPENAI_API_KEY, and
ELEVEN_API_KEY for the ElevenLabs voice), the LiveKit CLI `lk` (brew install livekit-cli; it uses
those keys, no login) and the Vercel CLI (npm i -g vercel, then `vercel login`).

The first run adds two access keys to .env.local: EMCEE_OPERATOR_KEY (operator console) and
EMCEE_ACCESS_KEY (stage displays: watch-only). EMCEE_OPEN_ACCESS=1 in .env.local opens the pages
to anyone with the address instead; the keys stay, so removing that line and running --web locks
them again (README → "Who can open Emcee"). The first run also creates the LiveKit Cloud agent
(writes livekit.toml) and the Vercel project (default name "shineon-emcee"; later runs use the
project linked in .vercel/). Both files are git-ignored, so deploying from another checkout needs
them copied along with .env.local: without them this script stops rather than create a second
agent or site beside the live ones (it says how to link the existing ones; --new-agent and
--project <name> override). The agent gets the agent-tuning EMCEE_* values from .env.local
(listed when deploying); laptop-only ones (paths, ports, names, keys) never leave this machine.
Where things run and why: README → "Cloud deployment".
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
import contextlib
import os
import re
import secrets
import select
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import quote

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env.local"
CLOUD_AGENT_NAME = "emcee-cloud"  # must match EMCEE_AGENT_NAME in the Dockerfile
DEFAULT_PROJECT = "shineon-emcee"  # a new Vercel project only; .vercel/ links an existing one
DEFAULT_REGION = "us-east"  # next to OpenAI (LLM + TTS) and Deepgram: fewer slow round trips per reply
ACCESS_KEYS = {"EMCEE_OPERATOR_KEY": "operator console", "EMCEE_ACCESS_KEY": "stage displays"}
KEY_RE = re.compile(r"[\x21-\x7e]{20,}")  # what the Vercel API accepts (api/_lib.js)
REQUIRED = ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "OPENAI_API_KEY")
# The agent's secrets (LiveKit Cloud injects its own credentials). ELEVEN_API_KEY is optional:
# with it the agent speaks with ElevenLabs, without it with Cartesia.
AGENT_SECRETS = ("OPENAI_API_KEY", "ELEVEN_API_KEY")
# The voice the agent speaks with when no ElevenLabs key is sent (cohost.config.CARTESIA_MODEL).
CARTESIA_MODEL = "cartesia/sonic-3"
# What LiveKit Cloud builds the agent from (an allowlist: no keys, no web app, no logs). Kept
# apart from package.json, which would make `lk` take this folder for a Node.js agent.
AGENT_FILES = ("agent.py", "cohost", "event.yaml", "requirements.txt", "constraints.txt",
               "Dockerfile", ".dockerignore", "livekit.toml")
# .env.local tuning the hosted agent should share with the laptop. Never forwarded: the agent's
# name, drain, state dir and event file (the image's own), ports, rooms, keys, run_show.py's cutoff.
AGENT_KNOBS = (
    "EMCEE_MODE", "EMCEE_LLM_MODEL", "EMCEE_LLM_TEMPERATURE", "EMCEE_MAX_REPLY_TOKENS",
    "EMCEE_STT_MODEL", "EMCEE_STT_LANGUAGE", "EMCEE_STT_REALTIME", "EMCEE_FALLBACKS",
    "EMCEE_TURN_UNLIKELY_THRESHOLD", "EMCEE_TURN_DETECTOR", "EMCEE_TTS_MODEL", "EMCEE_TTS_VOICE",
    "EMCEE_TTS_SPEED", "EMCEE_VAD_THRESHOLD", "EMCEE_MIN_ENDPOINTING", "EMCEE_MAX_ENDPOINTING",
    "EMCEE_FOLLOWUP_WINDOW", "EMCEE_FOLLOWUP_CLASSIFIER", "EMCEE_CLASSIFIER_TIMEOUT",
    "EMCEE_ALLOW_INTERRUPTIONS", "EMCEE_NOISE_CANCELLATION", "EMCEE_MAX_HISTORY",
    "EMCEE_RESTORE_WINDOW_MIN", "EMCEE_GREET_ON_START", "EMCEE_ROOM_MEMORY", "EMCEE_IDLE_EXIT_MIN",
    "EMCEE_MIC_IDENTITY",  # also sent to Vercel: the console and the agent must agree on it
)
CLOUD_SETTINGS_FILE = "cloud-settings.env"  # read by agent.py in the image (not a .env.* name)


def die(message: str) -> None:
    sys.exit(f"\n✗ {message}")


def step(message: str) -> None:
    print(f"\n▶ {message}", flush=True)


def tool(name: str, install: str) -> str:
    path = shutil.which(name)
    if not path:
        die(f"`{name}` not found. Install it with: {install}")
    return path  # type: ignore[return-value]


def run(cmd: list[str], *, env: dict[str, str] | None = None, capture: bool = False) -> str:
    """Run in emcee/ with no terminal input (so no CLI can stop to ask, or decide to pull
    files because it sees a terminal); stream or capture the output; stop on failure."""
    res = subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=capture, stdin=subprocess.DEVNULL)
    if res.returncode != 0:
        if capture:
            sys.stderr.write((res.stdout or "") + (res.stderr or ""))
        die(f"{Path(cmd[0]).name} {' '.join(cmd[1:3])} failed (exit {res.returncode})")
    return (res.stdout or "") + (res.stderr or "") if capture else ""


# --------------------------------------------------------------------------------------------
# .env.local
# --------------------------------------------------------------------------------------------
def load_env() -> dict[str, str]:
    if not ENV_FILE.exists():
        die("emcee/.env.local not found: copy .env.example to .env.local and fill in your keys")
    env = {k: v.strip() for k, v in dotenv_values(ENV_FILE).items() if v and v.strip()}
    missing = [k for k in REQUIRED if not env.get(k)]
    if missing:
        die(f"missing in .env.local: {', '.join(missing)}")
    example = ROOT / ".env.example"
    examples = {k: (v or "").strip() for k, v in dotenv_values(example).items()} if example.exists() else {}
    placeholders = [k for k in REQUIRED if examples.get(k) and env[k] == examples[k]]
    if placeholders:  # never send .env.example's sample values to Vercel or LiveKit Cloud
        die(f"still the sample value from .env.example in .env.local: {', '.join(placeholders)} "
            "(put your own keys there first)")
    return env


def write_private(path: Path, data: bytes) -> None:
    """Atomically replace ``path`` with ``data``, readable by this user only (0600)."""
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    with contextlib.suppress(FileNotFoundError):
        tmp.unlink()  # a leftover (or a planted symlink) is removed, never written through
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


_ASSIGNMENT = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")


def set_env_values(updates: dict[str, str], comment: str) -> None:
    """Set KEY=value lines in .env.local: the first existing line of a key is replaced (also an
    `export KEY=` one), later duplicates are dropped (dotenv would read the last), new keys are
    appended under ``comment``."""
    out: list[str] = []
    done: set[str] = set()
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        m = None if line.lstrip().startswith("#") else _ASSIGNMENT.match(line)
        name = m.group(1) if m else None
        if name in updates:
            if name not in done:
                out.append(f"{name}={updates[name]}")
                done.add(name)
            continue
        out.append(line)
    todo = {k: v for k, v in updates.items() if k not in done}
    if todo:
        out += ["", f"# {comment}", *(f"{k}={v}" for k, v in todo.items())]
    write_private(ENV_FILE, ("\n".join(out) + "\n").encode("utf-8"))


@contextlib.contextmanager
def env_file_guard() -> Iterator[None]:
    """Some Vercel CLI versions pull the project's environment into .env.local while linking
    (wiping every key in it). Whatever a Vercel command does to that file is undone."""
    before = ENV_FILE.read_bytes()
    try:
        yield
    finally:
        try:
            after = ENV_FILE.read_bytes()
        except OSError:
            after = None
        if after != before:
            write_private(ENV_FILE, before)
            print("  (the Vercel CLI changed .env.local; it has been put back as it was)")


def ensure_access_keys(env: dict[str, str], *, rotate: bool, live_keys: bool = False) -> bool:
    """Make sure both access keys exist (new ones on --rotate-keys). True if any changed.
    They take effect with the web deploy that follows. ``live_keys``: the Vercel project already
    has access keys (a deploy from a fresh checkout must not silently replace them)."""
    deployed = live_keys or bool(env.get("EMCEE_WEB_URL"))
    missing = [v for v in ACCESS_KEYS if not env.get(v)]
    if missing and deployed and not rotate:
        die(f"{', '.join(missing)} missing from .env.local, but the site is already deployed with keys.\n"
            "  Copy them back from the .env.local you deployed with, or make new ones with --rotate-keys\n"
            "  (then every console and stage display needs the new links).")
    fresh: dict[str, str] = {}
    for var in ACCESS_KEYS:
        value = env.get(var, "")
        if value and not rotate:
            if not KEY_RE.fullmatch(value):
                die(f"{var} in .env.local must be at least 20 printable ASCII characters, no spaces")
            continue
        fresh[var] = secrets.token_urlsafe(24)
    if fresh:
        set_env_values(fresh, "Access keys for the hosted pages (scripts/deploy_cloud.py; --rotate-keys makes new ones)")
        env.update(fresh)
        step(("New" if rotate else "Created") + " access keys in .env.local: " + ", ".join(fresh))
    return bool(fresh)


def dotenv_quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


# --------------------------------------------------------------------------------------------
# LiveKit Cloud (the agent)
# --------------------------------------------------------------------------------------------
_ANSI = re.compile(rb"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_PROMPT_HELP = re.compile(rb"enter (submit|next|select|confirm)|\xe2\x86\x91/\xe2\x86\x93|tab next")


def run_lk(cmd: list[str], env: dict[str, str], cwd: Path) -> None:
    """`lk agent create|deploy` asks to confirm the LiveKit project even with --silent, and
    needs a terminal for that. In a terminal you answer it yourself. Without one (an editor,
    CI) it runs under a pseudo-terminal and only that project prompt ("y Yes · n Select
    another") is answered; any other question stops the deploy instead of guessing."""
    if sys.stdin.isatty() and sys.stdout.isatty():
        if subprocess.run(cmd, cwd=cwd, env=env).returncode != 0:
            die(f"lk {' '.join(cmd[1:3])} failed")
        return
    wrapped = (["script", "-q", "/dev/null", *cmd] if sys.platform == "darwin"
               else ["script", "-q", "-e", "-c", shlex.join(cmd), "/dev/null"])
    p = subprocess.Popen(wrapped, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, start_new_session=True)
    assert p.stdin and p.stdout
    seen, answered, aborted = b"", 0, ""
    last_output = time.monotonic()
    deadline = time.monotonic() + 20 * 60
    try:
        while p.poll() is None:
            if time.monotonic() > deadline:
                aborted = "lk took longer than 20 minutes"
                break
            ready, _, _ = select.select([p.stdout], [], [], 0.5)
            if ready:
                chunk = os.read(p.stdout.fileno(), 65536)
                if not chunk:
                    break
                text = _ANSI.sub(b"", chunk)
                sys.stdout.write(text.decode("utf-8", "replace"))
                sys.stdout.flush()
                seen = (seen + text)[-4000:]
                last_output = time.monotonic()
            if b"Select another" in seen and b"y Yes" in seen:
                if answered >= 3:
                    aborted = "lk keeps asking to confirm the project; run it in a terminal"
                    break
                p.stdin.write(b"y")
                p.stdin.flush()
                answered, seen = answered + 1, b""
            elif _PROMPT_HELP.search(seen) and time.monotonic() - last_output > 2.0:
                # a question that is not the project confirmation, and lk is waiting on it
                aborted = "lk asked a question this script does not answer; run the deploy in a terminal"
                break
    finally:  # also when this script is stopped (Ctrl+C, SIGTERM): lk must not run on unattended
        if p.poll() is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):  # already gone
                os.killpg(p.pid, signal.SIGTERM)
    code = p.wait()
    if aborted or code != 0:
        die(aborted or f"lk {' '.join(cmd[1:3])} failed (exit {code})")


def cloud_settings(env: dict[str, str]) -> dict[str, str]:
    return {k: env[k] for k in AGENT_KNOBS if env.get(k)}


def agent_secrets(env: dict[str, str]) -> dict[str, str]:
    return {k: env[k] for k in AGENT_SECRETS if env.get(k)}


def replace_secrets_command(names: list[str]) -> str:
    """A command for Terminal (zsh or bash, from the emcee folder) that replaces all of the agent's
    secrets on LiveKit Cloud with just these, read from .env.local. The values go through a pipe,
    never a command line. (A bare `lk agent update-secrets --overwrite` offers to upload all of
    .env.local instead: access keys and laptop tuning included.)"""
    fmt = "".join(f"{name}=%s\\n" for name in names)
    values = " ".join(f'"${name}"' for name in names)
    return (f"cd {shlex.quote(str(ROOT))} && (set -a; . ./.env.local; set +a; "
            f'lk agent update-secrets --overwrite --secrets-file <(printf "{fmt}" {values}))')


def refuse_second_agent(lk: str, env: dict[str, str]) -> None:
    """livekit.toml is git-ignored, so another checkout has none. Stop before anything changes
    instead of creating a second agent beside the one this LiveKit project already runs (both
    would answer the "emcee-cloud" dispatches)."""
    if (ROOT / "livekit.toml").exists():
        return
    lk_env = {**os.environ, **{k: env[k] for k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")}}
    ids = sorted(set(re.findall(r"\bCA_[A-Za-z0-9]+", run([lk, "agent", "list"], env=lk_env, capture=True))))
    if not ids:
        return
    here = f"cd {shlex.quote(str(ROOT))} && (set -a; . ./.env.local; set +a; lk agent "
    if len(ids) == 1:
        how = (f"  Or, if {ids[0]} is Emcee's agent, link this folder to it:\n"
               f"    {here}config --id {ids[0]})\n")
    else:
        # another app's agent may share the project: never hand out a command for a guessed one
        how = ("  Or link this folder to Emcee's agent, the one whose log says agent_name \"emcee-cloud\".\n"
               "  To read an agent's log (Ctrl+C to stop):\n"
               f"    {here}logs --id <ID>)\n"
               "  Then run the line for Emcee's agent:\n"
               + "".join(f"    {here}config --id {i})\n" for i in ids))
    agents = f"agent {ids[0]}" if len(ids) == 1 else f"{len(ids)} agents: {', '.join(ids)}"
    die(f"there is no livekit.toml here, but this LiveKit project already runs {agents}.\n"
        "  Copy livekit.toml from the folder you deployed Emcee from.\n" + how +
        "  Then run this again. To create another agent anyway, add --new-agent.")


def deploy_agent(env: dict[str, str], region: str) -> None:
    lk = tool("lk", "brew install livekit-cli")
    lk_env = {**os.environ, **{k: env[k] for k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")}}
    first = not (ROOT / "livekit.toml").exists()
    step(("Creating" if first else "Deploying a new version of") + " the Emcee agent on LiveKit Cloud "
         f"({'region ' + region + ', ' if first else ''}build takes a few minutes)…")
    knobs = cloud_settings(env)
    keys = agent_secrets(env)
    chosen = knobs.get("EMCEE_TTS_MODEL", "")
    if "ELEVEN_API_KEY" not in keys and (not chosen or chosen.startswith("eleven_")):
        # A deploy only adds or updates the agent's secrets on LiveKit Cloud: an ELEVEN_API_KEY sent
        # by an earlier deploy stays there, and the agent would keep speaking with ElevenLabs. So
        # name the voice the laptop uses without the key: Cartesia, also when .env.local names an
        # ElevenLabs model (the laptop then uses event.yaml's Cartesia voice, not EMCEE_TTS_VOICE).
        if chosen:
            knobs.pop("EMCEE_TTS_VOICE", None)
        knobs["EMCEE_TTS_MODEL"] = CARTESIA_MODEL
        print(f"  no ELEVEN_API_KEY: the agent speaks with Cartesia (EMCEE_TTS_MODEL={CARTESIA_MODEL}"
              + (f" instead of {chosen}" if chosen else "") + ")."
              + ("" if first else " An ElevenLabs key sent by an earlier deploy stays in the agent's secrets on "
                 "LiveKit Cloud, unused. To delete it, run this in Terminal (it restarts the agent, so not "
                 "during the show; lk asks you to confirm):\n"
                 f"    {replace_secrets_command(list(keys))}"))
    print("  tuning sent to the agent: " + (", ".join(f"{k}={v}" for k, v in knobs.items()) or "none (defaults)"))
    print("  agent secrets: " + ", ".join(keys) + " (values not shown)")
    with tempfile.TemporaryDirectory(prefix="emcee-agent-") as tmp:
        build = Path(tmp) / "agent"  # the build context: only AGENT_FILES (+ the tuning)
        build.mkdir()
        for name in AGENT_FILES:
            src = ROOT / name
            if src.is_dir():
                shutil.copytree(src, build / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            elif src.exists():
                shutil.copy2(src, build / name)
        (build / CLOUD_SETTINGS_FILE).write_text(
            "# EMCEE_* tuning from .env.local (scripts/deploy_cloud.py). Not secrets.\n"
            + "".join(f"{k}={dotenv_quote(v)}\n" for k, v in knobs.items()),
            encoding="utf-8",
        )
        # The agent's own keys (AGENT_SECRETS); LiveKit Cloud injects its own credentials.
        secrets_file = Path(tmp) / "agent-secrets.env"
        fd = os.open(secrets_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("".join(f"{k}={v}\n" for k, v in keys.items()))
        if first:
            cmd = [lk, "agent", "create", "--region", region, "--secrets-file", str(secrets_file), "--silent", "."]
        else:
            cmd = [lk, "agent", "deploy", "--secrets-file", str(secrets_file), "--silent", "."]
        try:
            run_lk(cmd, lk_env, cwd=build)
        finally:
            # keep the new agent's ID even if the build failed, so the next run deploys to it
            # instead of creating a second agent
            if first and (build / "livekit.toml").exists():
                shutil.copy2(build / "livekit.toml", ROOT / "livekit.toml")
    step("Agent status")
    subprocess.run([lk, "agent", "status"], cwd=ROOT, env=lk_env, stdin=subprocess.DEVNULL)


# --------------------------------------------------------------------------------------------
# Vercel (the web app: console, stage display, token API)
# --------------------------------------------------------------------------------------------
def vercel_ready() -> str:
    vercel = tool("vercel", "npm i -g vercel  (then: vercel login)")
    with env_file_guard():
        ok = subprocess.run([vercel, "whoami"], cwd=ROOT, capture_output=True, text=True,
                            stdin=subprocess.DEVNULL).returncode == 0
    if not ok:
        die("not signed in to Vercel: run `vercel login` first")
    return vercel


def site_address(output: str) -> str | None:
    """The production address Vercel printed: its "Aliased:" line, else the shortest
    *.vercel.app URL (the others are per-deployment addresses behind Vercel's login)."""
    aliased = re.findall(r"Aliased:\s*(https://[^\s\]\[]+)", output)
    if aliased:
        return aliased[-1].rstrip("/")
    urls = sorted(set(re.findall(r"https://[a-z0-9.-]+\.vercel\.app", output)), key=len)
    return urls[0] if urls else None


def check_vercel_link(env: dict[str, str], project: str | None) -> None:
    """.vercel/ is git-ignored, so another checkout has none, and `vercel link --yes` creates any
    project it doesn't find: the default name would put the pages on a second site and leave the
    one at EMCEE_WEB_URL running as it is (open or locked). Stop before anything changes."""
    if (ROOT / ".vercel" / "project.json").exists() or project or not env.get("EMCEE_WEB_URL"):
        return
    die(f".vercel/ (this folder's link to its Vercel project) is missing, but .env.local says the pages "
        f"are live at {env['EMCEE_WEB_URL']}.\n"
        "  Copy .vercel/ from the folder you deployed from, or name that site's Vercel project (it must\n"
        "  exist already: the script stops on an unknown name, which Vercel would create as a new site):\n"
        "    python3 scripts/deploy_cloud.py --web --project <its name in the Vercel dashboard>\n"
        "  To start a new site instead, delete EMCEE_WEB_URL from .env.local.")


def check_named_project(vercel: str, env: dict[str, str], project: str | None) -> None:
    """--project with .vercel/ missing and a site already live: `vercel link --yes` would create a
    project it doesn't find, so a misspelt name would put the pages on a new site and leave the
    live one as it is. Look the name up first (read-only) and stop if there is no such project."""
    if (ROOT / ".vercel" / "project.json").exists() or not project or not env.get("EMCEE_WEB_URL"):
        return
    with env_file_guard():
        res = subprocess.run([vercel, "project", "inspect", project], cwd=ROOT, capture_output=True, text=True,
                             stdin=subprocess.DEVNULL)
    if res.returncode != 0:
        said = (res.stderr or res.stdout).strip().splitlines()
        die(f"Vercel has no project named '{project}'{' (' + said[-1][:200] + ')' if said else ''}.\n"
            f"  The pages are live at {env['EMCEE_WEB_URL']}: give that site's project name exactly as the\n"
            "  Vercel dashboard shows it. (Linking an unknown name would create a new project and a new site.)")


def link_project(vercel: str, project: str | None) -> None:
    if not (ROOT / ".vercel" / "project.json").exists():
        project = project or DEFAULT_PROJECT
        step(f"Linking this folder to the Vercel project '{project}' (created if new)…")
        with env_file_guard():
            run([vercel, "link", "--yes", "--project", project])


def live_access_keys(vercel: str) -> bool:
    """Does the linked Vercel project already have access keys? (names only; values stay secret)"""
    with env_file_guard():
        res = subprocess.run([vercel, "env", "ls", "production"], cwd=ROOT, capture_output=True, text=True,
                             stdin=subprocess.DEVNULL)
    return res.returncode == 0 and "EMCEE_OPERATOR_KEY" in (res.stdout + res.stderr)


def deploy_web(env: dict[str, str], vercel: str) -> None:
    step("Setting the web app's environment on Vercel (production)…")
    values = {
        "LIVEKIT_URL": env["LIVEKIT_URL"],
        "LIVEKIT_API_KEY": env["LIVEKIT_API_KEY"],
        "LIVEKIT_API_SECRET": env["LIVEKIT_API_SECRET"],
        "EMCEE_OPERATOR_KEY": env["EMCEE_OPERATOR_KEY"],
        "EMCEE_ACCESS_KEY": env["EMCEE_ACCESS_KEY"],
        "EMCEE_AGENT_NAME": CLOUD_AGENT_NAME,
        "EMCEE_ROOM": env.get("EMCEE_ROOM", "shineon-stage"),
        "EMCEE_MIC_IDENTITY": env.get("EMCEE_MIC_IDENTITY", "mic-bridge"),
        # always sent, so deleting the line from .env.local locks the pages again
        "EMCEE_OPEN_ACCESS": "1" if open_access(env) else "0",
    }
    sensitive = {"LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "EMCEE_OPERATOR_KEY", "EMCEE_ACCESS_KEY"}
    with env_file_guard():
        for name, value in values.items():
            cmd = [vercel, "env", "add", name, "production", "--force", "--yes"]
            if name in sensitive:
                cmd.append("--sensitive")
            res = subprocess.run(cmd, cwd=ROOT, input=value, text=True, capture_output=True)
            if res.returncode != 0:
                sys.stderr.write(res.stderr[-800:])
                die(f"could not set {name} on Vercel")
            print(f"  {name} = {'(set, hidden)' if name in sensitive else value}")  # nothing of a key

        step("Deploying the web app to Vercel (production)…")
        out = run([vercel, "deploy", "--prod", "--yes"], capture=True)
    site = site_address(out)
    if not site:
        print(out[-1500:])
        die("deployed, but could not find the site address in Vercel's output")
    before = (env.get("EMCEE_WEB_URL") or "").rstrip("/")
    set_env_values({"EMCEE_WEB_URL": site}, "Hosted web app (scripts/deploy_cloud.py)")
    env["EMCEE_WEB_URL"] = site
    print(f"  live at {site}")
    if before and before != site:
        print(f"\n⚠ The pages went to a different site than before. The old one, {before}, is still live as it\n"
              "  was: anyone with its address can still use it if its pages were open. If it should go, delete\n"
              "  that project in the Vercel dashboard (Settings, at the bottom). .env.local now has the new address.")


def open_access(env: dict[str, str]) -> bool:
    """EMCEE_OPEN_ACCESS=1 (only "1"): the hosted pages open without a key (api/_lib.js)."""
    return env.get("EMCEE_OPEN_ACCESS", "").strip() == "1"


def warn_odd_open_access(env: dict[str, str]) -> None:
    value = env.get("EMCEE_OPEN_ACCESS", "").strip()
    if value not in ("", "0", "1"):
        print(f"\n⚠ EMCEE_OPEN_ACCESS={value} in .env.local is neither 1 nor 0, so the pages stay locked "
              "(only 1 opens them).")


def print_links(env: dict[str, str], *, reveal: bool) -> None:
    site = env.get("EMCEE_WEB_URL")
    if not site:
        die("no EMCEE_WEB_URL in .env.local yet: deploy the web app first (--web)")
    if open_access(env):
        print(f"""
  Operator console (show laptop):           {site}/console
  Stage display (big screen; watch-only):   {site}/stage
  Stage display with host captions:         {site}/stage?host=1

  The pages are open (EMCEE_OPEN_ACCESS=1): anyone with these links can run the console, steer
  Emcee and spend the project's credit. To lock them again, delete that line from .env.local
  (or set it to 0) and run  python3 scripts/deploy_cloud.py --web""")
        return
    op, stage = env.get("EMCEE_OPERATOR_KEY", ""), env.get("EMCEE_ACCESS_KEY", "")
    if not op or not stage:
        # a link ending in "#key=" would make the browser forget the key it already has
        die("the access keys are missing from .env.local (copy them back, or use --rotate-keys)")
    show = (lambda k: quote(k, safe="")) if reveal else (lambda k: "(hidden)")
    if reveal:
        print("\n  Don't show this terminal on a projected or mirrored screen: the links below hold the keys.")
    print(f"""
  Operator console (show laptop; keep private):  {site}/console#key={show(op)}
  Stage display (big screen; watch-only):        {site}/stage#key={show(stage)}
  Stage display with host captions:              {site}/stage?host=1#key={show(stage)}

  Open each link once per browser: it remembers its key (and removes it from the address bar).""")
    if not reveal:
        print("  Keys are hidden here: run  python3 scripts/deploy_cloud.py --links  to print the full links.")


def main() -> None:
    # A stopped deploy (SIGTERM, SIGHUP) still runs its clean-up, as on Ctrl+C: the temporary
    # folder holding the agent's secrets file is removed, and .env.local is put back if needed.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    signal.signal(signal.SIGHUP, lambda *_: sys.exit(129))  # a closed Terminal window, or a hang-up through a pipe
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--all", action="store_true", help="deploy both: the agent to LiveKit Cloud and the web app to Vercel")
    p.add_argument("--agent", action="store_true", help="deploy the agent to LiveKit Cloud")
    p.add_argument("--web", action="store_true", help="deploy the web app to Vercel")
    p.add_argument("--links", action="store_true",
                   help="print the console and stage links (with their keys, unless EMCEE_OPEN_ACCESS=1)")
    p.add_argument("--rotate-keys", action="store_true", help="replace both access keys and redeploy the web app")
    p.add_argument("--region", default=DEFAULT_REGION, help="LiveKit Cloud region for a NEW agent: us-east | eu-central | ap-south")
    p.add_argument("--new-agent", action="store_true",
                   help="create an agent although there is no livekit.toml and the LiveKit project already has one")
    p.add_argument("--project", help="Vercel project to link when .vercel/ is missing (an existing one is linked, "
                   f"a new one created; the first deploy's default: {DEFAULT_PROJECT})")
    args = p.parse_args()
    if not (args.all or args.agent or args.web or args.links or args.rotate_keys):
        p.print_help(sys.stderr)
        die("nothing to do: choose --all (agent and web app), --agent, --web, --links or --rotate-keys")

    env = load_env()
    agent = args.agent or args.all
    web = args.web or args.rotate_keys or args.all
    if web or args.links:
        warn_odd_open_access(env)
    if args.links and not (agent or web):
        print_links(env, reveal=True)
        return
    if web:
        check_vercel_link(env, args.project)
    # check the tools first: nothing is changed or built if a deploy can't finish
    if agent:
        lk = tool("lk", "brew install livekit-cli")
        if not args.new_agent:
            refuse_second_agent(lk, env)
    vercel = vercel_ready() if web else ""
    if web:
        check_named_project(vercel, env, args.project)
        link_project(vercel, args.project)
        ensure_access_keys(env, rotate=args.rotate_keys, live_keys=live_access_keys(vercel))
    if agent:
        deploy_agent(env, args.region)
    if web:
        deploy_web(env, vercel)
    if env.get("EMCEE_WEB_URL"):
        print_links(env, reveal=args.links)


if __name__ == "__main__":
    main()
