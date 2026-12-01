"""scripts/deploy_cloud.py: .env.local handling, Vercel output parsing, what reaches the agent."""

import importlib.util
import re
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("deploy_cloud", ROOT / "scripts" / "deploy_cloud.py")
dc = importlib.util.module_from_spec(_spec)
sys.modules["deploy_cloud"] = dc
_spec.loader.exec_module(dc)


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    path = tmp_path / ".env.local"
    monkeypatch.setattr(dc, "ENV_FILE", path)
    monkeypatch.setattr(dc, "ROOT", tmp_path)
    return path


def test_set_env_values_replaces_first_drops_duplicates_and_stays_private(env_file):
    env_file.write_text("# keys\nA=1\nexport B=2\nA=stale\nC=3\n", encoding="utf-8")
    env_file.chmod(0o644)
    dc.set_env_values({"A": "new", "B": "two", "D": "four"}, "added")
    assert env_file.read_text(encoding="utf-8") == "# keys\nA=new\nB=two\nC=3\n\n# added\nD=four\n"
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert not list(env_file.parent.glob(".env.local.tmp*"))


def test_env_file_guard_puts_the_file_back(env_file):
    env_file.write_text("LIVEKIT_API_SECRET=s\nEMCEE_OPERATOR_KEY=k\n", encoding="utf-8")
    with dc.env_file_guard():
        env_file.write_text("# Created by Vercel CLI\nVERCEL_OIDC_TOKEN=x\n", encoding="utf-8")
    assert env_file.read_text(encoding="utf-8") == "LIVEKIT_API_SECRET=s\nEMCEE_OPERATOR_KEY=k\n"


def test_missing_keys_on_a_deployed_site_are_not_silently_replaced(env_file):
    env_file.write_text("A=1\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        dc.ensure_access_keys({"EMCEE_WEB_URL": "https://x.vercel.app"}, rotate=False)
    with pytest.raises(SystemExit):  # a fresh checkout: nothing local, but Vercel has keys
        dc.ensure_access_keys({}, rotate=False, live_keys=True)
    env = {"EMCEE_WEB_URL": "https://x.vercel.app"}
    assert dc.ensure_access_keys(env, rotate=True)  # unless asked to
    assert dc.KEY_RE.fullmatch(env["EMCEE_OPERATOR_KEY"]) and env["EMCEE_OPERATOR_KEY"] != env["EMCEE_ACCESS_KEY"]


def test_first_deploy_creates_keys_and_rejects_bad_ones(env_file):
    env_file.write_text("A=1\n", encoding="utf-8")
    env: dict = {}
    assert dc.ensure_access_keys(env, rotate=False)
    assert "EMCEE_OPERATOR_KEY=" in env_file.read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        dc.ensure_access_keys({"EMCEE_OPERATOR_KEY": "has a space in it 123456", "EMCEE_ACCESS_KEY": "x" * 30}, rotate=False)


def test_site_address_prefers_the_alias():
    out = ("🔍 Inspect: https://vercel.com/team/p/abc\n"
           "✅ Production: https://p-abc123-team.vercel.app [3s]\n"
           "🔗 Aliased: https://shineon-emcee.vercel.app [3s]\n")
    assert dc.site_address(out) == "https://shineon-emcee.vercel.app"
    assert dc.site_address("https://p-abc-team.vercel.app https://p.vercel.app") == "https://p.vercel.app"
    assert dc.site_address("nothing") is None


def test_only_agent_tuning_reaches_the_cloud():
    env = {"EMCEE_MAX_ENDPOINTING": "0.8", "EMCEE_MODE": "always", "EMCEE_MIC_IDENTITY": "mixer",
           "EMCEE_AGENT_NAME": "emcee", "EMCEE_STATE_DIR": "/Users/me/logs", "EMCEE_EVENT_FILE": "/x.yaml",
           "EMCEE_OPERATOR_KEY": "k" * 30, "OPENAI_API_KEY": "sk", "EMCEE_DRAIN_TIMEOUT": "5",
           "EMCEE_FRESH_SINCE": "1", "EMCEE_ROOM": "r"}
    assert dc.cloud_settings(env) == {"EMCEE_MODE": "always", "EMCEE_MAX_ENDPOINTING": "0.8", "EMCEE_MIC_IDENTITY": "mixer"}
    assert dc.dotenv_quote('a "b" \\c') == '"a \\"b\\" \\\\c"'


def test_cloud_settings_file_is_read_by_the_agent_and_not_ignored_by_docker():
    agent_py = (ROOT / "agent.py").read_text(encoding="utf-8")
    assert f'load_dotenv(ROOT / "{dc.CLOUD_SETTINGS_FILE}")' in agent_py
    assert not dc.CLOUD_SETTINGS_FILE.startswith(".env")


def test_agent_secrets_file_carries_the_elevenlabs_key_when_set(tmp_path, monkeypatch):
    """What `lk agent deploy --secrets-file` gets: the OpenAI key, plus ELEVEN_API_KEY when set.
    Nothing else secret (LiveKit credentials, access keys) goes to the agent."""
    (tmp_path / "livekit.toml").write_text('[agent]\n  id = "CA_test"\n', encoding="utf-8")  # deploy, not create
    monkeypatch.setattr(dc, "ROOT", tmp_path)
    monkeypatch.setattr(dc, "tool", lambda name, install: name)
    monkeypatch.setattr(dc.subprocess, "run", lambda *a, **k: None)  # `lk agent status`
    seen: list[dict] = []

    def fake_run_lk(cmd, env, cwd):
        secrets = Path(cmd[cmd.index("--secrets-file") + 1])
        seen.append({"cmd": cmd[:3], "secrets": secrets.read_text(encoding="utf-8"),
                     "mode": stat.S_IMODE(secrets.stat().st_mode),
                     "settings": (Path(cwd) / dc.CLOUD_SETTINGS_FILE).read_text(encoding="utf-8")})

    monkeypatch.setattr(dc, "run_lk", fake_run_lk)
    env = {"LIVEKIT_URL": "wss://x.livekit.cloud", "LIVEKIT_API_KEY": "lk-key", "LIVEKIT_API_SECRET": "lk-secret",
           "OPENAI_API_KEY": "sk-test", "ELEVEN_API_KEY": "el-test", "EMCEE_OPERATOR_KEY": "o" * 30,
           "EMCEE_ACCESS_KEY": "a" * 30, "EMCEE_MAX_ENDPOINTING": "0.8"}
    dc.deploy_agent(env, "us-east")
    assert seen[-1]["cmd"] == ["lk", "agent", "deploy"]
    assert seen[-1]["secrets"] == "OPENAI_API_KEY=sk-test\nELEVEN_API_KEY=el-test\n"
    assert seen[-1]["mode"] == 0o600
    assert "el-test" not in seen[-1]["settings"] and 'EMCEE_MAX_ENDPOINTING="0.8"' in seen[-1]["settings"]

    assert "EMCEE_TTS_MODEL" not in seen[-1]["settings"]  # with the key: ElevenLabs, the default

    del env["ELEVEN_API_KEY"]  # no ElevenLabs key: the agent speaks with Cartesia...
    dc.deploy_agent(env, "us-east")
    assert seen[-1]["secrets"] == "OPENAI_API_KEY=sk-test\n"
    # ...even though a deploy can't remove an ElevenLabs key an earlier deploy left on LiveKit Cloud
    assert 'EMCEE_TTS_MODEL="cartesia/sonic-3"' in seen[-1]["settings"]
    env["EMCEE_TTS_MODEL"] = "gpt-4o-mini-tts"  # a voice chosen in .env.local stays
    dc.deploy_agent(env, "us-east")
    assert 'EMCEE_TTS_MODEL="gpt-4o-mini-tts"' in seen[-1]["settings"] and "cartesia" not in seen[-1]["settings"]
    # an ElevenLabs model named in .env.local, without its key: Cartesia too (as on the laptop), with
    # event.yaml's Cartesia voice rather than EMCEE_TTS_VOICE (an ElevenLabs voice ID)
    env.update(EMCEE_TTS_MODEL="eleven_v4_turbo", EMCEE_TTS_VOICE="iP95p4xoKVk53GoZ742B")
    dc.deploy_agent(env, "us-east")
    assert 'EMCEE_TTS_MODEL="cartesia/sonic-3"' in seen[-1]["settings"] and "eleven_" not in seen[-1]["settings"]
    assert "EMCEE_TTS_VOICE" not in seen[-1]["settings"]
    env["ELEVEN_API_KEY"] = "el-test"  # ...but with its key, that model and voice are the agent's
    dc.deploy_agent(env, "us-east")
    assert 'EMCEE_TTS_MODEL="eleven_v4_turbo"' in seen[-1]["settings"]
    assert 'EMCEE_TTS_VOICE="iP95p4xoKVk53GoZ742B"' in seen[-1]["settings"]


def test_the_hint_for_deleting_an_old_elevenlabs_key_sends_only_the_agents_secrets(tmp_path, monkeypatch, capsys):
    """Without ELEVEN_API_KEY the deploy says how to delete one an earlier deploy left on LiveKit
    Cloud. A bare `lk agent update-secrets --overwrite` offers to upload all of .env.local (access
    keys and laptop tuning, which would then override cloud-settings.env): the hint must name the
    secrets it sends, and send only the agent's own."""
    (tmp_path / "livekit.toml").write_text('[agent]\n  id = "CA_test"\n', encoding="utf-8")
    monkeypatch.setattr(dc, "ROOT", tmp_path)
    monkeypatch.setattr(dc, "tool", lambda name, install: name)
    monkeypatch.setattr(dc.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(dc, "run_lk", lambda cmd, env, cwd: None)
    dc.deploy_agent({"LIVEKIT_URL": "wss://x.livekit.cloud", "LIVEKIT_API_KEY": "lk-key", "LIVEKIT_API_SECRET": "s",
                     "OPENAI_API_KEY": "sk-test", "EMCEE_OPERATOR_KEY": "o" * 30, "EMCEE_ACCESS_KEY": "a" * 30,
                     "EMCEE_MODE": "always"}, "us-east")
    out = capsys.readouterr().out
    hints = [line.strip() for line in out.splitlines() if "update-secrets" in line]
    assert hints == [dc.replace_secrets_command(["OPENAI_API_KEY"])]
    assert re.search(r'update-secrets --overwrite --secrets-file <\(printf "OPENAI_API_KEY=%s\\n" "\$OPENAI_API_KEY"\)\)$',
                     hints[0])
    assert "restarts the agent" in out and "sk-test" not in out


def test_no_bare_update_secrets_in_the_docs():
    for path in (ROOT / "README.md", ROOT / ".env.example", ROOT / "web" / "index.html"):
        for mention in re.findall(r"update-secrets[^\n`]*", path.read_text(encoding="utf-8")):
            assert re.search(r"--secrets(-file)?\s", mention), (path.name, mention)


def test_the_screen_warning_comes_before_the_links(capsys):
    """The operator key lets anyone make Emcee speak through the PA."""
    dc.print_links({"EMCEE_WEB_URL": "https://x.vercel.app", "EMCEE_OPERATOR_KEY": "o" * 30,
                    "EMCEE_ACCESS_KEY": "a" * 30}, reveal=True)
    out = capsys.readouterr().out
    assert out.index("Don't show this terminal on a projected or mirrored screen") < out.index("#key=")


def test_the_cartesia_pin_is_the_agents_cartesia_model():
    from cohost.config import CARTESIA_MODEL

    assert dc.CARTESIA_MODEL == CARTESIA_MODEL


def test_agent_secrets_never_go_into_the_uploaded_folder(tmp_path, monkeypatch):
    """`lk agent deploy .` uploads the build folder and the Dockerfile copies all of it into the
    image: the secrets file must sit beside it, and be gone afterwards."""
    (tmp_path / "livekit.toml").write_text('[agent]\n  id = "CA_test"\n', encoding="utf-8")
    monkeypatch.setattr(dc, "ROOT", tmp_path)
    monkeypatch.setattr(dc, "tool", lambda name, install: name)
    monkeypatch.setattr(dc.subprocess, "run", lambda *a, **k: None)  # `lk agent status`
    seen: dict = {}

    def fake_run_lk(cmd, env, cwd):
        build = Path(cwd)
        secrets = Path(cmd[cmd.index("--secrets-file") + 1])
        uploaded = [p for p in build.rglob("*") if p.is_file()]
        seen.update(build=build, secrets=secrets, inside=build in secrets.parents,
                    leaks=[p.name for p in uploaded if b"sk-test" in p.read_bytes() or b"el-test" in p.read_bytes()])

    monkeypatch.setattr(dc, "run_lk", fake_run_lk)
    dc.deploy_agent({"LIVEKIT_URL": "wss://x.livekit.cloud", "LIVEKIT_API_KEY": "lk-key", "LIVEKIT_API_SECRET": "s",
                     "OPENAI_API_KEY": "sk-test", "ELEVEN_API_KEY": "el-test"}, "us-east")
    assert seen["inside"] is False and seen["leaks"] == []
    assert not seen["secrets"].exists() and not seen["build"].exists()  # the temporary folder is gone


@pytest.mark.parametrize("setting, sent_value", [(None, "0"), ("1", "1"), ("0", "0"), ("true", "0")])
def test_the_web_app_gets_exactly_its_nine_settings(env_file, monkeypatch, setting, sent_value):
    """Vercel gets what api/_lib.js reads, and never the agent's own keys (OpenAI, ElevenLabs).
    EMCEE_OPEN_ACCESS is always sent ("1" only for 1), so deleting the line locks the pages again."""
    env_file.write_text("A=1\n", encoding="utf-8")
    sent: dict[str, str] = {}

    def fake_subprocess_run(cmd, **kwargs):  # `vercel env add NAME production ...`, the value on stdin
        if cmd[1:3] == ["env", "add"]:
            sent[cmd[3]] = kwargs.get("input")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(dc.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(dc, "run", lambda cmd, **kwargs: "Aliased: https://x.vercel.app [1s]")
    env = {"LIVEKIT_URL": "wss://x.livekit.cloud", "LIVEKIT_API_KEY": "lk-key", "LIVEKIT_API_SECRET": "s",
           "OPENAI_API_KEY": "sk-test", "ELEVEN_API_KEY": "el-test", "EMCEE_OPERATOR_KEY": "o" * 30,
           "EMCEE_ACCESS_KEY": "a" * 30}
    if setting is not None:
        env["EMCEE_OPEN_ACCESS"] = setting
    dc.deploy_web(env, "vercel")
    assert list(sent) == ["LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "EMCEE_OPERATOR_KEY", "EMCEE_ACCESS_KEY",
                          "EMCEE_AGENT_NAME", "EMCEE_ROOM", "EMCEE_MIC_IDENTITY", "EMCEE_OPEN_ACCESS"]
    assert sent["EMCEE_OPEN_ACCESS"] == sent_value  # the access keys are sent either way: re-locking needs nothing else


def test_open_pages_get_plain_links_without_keys(capsys):
    env = {"EMCEE_WEB_URL": "https://x.vercel.app", "EMCEE_OPERATOR_KEY": "o" * 30, "EMCEE_ACCESS_KEY": "a" * 30,
           "EMCEE_OPEN_ACCESS": "1"}
    dc.print_links(env, reveal=True)
    out = capsys.readouterr().out
    assert "https://x.vercel.app/console\n" in out and "https://x.vercel.app/stage\n" in out
    assert "#key=" not in out and "o" * 30 not in out and "a" * 30 not in out
    assert "The pages are open" in out and "--web" in out


# -- round 5: explicit deploys only, and never a second agent or site beside the live ones ------
LIVE_ENV = ("LIVEKIT_URL=wss://show.livekit.cloud\nLIVEKIT_API_KEY=APIlive\nLIVEKIT_API_SECRET=live-secret\n"
            "OPENAI_API_KEY=sk-live\nEMCEE_OPERATOR_KEY=" + "o" * 30 + "\nEMCEE_ACCESS_KEY=" + "a" * 30 + "\n")


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """Another checkout of the project: .env.local copied over, no livekit.toml, no .vercel/.
    Every outside command is recorded instead of run (no real lk or vercel)."""
    (tmp_path / ".env.local").write_text(LIVE_ENV + "EMCEE_WEB_URL=https://live.example.app\n", encoding="utf-8")
    monkeypatch.setattr(dc, "ROOT", tmp_path)
    monkeypatch.setattr(dc, "ENV_FILE", tmp_path / ".env.local")
    monkeypatch.setattr(dc, "tool", lambda name, install: name)
    monkeypatch.setattr(dc, "vercel_ready", lambda: "vercel")
    calls: list[list[str]] = []
    agents = {"list": "│ CA_live123 │ us-east │ Running │"}

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return agents["list"] if cmd[1:3] == ["agent", "list"] else "Aliased: https://new.example.app"

    monkeypatch.setattr(dc, "run", fake_run)
    monkeypatch.setattr(dc, "run_lk", lambda cmd, env, cwd: calls.append(cmd))
    monkeypatch.setattr(dc.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(
        returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(dc.signal, "signal", lambda *a: None)
    return SimpleNamespace(root=tmp_path, calls=calls, agents=agents)


def deploy(monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["deploy_cloud.py", *flags])
    dc.main()


def test_no_flag_prints_the_help_and_deploys_nothing(checkout, monkeypatch, capsys):
    with pytest.raises(SystemExit) as e:
        deploy(monkeypatch)
    assert e.value.code not in (0, None) and "--all" in str(e.value)
    assert "--all" in capsys.readouterr().err  # the help
    assert checkout.calls == []


def test_the_script_run_bare_never_reaches_lk_or_vercel(tmp_path):
    """The real file, run with no flag: help and a non-zero exit before .env.local is even read.
    PATH holds only fake lk and vercel, which record any call."""
    fake = tmp_path / "bin"
    fake.mkdir()
    for name in ("lk", "vercel"):
        (fake / name).write_text(f'#!/bin/sh\necho "{name} $*" >> "{tmp_path}/calls.log"\nexit 1\n')
        (fake / name).chmod(0o755)
    import subprocess

    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "deploy_cloud.py")], capture_output=True, text=True,
                         timeout=60, env={"PATH": f"{fake}:/usr/bin:/bin", "HOME": str(tmp_path)})
    assert out.returncode != 0 and "--all" in out.stderr and "usage:" in out.stderr
    assert not (tmp_path / "calls.log").exists()


def test_all_deploys_the_agent_and_the_web_app(checkout, monkeypatch):
    (checkout.root / "livekit.toml").write_text('[agent]\n  id = "CA_live123"\n', encoding="utf-8")
    (checkout.root / ".vercel").mkdir()
    (checkout.root / ".vercel" / "project.json").write_text("{}", encoding="utf-8")
    done = []
    monkeypatch.setattr(dc, "live_access_keys", lambda vercel: True)
    monkeypatch.setattr(dc, "deploy_agent", lambda env, region: done.append("agent"))
    monkeypatch.setattr(dc, "deploy_web", lambda env, vercel: done.append("web"))
    deploy(monkeypatch, "--all")
    assert done == ["agent", "web"]


def test_a_checkout_without_vercel_link_does_not_create_a_second_site(checkout, monkeypatch):
    with pytest.raises(SystemExit) as e:
        deploy(monkeypatch, "--web")
    assert "--project" in str(e.value) and "Copy .vercel/" in str(e.value)
    assert not [c for c in checkout.calls if c[1:2] == ["link"] or c[1:2] == ["deploy"]]
    assert "EMCEE_WEB_URL=https://live.example.app" in (checkout.root / ".env.local").read_text(encoding="utf-8")
    # naming the project links that one
    monkeypatch.setattr(dc, "live_access_keys", lambda vercel: True)
    monkeypatch.setattr(dc, "deploy_web", lambda env, vercel: None)
    deploy(monkeypatch, "--web", "--project", "the-live-one")
    assert ["vercel", "link", "--yes", "--project", "the-live-one"] in checkout.calls


def test_a_checkout_without_livekit_toml_does_not_create_a_second_agent(checkout, monkeypatch):
    with pytest.raises(SystemExit) as e:
        deploy(monkeypatch, "--agent")
    assert "lk agent config --id CA_live123" in str(e.value) and "--new-agent" in str(e.value)
    assert "if CA_live123 is Emcee's agent" in str(e.value)  # not presented as certain
    assert not [c for c in checkout.calls if c[1:3] in (["agent", "create"], ["agent", "deploy"])]
    deploy(monkeypatch, "--agent", "--new-agent")  # asked for: created
    assert [c for c in checkout.calls if c[1:3] == ["agent", "create"]]


def test_a_genuine_first_deploy_still_creates_the_agent(checkout, monkeypatch):
    checkout.agents["list"] = "No agents found"
    deploy(monkeypatch, "--agent")
    assert [c for c in checkout.calls if c[1:3] == ["agent", "create"]]


def test_sample_values_from_env_example_are_refused(checkout, monkeypatch):
    (checkout.root / ".env.example").write_text((ROOT / ".env.example").read_text(encoding="utf-8"), encoding="utf-8")
    (checkout.root / ".env.local").write_text((ROOT / ".env.example").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        deploy(monkeypatch, "--rotate-keys")
    assert "LIVEKIT_URL" in str(e.value) and "OPENAI_API_KEY" in str(e.value) and "sample value" in str(e.value)
    assert checkout.calls == []


def test_a_stopped_deploy_still_removes_the_agents_secrets(checkout, monkeypatch):
    """SIGTERM (a closed editor, `kill`) used to end the script at once, leaving the temporary
    folder with agent-secrets.env behind."""
    (checkout.root / "livekit.toml").write_text('[agent]\n  id = "CA_live123"\n', encoding="utf-8")
    handlers: dict = {}
    monkeypatch.setattr(dc.signal, "signal", lambda sig, fn: handlers.__setitem__(sig, fn))
    seen: dict = {}

    def stopped_mid_upload(cmd, env, cwd):
        seen["secrets"] = Path(cmd[cmd.index("--secrets-file") + 1])
        assert seen["secrets"].exists()
        handlers[dc.signal.SIGTERM](dc.signal.SIGTERM, None)  # what the signal would do here

    monkeypatch.setattr(dc, "run_lk", stopped_mid_upload)
    with pytest.raises(SystemExit) as e:
        deploy(monkeypatch, "--agent")
    assert e.value.code == 143
    assert not seen["secrets"].exists() and not seen["secrets"].parent.exists()


def test_a_hang_up_still_removes_the_agents_secrets(checkout, monkeypatch):
    """SIGHUP: the Terminal window running the deploy was closed (or a hang-up reached `... | tee`)."""
    (checkout.root / "livekit.toml").write_text('[agent]\n  id = "CA_live123"\n', encoding="utf-8")
    handlers: dict = {}
    monkeypatch.setattr(dc.signal, "signal", lambda sig, fn: handlers.__setitem__(sig, fn))
    seen: dict = {}

    def hung_up_mid_upload(cmd, env, cwd):
        seen["secrets"] = Path(cmd[cmd.index("--secrets-file") + 1])
        handlers[dc.signal.SIGHUP](dc.signal.SIGHUP, None)

    monkeypatch.setattr(dc, "run_lk", hung_up_mid_upload)
    with pytest.raises(SystemExit) as e:
        deploy(monkeypatch, "--agent")
    assert e.value.code == 129
    assert not seen["secrets"].exists() and not seen["secrets"].parent.exists()


def test_a_hang_up_while_vercel_links_still_puts_env_local_back(checkout, monkeypatch):
    original = (checkout.root / ".env.local").read_text(encoding="utf-8")
    handlers: dict = {}
    monkeypatch.setattr(dc.signal, "signal", lambda sig, fn: handlers.__setitem__(sig, fn))

    def link_rewrites_then_hang_up(cmd, **kw):
        checkout.calls.append(cmd)
        if cmd[1:2] == ["link"]:  # a Vercel CLI that pulls the project's environment into .env.local
            (checkout.root / ".env.local").write_text("# Created by Vercel CLI\n", encoding="utf-8")
            handlers[dc.signal.SIGHUP](dc.signal.SIGHUP, None)
        return ""

    monkeypatch.setattr(dc, "run", link_rewrites_then_hang_up)
    with pytest.raises(SystemExit) as e:
        deploy(monkeypatch, "--web", "--project", "the-live-one")
    assert e.value.code == 129
    assert (checkout.root / ".env.local").read_text(encoding="utf-8") == original


def test_a_first_deploy_has_no_earlier_key_to_delete_and_lists_what_it_sends(checkout, monkeypatch, capsys):
    checkout.agents["list"] = ""
    with open(checkout.root / ".env.local", "a", encoding="utf-8") as f:
        f.write("EMCEE_TTS_MODEL=eleven_v4_turbo\nEMCEE_TTS_VOICE=iP95p4xoKVk53GoZ742B\nEMCEE_MODE=always\n")
    deploy(monkeypatch, "--agent")
    out = capsys.readouterr().out
    assert "update-secrets" not in out and "earlier deploy" not in out  # nothing on LiveKit Cloud yet
    sent = [line for line in out.splitlines() if "tuning sent to the agent" in line]
    assert sent == ["  tuning sent to the agent: EMCEE_MODE=always, EMCEE_TTS_MODEL=cartesia/sonic-3"]


@pytest.mark.parametrize("value, warned", [("true", True), ("yes", True), ("1", False), ("0", False)])
def test_an_odd_open_access_value_is_pointed_out(checkout, monkeypatch, capsys, value, warned):
    with open(checkout.root / ".env.local", "a", encoding="utf-8") as f:
        f.write(f"EMCEE_OPEN_ACCESS={value}\n")
    deploy(monkeypatch, "--links")
    assert ("neither 1 nor 0" in capsys.readouterr().out) is warned


def test_no_doc_or_message_says_to_run_the_deploy_without_a_flag():
    """With no flag the script only prints its help: every command the docs give names what to deploy."""
    paths = [ROOT / "README.md", ROOT.parent / "README.md", ROOT / ".env.example", ROOT / "run_show.py",
             ROOT / "agent.py", ROOT / "stage_server.py", *(ROOT / "web").glob("*.html"),
             *(ROOT / "web" / "js").glob("*.js"), *(ROOT / "api").glob("*.js"), *(ROOT / "scripts").glob("*.py")]
    for path in paths:
        if not path.exists():
            continue
        bare = re.findall(r"python3? scripts/deploy_cloud\.py(?![ \t]+--)", path.read_text(encoding="utf-8"))
        assert not bare, (path.name, bare)


# -- round 6: nothing of a key in the output, no site forked by a typo, no guessed agent ----------
SECRETS = {"LIVEKIT_API_KEY": "Kq7Zw" + "1" * 10, "LIVEKIT_API_SECRET": "Vx3Pj" + "2" * 30,
           "EMCEE_OPERATOR_KEY": "Op9Rt" + "3" * 25, "EMCEE_ACCESS_KEY": "St4Gh" + "4" * 25}


def test_the_deploy_output_shows_nothing_of_a_key_or_secret(checkout, monkeypatch, capsys):
    """Deploy output gets pasted and logged: not even the first characters of a key."""
    env = LIVE_ENV
    for name, value in SECRETS.items():
        env = re.sub(rf"^{name}=.*$", f"{name}={value}", env, flags=re.M)
    (checkout.root / ".env.local").write_text(env + "EMCEE_WEB_URL=https://live.example.app\n", encoding="utf-8")
    (checkout.root / ".vercel").mkdir()
    (checkout.root / ".vercel" / "project.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(dc, "live_access_keys", lambda vercel: True)
    deploy(monkeypatch, "--web")
    out = capsys.readouterr()
    shown = out.out + out.err
    for name, value in SECRETS.items():
        assert value[:3] not in shown, name
        assert f"  {name} = (set, hidden)" in shown
    assert "/console#key=(hidden)" in shown and "/stage#key=(hidden)" in shown


def test_an_unknown_project_name_stops_before_anything_is_linked(checkout, monkeypatch):
    """`vercel link --yes --project <typo>` would create a new project: the pages would go to a new
    site and the live one would stay as it is."""
    def vercel_cli(cmd, **kw):
        checkout.calls.append(cmd)
        unknown = cmd[1:3] == ["project", "inspect"] and cmd[3] != "the-live-one"
        return SimpleNamespace(returncode=1 if unknown else 0, stdout="",
                               stderr="Error: Project not found (the-live-onee)\n" if unknown else "")

    monkeypatch.setattr(dc.subprocess, "run", vercel_cli)
    with pytest.raises(SystemExit) as e:
        deploy(monkeypatch, "--web", "--project", "the-live-onee")
    assert "no project named 'the-live-onee'" in str(e.value) and "https://live.example.app" in str(e.value)
    assert ["vercel", "project", "inspect", "the-live-onee"] in checkout.calls  # a read-only look-up
    assert not [c for c in checkout.calls if c[1:2] in (["link"], ["deploy"], ["env"])]
    assert "EMCEE_WEB_URL=https://live.example.app" in (checkout.root / ".env.local").read_text(encoding="utf-8")
    # the right name goes ahead
    monkeypatch.setattr(dc, "live_access_keys", lambda vercel: True)
    monkeypatch.setattr(dc, "deploy_web", lambda env, vercel: None)
    deploy(monkeypatch, "--web", "--project", "the-live-one")
    assert ["vercel", "link", "--yes", "--project", "the-live-one"] in checkout.calls


def test_a_first_site_needs_no_existing_project(checkout, monkeypatch):
    """No EMCEE_WEB_URL yet: --project names the project to create, nothing is looked up."""
    (checkout.root / ".env.local").write_text(LIVE_ENV, encoding="utf-8")
    monkeypatch.setattr(dc, "live_access_keys", lambda vercel: False)
    monkeypatch.setattr(dc, "deploy_web", lambda env, vercel: None)
    deploy(monkeypatch, "--web", "--project", "my-new-site")
    assert not [c for c in checkout.calls if c[1:3] == ["project", "inspect"]]
    assert ["vercel", "link", "--yes", "--project", "my-new-site"] in checkout.calls


@pytest.mark.parametrize("address, warned", [("https://new.example.app", True), ("https://live.example.app", False)])
def test_pages_that_land_on_a_different_site_are_pointed_out(checkout, monkeypatch, capsys, address, warned):
    (checkout.root / ".vercel").mkdir()
    (checkout.root / ".vercel" / "project.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(dc, "live_access_keys", lambda vercel: True)
    monkeypatch.setattr(dc, "run", lambda cmd, **kw: checkout.calls.append(cmd) or f"Aliased: {address}")
    deploy(monkeypatch, "--web")
    out = capsys.readouterr().out
    assert ("different site than before" in out and "https://live.example.app, is still live" in out) is warned
    assert f"EMCEE_WEB_URL={address}" in (checkout.root / ".env.local").read_text(encoding="utf-8")


def test_with_several_agents_the_relink_hint_guesses_none(checkout, monkeypatch):
    """Another app's agent may share the LiveKit project: no ready-made command for a guessed one."""
    checkout.agents["list"] = "│ CA_aaaOtherApp │ us-east │ Running │\n│ CA_zzzEmcee │ us-east │ Running │"
    with pytest.raises(SystemExit) as e:
        deploy(monkeypatch, "--agent")
    msg = str(e.value)
    assert "2 agents: CA_aaaOtherApp, CA_zzzEmcee" in msg and 'agent_name "emcee-cloud"' in msg
    assert "lk agent config --id CA_aaaOtherApp)" in msg and "lk agent config --id CA_zzzEmcee)" in msg
    assert "lk agent logs --id <ID>)" in msg and "#" not in msg  # (no comments in lines to paste)
    assert not [c for c in checkout.calls if c[1:3] in (["agent", "create"], ["agent", "deploy"])]


def test_a_stopped_deploy_does_not_leave_lk_running(tmp_path, monkeypatch):
    """Without a terminal, run_lk runs `lk agent deploy` under `script` (a pseudo-terminal) in its own
    process group. When the deploy itself is stopped while lk runs (SIGTERM or SIGHUP end it with
    SystemExit, Ctrl+C with KeyboardInterrupt), run_lk's finally must stop lk too."""
    import contextlib
    import os
    import time

    started = tmp_path / "lk.pid"
    fake = tmp_path / "lk"  # a deploy that takes a while
    fake.write_text(f'#!/bin/sh\necho $$ > "{started}"\nexec sleep 30\n')
    fake.chmod(0o755)

    def stopped_while_lk_runs(*args, **kwargs):  # select.select, while run_lk waits for lk's output
        for _ in range(200):
            if started.exists() and started.read_text().strip():
                break
            time.sleep(0.05)
        raise SystemExit(143)  # what the SIGTERM handler does

    monkeypatch.setattr(dc.select, "select", stopped_while_lk_runs)
    with pytest.raises(SystemExit):
        dc.run_lk([str(fake), "agent", "deploy"], dict(os.environ), tmp_path)
    pid = int(started.read_text())
    try:
        for _ in range(100):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            pytest.fail("lk was left running after the deploy stopped")
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, dc.signal.SIGKILL)
