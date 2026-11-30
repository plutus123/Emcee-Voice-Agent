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
