"""The old `setup`/`recover` flow and the global config.json are gone (plan item 8.6b).

Every command acts on a config (`-C <config>`, `configs/<name>.toml` + its state file); nothing
reads or writes ~/.config/cloudgpu/config.json any more, and nothing deletes one a user still has.

No real API, instance or key: HOME and the cloudgpu config dir are temp dirs, Lambda's one request
function and every subprocess (ssh, rsync) are replaced by something that records the call and
fails, and the per-config paths run over fakes of the sync and ssh layer.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

import cloudgpu
from cloudgpu import cli
from cloudgpu.local import config, lambda_api, ssh, sync

SRC = Path(cloudgpu.__file__).resolve().parent
OLD_HOST = "ubuntu@10.9.8.7"
OLD_RECORD = {"host": OLD_HOST, "persistent_dir": "/lambda/nfs/old-fs", "launch": {"filesystem": "old-fs"}}
HOST = "ubuntu@1.2.3.4"
PDIR = "/lambda/nfs/box-fs"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A fake HOME whose cloudgpu config dir is the one the code uses; no config.json yet."""
    fake_home = tmp_path / "home"
    config_dir = fake_home / ".config" / "cloudgpu"
    config_dir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(config, "CONFIG_DIR", config_dir)
    # Base code also kept the file's path at import time; point it here too, so a red run is safe.
    monkeypatch.setattr(config, "CONFIG_FILE", config_dir / "config.json", raising=False)
    return config_dir


@pytest.fixture
def old_record(home):
    """A config.json left over from the old flow, naming a host."""
    path = home / "config.json"
    path.write_text(json.dumps(OLD_RECORD, indent=2) + "\n")
    return path


@pytest.fixture
def outside(monkeypatch):
    """Every call that would leave this process is recorded and fails, so nothing is reached."""
    calls: list[tuple] = []

    def request(method, path, body=None):
        calls.append(("lambda", method, path))
        raise lambda_api.LambdaAPIError("no Lambda call may be made here")

    def process(*args, **kwargs):
        calls.append(("subprocess", args))
        raise OSError("no subprocess may be started here")

    monkeypatch.setattr(lambda_api, "_request", request)
    monkeypatch.setattr(subprocess, "run", process)
    monkeypatch.setattr(subprocess, "Popen", process)
    monkeypatch.setenv("LAMBDA_API_KEY", "dummy-key-not-real")
    return calls


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """configs/box.toml with a running instance in its state, as the current directory."""
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "box.toml").write_text('gpu = ["gh200"]\nssh_key = "mini"\nfilesystem = "box-fs"\n')
    (root / "configs" / "box.state.json").write_text(json.dumps({"host": HOST, "persistent_dir": PDIR}))
    monkeypatch.chdir(root)
    return root


def _invoke(capfd, args):
    result = CliRunner().invoke(cli.cli, args)
    captured = capfd.readouterr()
    return result, result.output + captured.out + captured.err


def _flat(text):
    return " ".join(text.split())


# --- the commands are gone -------------------------------------------------------------------------


def test_help_lists_neither_setup_nor_recover(home, capfd):
    """Catches: `setup` or `recover` still registered on the CLI."""
    result, out = _invoke(capfd, ["--help"])
    assert result.exit_code == 0, out
    commands = out[out.index("Commands:"):]
    names = {m.group(1) for m in re.finditer(r"^\s{2}(\S+)", commands, re.M)}
    assert "up" in names and "status" in names, out  # the listing was read
    assert "setup" not in names and "recover" not in names, out


@pytest.mark.parametrize("args", [["setup", OLD_HOST], ["recover"], ["recover", "-C", "box"]],
                         ids=["setup HOST", "recover", "recover -C"])
def test_setup_and_recover_are_unknown_commands(home, old_record, outside, repo, capfd, args):
    """Catches: `setup` or `recover` still running (and so still reading or writing config.json)."""
    result, out = _invoke(capfd, args)
    assert result.exit_code == 2, out
    assert "No such command" in out, out
    assert outside == []
    assert json.loads(old_record.read_text()) == OLD_RECORD


# --- no -C: the error names -C, never `setup`, even with a config.json naming a host ---------------

NO_CONFIG = {
    "status": ["status"],
    "status --json": ["status", "--json"],
    "ssh": ["ssh"],
    "ssh -- cmd": ["ssh", "--", "nvidia-smi"],
    "forward": ["forward"],
    "forward -p": ["forward", "-p", "8188"],
    "install": ["install", "--app", "comfyui"],
}


@pytest.mark.parametrize("args", NO_CONFIG.values(), ids=NO_CONFIG.keys())
def test_no_config_names_dash_c_not_setup(home, old_record, outside, repo, capfd, args):
    """Catches: a command with no -C falling back to the host in config.json (reaching for it over
    ssh), or telling the user to run `cloudgpu setup`."""
    result, out = _invoke(capfd, args)
    assert result.exit_code not in (0, None), out
    assert "Traceback" not in out
    flat = _flat(out)
    assert "-C <config>" in flat, out
    assert "cloudgpu ls" in flat, out
    assert "setup" not in flat, out
    assert OLD_HOST not in flat, out
    assert outside == []  # no ssh, rsync or Lambda call was tried
    assert json.loads(old_record.read_text()) == OLD_RECORD  # left alone, never deleted


BARE_HOST = {
    "status HOST": ["status", HOST],
    "install HOST": ["install", HOST, "--app", "comfyui"],
    "ssh -H HOST": ["ssh", "-H", HOST],
    "forward -H HOST": ["forward", "-H", HOST],
    "forward -H HOST --run": ["forward", "-H", HOST, "-p", "8188", "--run", "nvidia-smi"],
}


@pytest.mark.parametrize("args", BARE_HOST.values(), ids=BARE_HOST.keys())
def test_bare_host_forms_that_needed_config_json_are_refused(home, old_record, outside, repo, capfd, args):
    """Catches: a bare-host form still working only by reading the persistent dir from config.json."""
    result, out = _invoke(capfd, args)
    assert result.exit_code not in (0, None), out
    assert "Traceback" not in out
    assert "setup" not in _flat(out), out
    assert outside == []
    assert json.loads(old_record.read_text()) == OLD_RECORD


def test_forward_host_port_needs_no_config_json(home, repo, monkeypatch, capfd):
    """Catches: `forward --host H --port P` (which needs no persistent dir) broken along with the
    forms that did, or still reading config.json for a persistent dir it never uses."""
    calls = []
    monkeypatch.setattr(ssh, "ssh_interactive", lambda host, cmd=None, ssh_args=None: calls.append((host, ssh_args)) or 0)
    result, out = _invoke(capfd, ["forward", "-H", HOST, "-p", "8188", "--no-reconnect"])
    assert result.exit_code == 0, out
    assert calls and calls[0][0] == HOST and "8188:localhost:8188" in calls[0][1], calls
    assert not (home / "config.json").exists()


# --- the per-config paths write no config.json ----------------------------------------------------


@pytest.fixture
def fake_instance(monkeypatch):
    """The instance behind the sync and ssh layer: remote calls are recorded and answered."""
    seen: list = []
    monkeypatch.setattr(sync, "sync_remote", lambda host, pdir: seen.append(("sync", host, pdir)))
    status = json.dumps({"detection": {}, "apps": {}})
    import cloudgpu.local.status_view as status_view

    monkeypatch.setattr(status_view, "_remote_run", lambda host, pdir, cmd, *a, **k: seen.append(("remote", host, cmd)) or status)
    monkeypatch.setattr(ssh, "ssh_run", lambda host, cmd, **k: seen.append(("ssh", host, cmd)) or ssh.SSHResult(0, "", ""))
    return seen


@pytest.mark.parametrize("args", [["status", "-C", "box"], ["status", "-C", "box", "--json"],
                                  ["install", "-C", "box", "--app", "comfyui"]],
                         ids=["status -C", "status -C --json", "install -C"])
def test_per_config_paths_leave_no_config_json(home, repo, fake_instance, capfd, args):
    """Catches: a per-config command still writing the global config.json (as `install` once did
    through the old flow), or not reaching the config's own instance."""
    result, out = _invoke(capfd, args)
    assert result.exit_code == 0, out
    assert fake_instance and all(call[1] == HOST for call in fake_instance), fake_instance
    assert not (home / "config.json").exists()
    assert sorted(p.name for p in home.iterdir()) == []


def test_per_config_paths_leave_an_existing_config_json_alone(home, old_record, repo, fake_instance, capfd):
    """Catches: the code deleting or rewriting a config.json a user still has."""
    before = old_record.read_bytes()
    for args in (["status", "-C", "box"], ["install", "-C", "box", "--app", "comfyui"]):
        result, out = _invoke(capfd, args)
        assert result.exit_code == 0, out
    assert old_record.read_bytes() == before
    assert all(call[1] == HOST for call in fake_instance), fake_instance


# --- nothing in the source still knows the old flow ----------------------------------------------

FORBIDDEN = ["config.json", "CONFIG_FILE", "get_host", "save_host", "save_launch_info",
             "run_setup", "run_recover", "cloudgpu setup", "cloudgpu recover"]


def test_source_has_no_trace_of_the_old_flow():
    """Catches: leftover code or user-facing text for the global config.json or `setup`/`recover`."""
    hits = []
    for path in sorted(SRC.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for word in FORBIDDEN:
                if word in line:
                    hits.append(f"{path.relative_to(SRC)}:{lineno}: {word}: {line.strip()}")
    assert hits == [], "\n".join(hits)
