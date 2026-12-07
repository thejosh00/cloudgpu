"""Plan item 3-up-slow-install: a dropped or stalled ssh ends `up` promptly with a clear error.

phase3-v6's `up` sat in step 4/8 for over 2 hours: the ssh running ai-toolkit's install had no
ServerAliveInterval, so a dead connection was only noticed by the OS's TCP keepalive (2 h idle on
macOS), and the ssh under rsync had no BatchMode, so it could prompt for a key passphrase.

No real ssh, rsync or instance: subprocess is mocked, or the real CLI runs against the fake
Lambda with ssh and rsync shimmed.
"""

from __future__ import annotations

import cloudgpu.local.ssh
import cloudgpu.local.provisioning
import json
import re
import shlex
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from cloudgpu import cli
from cloudgpu.local import ssh, sync
from tests.fake_lambda import FakeLambda, run_cloudgpu

# What every ssh cloudgpu starts must carry: never prompt, give up on a dead connection in ~1 min.
REQUIRED = ("BatchMode=yes", "ServerAliveInterval=", "ServerAliveCountMax=", "ConnectTimeout=")


def _options(argv: list[str]) -> list[str]:
    """The values of every `-o` in an ssh argv."""
    return [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "-o"]


def _assert_keepalive_ssh(argv: list[str]) -> None:
    assert argv[0] == "ssh", argv
    opts = _options(argv)
    for want in REQUIRED:
        assert any(o.startswith(want) for o in opts), (want, argv)
    interval = int(next(o for o in opts if o.startswith("ServerAliveInterval=")).split("=")[1])
    count = int(next(o for o in opts if o.startswith("ServerAliveCountMax=")).split("=")[1])
    assert interval * count <= 120, "a dead connection must end within about two minutes"


@patch("cloudgpu.local.ssh.subprocess.run")
def test_ssh_run_carries_batchmode_and_keepalive(mock_run):
    """Catches: the install's ssh having no ServerAliveInterval, so a dead link is waited on for hours."""
    mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
    ssh.ssh_run("ubuntu@h", "true")
    ssh.ssh_run("ubuntu@h", "true", capture=False, timeout=3600)
    for call in mock_run.call_args_list:
        _assert_keepalive_ssh(call.args[0])


@patch("cloudgpu.local.ssh.subprocess.run")
def test_ssh_interactive_carries_batchmode_and_keepalive(mock_run):
    """Catches: `cloudgpu ssh` / `forward` hanging on a dead tunnel or prompting for a passphrase."""
    mock_run.return_value = MagicMock(returncode=0)
    ssh.ssh_interactive("ubuntu@h")
    ssh.ssh_interactive("ubuntu@h", ssh_args=["-L", "8188:localhost:8188", "-N"])
    for call in mock_run.call_args_list:
        _assert_keepalive_ssh(call.args[0])


def _sync_calls(fn, *args, **kwargs) -> list[list[str]]:
    calls: list[list[str]] = []

    def run(cmd, **kw):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0)

    with patch("cloudgpu.local.sync.subprocess.run", run):
        fn(*args, **kwargs)
    return calls


@pytest.mark.parametrize("helper", ["sync_remote", "copy_file", "copy_dir"])
def test_every_sync_ssh_and_rsync_carries_the_shared_options(helper, tmp_path):
    """Catches: rsync starting a plain ssh (no BatchMode: it prompted for id_ed25519's passphrase in
    phase3-v6) and sync.py's own ssh calls using BatchMode alone, without the keepalive."""
    src = tmp_path / "f.txt"
    src.write_text("x")
    calls = {
        "sync_remote": lambda: _sync_calls(sync.sync_remote, "ubuntu@h", "/lambda/nfs/fs"),
        "copy_file": lambda: _sync_calls(sync.copy_file, str(src), "ubuntu@h", "a/b/f.txt"),
        "copy_dir": lambda: _sync_calls(sync.copy_dir, str(tmp_path), "ubuntu@h", "/x/y", exclude=[".git"]),
    }[helper]()
    rsyncs = [c for c in calls if c[0] == "rsync"]
    sshs = [c for c in calls if c[0] == "ssh"]
    assert rsyncs and sshs, calls
    for argv in sshs:
        _assert_keepalive_ssh(argv)
    for argv in rsyncs:
        assert "-e" in argv, argv
        remote_shell = argv[argv.index("-e") + 1]
        _assert_keepalive_ssh(shlex.split(remote_shell))
        assert argv.index("-e") < len(argv) - 2  # before the source and destination


def test_sync_uses_the_same_option_set_as_ssh_run(tmp_path):
    """Catches: two option lists drifting apart (sync.py had its own `-o BatchMode=yes`)."""
    calls = _sync_calls(sync.copy_dir, str(tmp_path), "ubuntu@h", "/x/y")
    [ssh_call] = [c for c in calls if c[0] == "ssh"]
    [rsync_call] = [c for c in calls if c[0] == "rsync"]
    assert ssh_call[1:1 + len(ssh.SSH_OPTIONS)] == ssh.SSH_OPTIONS
    assert shlex.split(rsync_call[rsync_call.index("-e") + 1]) == ["ssh", *ssh.SSH_OPTIONS]


# --- a lost connection during an app install --------------------------------------------------

def _profile(workdir, name, apps):
    d = workdir / "profiles" / name
    d.mkdir(parents=True)
    (d / "cloudgpu.toml").write_text(f"apps = {json.dumps(apps)}\n")
    (d / "provision.py").write_text("print('provisioned')\n")


def _installs(calls):
    return [c["command"].split("--app ")[1] for c in calls
            if c["tool"] == "ssh" and " install --app " in c["command"]]


def test_install_whose_ssh_is_lost_fails_up_naming_the_app_and_records_nothing(tmp_path):
    """Catches: a dropped connection during ai-toolkit's install reported as a bare exit code (or
    waited on), the profile recorded as provisioned, or a re-run not carrying on from there."""
    _profile(tmp_path, "gen", ["comfyui", "ai-toolkit"])
    with FakeLambda() as fake:
        lost = run_cloudgpu(
            fake, tmp_path, ["up", "--config", "box", "-P", "gen"],
            config_extra="auto_terminate_hours = 8\n",
            shim_env={"FAKE_SHIM_FAIL_ON": " install --app ai-toolkit", "FAKE_SHIM_FAIL_EXIT": "255"},
        )
        assert "Traceback" not in lost.output, lost.output
        assert lost.returncode != 0, lost.output
        said = [line for line in lost.output.splitlines() if "ai-toolkit" in line and "connection" in line]
        assert len(said) == 1, lost.output
        assert re.search(r"connection .*lost|lost .*connection", said[0], re.I), said[0]
        assert "is up" not in lost.output
        assert not any("provision.py" in c["command"] for c in lost.shim_calls), lost.output
        assert "gen" not in json.dumps(lost.state.get("provisioned_profiles") or []), lost.state
        assert _installs(lost.shim_calls) == ["comfyui", "ai-toolkit"]

        # comfyui finished and the filesystem recorded it; ai-toolkit's install was cut off.
        before = len(lost.shim_calls)
        again = run_cloudgpu(
            fake, tmp_path, ["up", "--config", "box", "-P", "gen"],
            config_extra="auto_terminate_hours = 8\n",
            shim_env={"FAKE_SHIM_APPS": json.dumps({"comfyui": {"status": "installed", "version": "1"}})},
        )
    assert again.returncode == 0, again.output
    assert _installs(again.shim_calls[before:]) == ["ai-toolkit"], again.output
    assert "is up" in again.output


def test_install_that_times_out_fails_in_one_line_naming_the_app(monkeypatch, capsys):
    """Catches: a stalled install (connection alive, nothing finishing) ending `up` in a traceback."""
    def ssh_run(host, command, **kwargs):
        raise subprocess.TimeoutExpired(["ssh", host, command], kwargs.get("timeout", 0))

    monkeypatch.setattr(cloudgpu.local.ssh, "ssh_run", ssh_run)
    with pytest.raises(SystemExit) as exit_info:
        cloudgpu.local.provisioning._install_missing("ubuntu@h", "/lambda/nfs/fs", ["ai-toolkit"], {})
    assert exit_info.value.code not in (0, None)
    err = capsys.readouterr().err
    lines = [line for line in err.splitlines() if "ai-toolkit" in line]
    assert len(lines) == 1 and "timed out" in lines[0], err


# --- the installer says when each phase starts ------------------------------------------------

STAMP = re.compile(r"^>>> \[\d\d:\d\d:\d\dZ \+[0-9hms]+\] ")


def test_install_phases_are_stamped_with_time_and_elapsed(tmp_persistent_dir, capsys):
    """Catches: an install log that can't show where the time went (phase3-v6 had no timestamps)."""
    from cloudgpu.remote.apps.comfyui import ComfyUIInstaller
    from cloudgpu.remote.state import State
    from tests.test_comfyui_installer import TestInstallAfterARestore, _fake_clone

    module = "cloudgpu.remote.apps.comfyui"
    with (patch(f"{module}.prepare_venv_checks"), patch(f"{module}.prepare_app_dir"),
          patch(f"{module}.trust_repo_as_app"), patch(f"{module}.checkout_pin_as_app"),
          patch(f"{module}.git_version_as_app", return_value="abc1234"),
          patch(f"{module}.install_service"), patch(f"{module}.pip_install"),
          patch(f"{module}.check_torch_cuda", return_value=True), patch(f"{module}.app_step"),
          patch.object(ComfyUIInstaller, "_install_requirements"),
          patch.object(ComfyUIInstaller, "_ensure_torch"),
          patch(f"{module}.run", _fake_clone(TestInstallAfterARestore.REPO_FILES))):
        ComfyUIInstaller(State(tmp_persistent_dir)).install()
    err = capsys.readouterr().err.splitlines()
    for phase in ("Installing ComfyUI...", "Cloning ComfyUI...", "Creating venv",
                  "Installing ComfyUI requirements...", "Cloning ComfyUI-Manager...",
                  "ComfyUI installed successfully!"):
        lines = [line for line in err if phase in line]
        assert lines and all(STAMP.match(line) for line in lines), (phase, err)


def test_torch_phases_are_stamped(capsys):
    """Catches: the torch install (the longest quiet stretch) not saying when it began and ended."""
    from cloudgpu.remote.service import ensure_torch

    results = iter([False, True])
    ensure_torch("/v", prepare=lambda v: None, check=lambda v: next(results),
                 install_torch=lambda v, timeout: None, install=lambda *a, **k: None)
    err = capsys.readouterr().err.splitlines()
    for phase in ("Checking PyTorch CUDA availability", "Installing matching torchvision"):
        lines = [line for line in err if phase in line]
        assert lines and all(STAMP.match(line) for line in lines), (phase, err)
    from cloudgpu.remote import utils
    assert re.fullmatch(r"\+[0-9hms]+", utils.elapsed_since_start())
