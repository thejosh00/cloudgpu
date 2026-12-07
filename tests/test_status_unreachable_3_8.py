"""`status` says plainly when the recorded instance can't be reached, instead of a traceback
(plan item 3.8).

No real API, instance or ssh. `status` runs in process (as tests/test_path_profiles_3_6.py does),
with the real `sync.sync_remote` and `subprocess.run` faked inside it, so nothing is ever
started. The overdue case fakes `liveness.read_instance` with an active instance.
"""

from __future__ import annotations

import cloudgpu.local.host_cmds
import cloudgpu.local.lock_cmds
import cloudgpu.local.forwarding
import cloudgpu.local.liveness
import cloudgpu.local.sync
import cloudgpu.local.provisioning
import cloudgpu.local.status_view
import cloudgpu.local.sync_steps
import cloudgpu.local.targets
import json
import subprocess
import time

import pytest
from click.testing import CliRunner

from cloudgpu import cli
from cloudgpu.local import liveness

HOST = "ubuntu@68.209.107.127"
PDIR = "/lambda/nfs/p"


def _flat(output: str) -> str:
    return " ".join(output.split())


def _timeout_on(step):
    def run(cmd, *a, **k):
        if cmd[0] == step:
            raise subprocess.TimeoutExpired(cmd, k.get("timeout", 15))
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return run


def _ssh_refused(cmd, *a, **k):
    if cmd[0] == "ssh":
        raise subprocess.CalledProcessError(255, cmd)
    return subprocess.CompletedProcess(cmd, 0, "", "")


def _rsync_lost(cmd, *a, **k):
    if cmd[0] == "rsync":  # rsync reports the remote shell dying as its own exit 255
        raise subprocess.CalledProcessError(255, cmd)
    return subprocess.CompletedProcess(cmd, 0, "", "")


FAILURES = {
    "ssh-timeout": _timeout_on("ssh"),
    "rsync-timeout": _timeout_on("rsync"),
    "ssh-refused-255": _ssh_refused,
    "rsync-ssh-lost-255": _rsync_lost,
}


def _status(tmp_path, monkeypatch, run, *, overdue=False):
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    (repo / "configs" / "c.toml").write_text('gpu = ["gh200"]\nssh_key = "mini"\n')
    state = {"host": HOST, "persistent_dir": PDIR, "provisioned_profiles": ["gone-by-name"]}
    if overdue:
        state.update(instance_id="old-1", auto_terminate_at=int(time.time() - 3 * 3600))
        monkeypatch.setattr(cloudgpu.local.liveness, "read_instance", lambda i: liveness.Answer(
            liveness.Kind.ALIVE, {"id": i, "status": "active"}))
    (repo / "configs" / "c.state.json").write_text(json.dumps(state))
    monkeypatch.chdir(repo)
    for _mod in (cloudgpu.local.forwarding, cloudgpu.local.host_cmds, cloudgpu.local.lock_cmds, cloudgpu.local.status_view):
        monkeypatch.setattr(_mod, "_resolve_target", lambda host=None, config_name=None: (HOST, PDIR))
    monkeypatch.setattr(cloudgpu.local.sync.subprocess, "run", run)
    remote = []
    for _mod in (cloudgpu.local.lock_cmds, cloudgpu.local.provisioning, cloudgpu.local.status_view, cloudgpu.local.sync_steps, cloudgpu.local.targets):
        monkeypatch.setattr(_mod, "_remote_run", lambda *a, **k: remote.append(a) or "{}")
    r = CliRunner().invoke(cli.status, ["-C", "c"])
    return r, remote


def _assert_unreachable(r, remote):
    out = _flat(r.output)
    assert r.exit_code != 0, r.output
    # The exception is handled, not left to click (which would turn it into a traceback in a shell).
    assert r.exception is None or isinstance(r.exception, SystemExit), repr(r.exception)
    assert "Traceback" not in r.output, r.output
    assert "TimeoutExpired" not in out and "CalledProcessError" not in out, out
    assert f"Couldn't reach {HOST}" in out, out
    assert "may be gone or still booting" in out, out
    assert remote == []  # nothing more is tried after the sync failed


@pytest.mark.parametrize("failure", list(FAILURES))
def test_status_says_the_recorded_host_cant_be_reached(tmp_path, monkeypatch, failure):
    """Catches: a traceback (exit 1, after 15s) when the recorded instance doesn't answer ssh."""
    r, remote = _status(tmp_path, monkeypatch, FAILURES[failure])
    _assert_unreachable(r, remote)
    # What status said before the ssh is still said, first.
    out = _flat(r.output)
    warning = out.find("Recorded profile 'gone-by-name' can't be loaded")
    assert 0 <= warning < out.find("Couldn't reach"), out


@pytest.mark.parametrize("failure", ["ssh-timeout", "ssh-refused-255"])
def test_status_unreachable_and_overdue_keeps_the_overdue_line_and_exits_1(tmp_path, monkeypatch, failure):
    """Catches: the overdue report lost, or the exit no longer 1, when the overdue host is also unreachable."""
    r, remote = _status(tmp_path, monkeypatch, FAILURES[failure], overdue=True)
    _assert_unreachable(r, remote)
    assert r.exit_code == 1, r.output
    out = _flat(r.output)
    assert 0 <= out.find("Instance old-1 is OVERDUE") < out.find("Couldn't reach"), out


def test_status_still_raises_a_failure_that_is_not_about_reaching_the_host(tmp_path, monkeypatch):
    """Catches: every sync failure (here, the mkdir refused with exit 1) passed off as "unreachable"."""
    def mkdir_refused(cmd, *a, **k):
        if cmd[0] == "ssh":
            raise subprocess.CalledProcessError(1, cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    r, _ = _status(tmp_path, monkeypatch, mkdir_refused)
    assert isinstance(r.exception, subprocess.CalledProcessError), r.output
    assert "Couldn't reach" not in r.output


def test_status_with_a_reachable_host_is_unchanged(tmp_path, monkeypatch):
    """Catches: the new handling getting in the way when the sync works."""
    r, remote = _status(tmp_path, monkeypatch, lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 0, "", ""))
    assert r.exit_code == 0, r.output
    assert "Couldn't reach" not in r.output
    assert len(remote) == 1
