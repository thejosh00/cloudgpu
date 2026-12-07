"""`up` waits for ssh after the instance turns active, instead of trying once (item 2.2-fix).

Lambda reports `active` before the instance's sshd accepts connections, so a single ssh test right
after boot failed a real `up`. No network: the unit tests fake ssh_test and the clock; the
end-to-end ones run the real CLI against the fake Lambda with the ssh shim refusing the first tries.
"""

from __future__ import annotations

import json
import time
import types

import pytest

import cloudgpu.local.lambda_api
import cloudgpu.local.ssh
import cloudgpu.local.sync
import cloudgpu.local.targets as targets
from cloudgpu.local import ssh
from tests.fake_lambda import FakeLambda, run_cloudgpu

HOST = "ubuntu@1.2.3.4"


def _said(capsys) -> str:
    """Everything printed, out and err, with rich's line wrapping undone."""
    captured = capsys.readouterr()
    return " ".join((captured.out + captured.err).split())


class FakeClock:
    """time.monotonic and time.sleep for targets: sleeping moves the clock, nothing waits."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def wired(monkeypatch):
    """_setup_host with everything after the ssh test faked; returns (clock, tries, answer_from)."""
    clock = FakeClock()
    monkeypatch.setattr(targets, "time", types.SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep))
    monkeypatch.setattr(cloudgpu.local.lambda_api, "pace", lambda: 1.0)
    tries: list[float] = []
    answer_from = {"try": 1}

    def fake_test(host):
        tries.append(clock.now)
        # Each real try costs time too (up to ssh_test's 15 s timeout); a refused one is quick.
        clock.now += 1
        return len(tries) >= answer_from["try"]

    def fake_run(host, command, **kwargs):
        if "python3 -c" in command:
            return ssh.SSHResult(0, json.dumps({"mounts": ["fs"]}), "")
        return ssh.SSHResult(0, json.dumps({}), "")

    monkeypatch.setattr(cloudgpu.local.ssh, "ssh_test", fake_test)
    monkeypatch.setattr(cloudgpu.local.ssh, "ssh_run", fake_run)
    monkeypatch.setattr(cloudgpu.local.sync, "sync_remote", lambda host, pd: None)
    return clock, tries, answer_from


def test_ssh_failing_a_few_times_then_answering_goes_on(wired, capsys):
    """Catches: `up` giving up on the first refused ssh while sshd is still starting (the real failure)."""
    clock, tries, answer_from = wired
    answer_from["try"] = 4
    persistent_dir, _ = targets._setup_host(HOST, "fs")
    assert persistent_dir == "/lambda/nfs/fs"
    assert len(tries) == 4
    assert clock.sleeps and all(s == targets.SSH_RETRY_PAUSE for s in clock.sleeps)
    out = _said(capsys)
    assert "waiting up to 5 minutes" in out and f"SSH connection to {HOST} OK" in out


def test_ssh_never_answering_stops_after_the_bounded_wait(wired, capsys):
    """Catches: giving up after one try, or never giving up on a host that can't be reached."""
    clock, tries, answer_from = wired
    answer_from["try"] = 10**9
    start = clock.now
    with pytest.raises(SystemExit) as exc:
        targets._setup_host(HOST, "fs")
    assert exc.value.code == 1
    assert len(tries) > 1
    # Stopped once the wait ran out: not before it, and not more than one pause and one try after.
    assert targets.SSH_WAIT_SECONDS <= clock.now - start <= targets.SSH_WAIT_SECONDS + targets.SSH_RETRY_PAUSE + 2
    out = _said(capsys)
    assert f"Cannot connect to {HOST} via SSH after waiting" in out
    assert f"({len(tries)} tries)" in out and "ssh " + HOST in out


def test_ssh_answering_at_once_is_one_try_and_no_pause(wired, capsys):
    """Catches: the wait slowing down every `up` whose host is already reachable."""
    clock, tries, _ = wired
    targets._setup_host(HOST, "fs")
    assert len(tries) == 1 and clock.sleeps == []
    assert "waiting" not in _said(capsys)


def test_the_wait_is_a_few_minutes_with_a_short_pause():
    """Catches: the bound shrunk back to a single try's worth, or a pause that delays a ready host."""
    assert 120 <= targets.SSH_WAIT_SECONDS <= 600
    assert 1 <= targets.SSH_RETRY_PAUSE <= 10


# --- the real `up`, end to end, against the fake Lambda -------------------------------------------


def _ssh_tests(result):
    return [c for c in result.shim_calls if c["tool"] == "ssh" and c["command"] == "echo ok"]


@pytest.mark.parametrize("way", ["fresh", "reused"])
def test_up_goes_on_once_ssh_answers(tmp_path, way):
    """Catches: a launched (or found running) instance whose sshd is late failing step 2."""
    with FakeLambda() as fake:
        state = {"instance_id": fake.add_instance()} if way == "reused" else None
        result = run_cloudgpu(fake, tmp_path, ["up", "--config", "box"], state=state, pace=1000,
                              shim_env={"FAKE_SHIM_SSH_DOWN_TRIES": "2"})
    assert result.returncode == 0, result.output
    assert len(_ssh_tests(result)) == 3, result.output
    assert "isn't answering yet" in result.output and "Step 8/8" in result.output, result.output
    assert "Traceback" not in result.output, result.output


def test_up_stops_with_exit_1_when_ssh_never_answers(tmp_path):
    """Catches: `up` stopping on the first refusal, or hanging forever on a host that never answers."""
    with FakeLambda() as fake:
        result = run_cloudgpu(fake, tmp_path, ["up", "--config", "box"], pace=100,
                              shim_env={"FAKE_SHIM_SSH_DOWN_TRIES": "always"})
    assert result.returncode == 1, result.output
    assert len(_ssh_tests(result)) > 1, result.output
    assert "Cannot connect to ubuntu@" in result.output and "via SSH after waiting" in result.output
    assert "Step 2/8 stopped after" in result.output and "Step 3/8" not in result.output
    assert "Traceback" not in result.output, result.output


def test_ctrl_c_during_the_wait_stops_up_promptly(tmp_path):
    """Catches: the wait swallowing a Ctrl-C, or holding `up` until the whole wait runs out."""
    log = tmp_path / "shim-calls.jsonl"

    def waiting():
        return log.exists() and log.read_text().count('"echo ok"') >= 2

    with FakeLambda() as fake:
        started = time.monotonic()
        result = run_cloudgpu(fake, tmp_path, ["up", "--config", "box"], timeout=60,
                              shim_env={"FAKE_SHIM_SSH_DOWN_TRIES": "always"}, interrupt_when=waiting)
        took = time.monotonic() - started
    assert result.returncode != 0, result.output
    assert len(_ssh_tests(result)) >= 2, result.output
    assert "Step 2/8 stopped after" in result.output and "Step 3/8" not in result.output, result.output
    # The full wait is SSH_WAIT_SECONDS (5 minutes) at pace 1: the stop came long before it.
    assert took < 30, (took, result.output)
    assert result.state.get("instance_id"), result.output  # the launched instance stays tracked
