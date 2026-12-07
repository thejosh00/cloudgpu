"""`cloudgpu forward` reconnects its tunnel when ssh ends on its own (plan item 8.3).

A fake ssh stands in for ``ssh.ssh_interactive``; a fake clock and sleep keep it instant.
"""

from __future__ import annotations

import cloudgpu.local.config
import cloudgpu.local.ssh
import json

from click.testing import CliRunner

from cloudgpu import cli
from cloudgpu.local import tunnel

EXIT_ON_FWD = ["-o", "ExitOnForwardFailure=yes"]
TUNNEL = EXIT_ON_FWD + ["-L", "8188:localhost:8188", "-N"]


def _repo(tmp_path, monkeypatch, host="ubuntu@1.2.3.4"):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "c.toml").write_text('gpu = ["gh200"]\nssh_key = "mini"\n')
    _set_state(tmp_path, host)
    pd = tmp_path / "profiles" / "generate"
    pd.mkdir(parents=True)
    (pd / "cloudgpu.toml").write_text('apps = ["comfyui"]\n')
    monkeypatch.chdir(tmp_path)


def _set_state(tmp_path, host):
    state = {"persistent_dir": "/lambda/nfs/p", "provisioned_profiles": ["generate"]}
    if host:
        state["host"] = host
    (tmp_path / "configs" / "c.state.json").write_text(json.dumps(state))


class Clock:
    """Each ssh attempt 'lasts' ``lasts`` seconds; sleeps are recorded, not waited."""

    def __init__(self, monkeypatch, lasts=1.0):
        self.now = 0.0
        self.lasts = lasts
        self.sleeps: list[float] = []
        monkeypatch.setattr(tunnel, "_clock", lambda: self.now)
        monkeypatch.setattr(tunnel, "_sleep", self.sleep)

    def sleep(self, s):
        self.sleeps.append(s)


def _ssh(monkeypatch, clock, results):
    """Fake ssh: each call takes the next of ``results`` (an exit code, or an exception to raise)."""
    calls = []

    def fake(host, command=None, *, ssh_args=None):
        calls.append({"host": host, "command": command, "ssh_args": ssh_args})
        clock.now += clock.lasts
        r = results(len(calls)) if callable(results) else results[len(calls) - 1]
        if isinstance(r, BaseException) or (isinstance(r, type) and issubclass(r, BaseException)):
            raise r
        return r

    monkeypatch.setattr(cloudgpu.local.ssh, "ssh_interactive", fake)
    return calls


def test_reconnects_with_same_forwards_after_ssh_exits(tmp_path, monkeypatch):
    """Bug: forward exited when ssh did, so a dropped connection lost the tunnel for good."""
    _repo(tmp_path, monkeypatch)
    clock = Clock(monkeypatch)
    calls = _ssh(monkeypatch, clock, [255, 255, KeyboardInterrupt])
    r = CliRunner().invoke(cli.forward, ["-C", "c"])
    assert r.exit_code == 130, r.output
    assert len(calls) == 3
    assert all(c["ssh_args"] == TUNNEL for c in calls)
    assert all(c["host"] == "ubuntu@1.2.3.4" for c in calls)
    assert r.stderr.count("reconnecting in") == 2, r.stderr
    assert "ssh exit 255" in r.stderr
    assert clock.sleeps == [1, 2]   # backs off
    assert "Traceback" not in r.output


def test_single_port_mode_reconnects_too(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch)
    clock = Clock(monkeypatch)
    calls = _ssh(monkeypatch, clock, [255, KeyboardInterrupt])
    r = CliRunner().invoke(cli.forward, ["-C", "c", "-p", "9000"])
    assert r.exit_code == 130, r.output
    assert [c["ssh_args"] for c in calls] == [EXIT_ON_FWD + ["-L", "9000:localhost:9000", "-N"]] * 2


def test_follows_the_configs_new_host(tmp_path, monkeypatch):
    """Bug: a reconnect to the old IP after `up` replaced the instance would never come back."""
    _repo(tmp_path, monkeypatch)
    clock = Clock(monkeypatch)

    def results(n):
        if n == 1:
            _set_state(tmp_path, "ubuntu@5.6.7.8")
            return 255
        return KeyboardInterrupt

    calls = _ssh(monkeypatch, clock, results)
    r = CliRunner().invoke(cli.forward, ["-C", "c"])
    assert r.exit_code == 130, r.output
    assert [c["host"] for c in calls] == ["ubuntu@1.2.3.4", "ubuntu@5.6.7.8"]


def test_explicit_host_is_kept(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch)
    clock = Clock(monkeypatch)

    def results(n):
        if n == 1:
            _set_state(tmp_path, "ubuntu@5.6.7.8")
            return 255
        return KeyboardInterrupt

    monkeypatch.setattr(cloudgpu.local.config, "get_persistent_dir", lambda: "/lambda/nfs/p")
    calls = _ssh(monkeypatch, clock, results)
    r = CliRunner().invoke(cli.forward, ["-H", "ubuntu@9.9.9.9", "-C", "c", "-p", "8188"])
    assert r.exit_code == 130, r.output
    assert [c["host"] for c in calls] == ["ubuntu@9.9.9.9"] * 2


def test_state_without_host_stops_with_exit_1(tmp_path, monkeypatch):
    """Bug: after `down`, a retry loop would spin against an instance that no longer exists."""
    _repo(tmp_path, monkeypatch)
    clock = Clock(monkeypatch)

    def results(n):
        _set_state(tmp_path, None)   # `down` ran while the tunnel was up
        return 255

    calls = _ssh(monkeypatch, clock, results)
    r = CliRunner().invoke(cli.forward, ["-C", "c"])
    assert r.exit_code == 1, r.output
    assert len(calls) == 1
    assert "has no instance any more" in r.stderr


def test_gives_up_after_quick_failures(tmp_path, monkeypatch):
    """Bug: a busy port or a terminated instance must not retry forever."""
    _repo(tmp_path, monkeypatch)
    clock = Clock(monkeypatch, lasts=0.2)
    calls = _ssh(monkeypatch, clock, lambda n: 255)
    r = CliRunner().invoke(cli.forward, ["-C", "c"])
    assert r.exit_code == 1, r.output
    assert len(calls) == tunnel.MAX_QUICK_ATTEMPTS
    assert "Giving up" in r.stderr
    assert f"exited with code 255 {tunnel.MAX_QUICK_ATTEMPTS} times" in r.stderr
    # Waits, capped: well under five minutes even with 10 s connect timeouts on every attempt.
    assert max(clock.sleeps) == tunnel.MAX_DELAY
    assert sum(clock.sleeps) + 10 * tunnel.MAX_QUICK_ATTEMPTS < 300


def test_a_connection_that_lasted_resets_the_count(tmp_path, monkeypatch):
    """A long-lived tunnel that drops now and then never gives up, and retries fast again."""
    _repo(tmp_path, monkeypatch)
    clock = Clock(monkeypatch, lasts=tunnel.QUICK_SECONDS + 1)
    n_drops = tunnel.MAX_QUICK_ATTEMPTS + 3
    calls = _ssh(monkeypatch, clock, lambda n: 255 if n <= n_drops else KeyboardInterrupt)
    r = CliRunner().invoke(cli.forward, ["-C", "c"])
    assert r.exit_code == 130, r.output
    assert len(calls) == n_drops + 1
    assert set(clock.sleeps) == {tunnel.FIRST_DELAY}


def test_ctrl_c_while_waiting_exits_130(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch)
    clock = Clock(monkeypatch)

    def interrupted(_s):
        raise KeyboardInterrupt

    monkeypatch.setattr(tunnel, "_sleep", interrupted)
    calls = _ssh(monkeypatch, clock, [255, 255])
    r = CliRunner().invoke(cli.forward, ["-C", "c"])
    assert r.exit_code == 130, r.output
    assert len(calls) == 1
    assert "Traceback" not in r.output


def test_ctrl_c_during_ssh_exits_130_with_one_attempt(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch)
    clock = Clock(monkeypatch)
    calls = _ssh(monkeypatch, clock, [KeyboardInterrupt])
    r = CliRunner().invoke(cli.forward, ["-C", "c"])
    assert r.exit_code == 130, r.output
    assert len(calls) == 1
    assert "reconnecting" not in r.output


def test_run_is_not_reconnected(tmp_path, monkeypatch):
    """--run must not run its command twice."""
    _repo(tmp_path, monkeypatch)
    clock = Clock(monkeypatch)
    calls = _ssh(monkeypatch, clock, [255, 0])
    r = CliRunner().invoke(cli.forward, ["-C", "c", "--run", "nvidia-smi"])
    assert r.exit_code == 255, r.output
    assert len(calls) == 1
    assert "nvidia-smi" in calls[0]["command"]
    assert "reconnecting" not in r.output


def test_no_reconnect_exits_with_ssh(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch)
    clock = Clock(monkeypatch)
    calls = _ssh(monkeypatch, clock, [255, 0])
    r = CliRunner().invoke(cli.forward, ["-C", "c", "--no-reconnect"])
    assert r.exit_code == 255, r.output
    assert len(calls) == 1
    assert calls[0]["ssh_args"] == TUNNEL


def test_help_says_it_reconnects():
    r = CliRunner().invoke(cli.forward, ["--help"])
    assert "reconnects" in r.output
    assert "--run is not reconnected" in r.output
