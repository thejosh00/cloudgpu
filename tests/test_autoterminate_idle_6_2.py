"""Item 6.2: the billing guard terminates after ``idle_terminate_minutes`` with no activity,
while ``auto_terminate_hours`` stays a hard ceiling. ``read_activity`` and time are faked;
the guard is armed through ``arm()`` into a temp /etc so the idle state starts as on an
instance."""

from __future__ import annotations

import cloudgpu.local.ssh
import cloudgpu.local.sync
import cloudgpu.local.provisioning
import json
import os

import pytest

from cloudgpu import cli
from cloudgpu.local import config, configs, ssh
from cloudgpu.remote import __main__ as remote_main
from cloudgpu.remote import autoterminate as at
from tests.test_autoterminate_final_3_5 import START, Guard

WINDOW = 30            # idle_terminate_minutes in these tests
HOURS = 8.0            # auto_terminate_hours
STEP = 5 * 60          # the timer's interval


class IdleGuard(Guard):
    """A Guard armed through ``arm()`` with an idle window, and a scripted activity reading."""

    def __init__(self, tmp_path, monkeypatch, *, idle=WINDOW, hours=HOURS, installed=True):
        super().__init__(tmp_path, monkeypatch, installed=installed, deadline=START + 10 ** 6)
        etc = self.paths["CONF_PATH"].parent
        self.paths["IDLE_STATE_PATH"] = etc / "autoterminate-idle.json"
        monkeypatch.setattr(at, "IDLE_STATE_PATH", str(self.paths["IDLE_STATE_PATH"]),
                            raising=False)
        monkeypatch.setattr(at, "_sudo", lambda *cmd: None)
        monkeypatch.setattr(at, "_sudo_install", self._install)
        self.reading = at.Reading(at.IDLE, "faked idle")
        self.readings: list[str] = []
        self.fired: list[float] = []   # when each check that requested termination began
        monkeypatch.setattr(at, "read_activity", self._read)
        key = tmp_path / "k.env"
        key.write_text("LAMBDA_API_KEY=x\n")
        if idle is None:
            at.arm(hours, "i-abc", str(key), str(self.persistent))
        else:
            at.arm(hours, "i-abc", str(key), str(self.persistent), idle_minutes=idle)
        self.deadline = START + int(hours * 3600)

    def _install(self, content, dest, mode):
        known = {str(p): p for p in self.paths.values()}
        target = known.get(dest)
        if target is None:      # the self-copy and the units: not needed here
            return
        target.write_text(content)
        os.chmod(target, int(mode, 8))

    def _read(self, conf):
        self.readings.append(self.reading.state)
        return self.reading

    def run_for(self, seconds, state):
        """Checks every STEP for ``seconds`` with the given reading; returns the exit codes."""
        self.reading = at.Reading(state, f"faked {state}")
        codes = []
        end = self.clock.now + seconds
        while self.clock.now + STEP <= end:
            self.clock.now += STEP
            began, before = self.clock.now, len(self.terminated_at())
            codes.append(at.check())
            if len(self.terminated_at()) > before:
                self.fired.append(began)
                break
        return codes


@pytest.fixture
def idle_guard(tmp_path, monkeypatch):
    return IdleGuard(tmp_path, monkeypatch)


# --- the idle rule ------------------------------------------------------------------


def test_idle_past_the_window_terminates_after_the_final_sync(idle_guard, capsys):
    # Catches: the activity reading still only logged, or idle termination skipping the sync.
    g = idle_guard
    g.run_for(WINDOW * 60, at.IDLE)
    assert g.fired == [START + WINDOW * 60]
    assert g.terminated_at()[0] < g.deadline
    names = [n for n, _ in g.events]
    assert names.index("start-sync") < names.index("terminate")
    assert len(g.guard_log()) == 1
    assert "idle for 30 minutes" in g.guard_log()[0]
    assert "final sync synced at" in g.guard_log()[0]
    assert "idle for 30 minutes" in capsys.readouterr().err


def test_idle_for_less_than_the_window_does_not_terminate(idle_guard):
    # Catches: an off-by-one-check window, or idleness counted from the first idle reading.
    g = idle_guard
    codes = g.run_for(WINDOW * 60 - STEP, at.IDLE)
    assert codes and all(c == 0 for c in codes)
    assert g.events == [] and g.calls == []


def test_an_active_reading_restarts_the_window(idle_guard):
    # Catches: a job that ran past the window being killed when it goes quiet for a moment.
    g = idle_guard
    g.run_for(WINDOW * 60 * 3, at.ACTIVE)         # a job running well past the window
    assert g.events == []
    active_until = g.clock.now
    g.run_for(WINDOW * 60 - STEP, at.IDLE)
    assert g.events == []
    g.run_for(STEP, at.IDLE)
    assert g.fired == [active_until + WINDOW * 60]


def test_constant_activity_still_terminates_at_the_ceiling(idle_guard):
    # Catches: activity removing the hard ceiling.
    g = idle_guard
    g.run_for(HOURS * 3600, at.ACTIVE)
    assert g.fired == [g.deadline]
    assert "ceiling" in g.guard_log()[0]


def test_constant_unknown_waits_for_the_ceiling_and_terminates_at_it(idle_guard):
    # Catches: an unreadable instance treated as idle (a broken check killing a job early).
    g = idle_guard
    g.run_for(HOURS * 3600 - STEP, at.UNKNOWN)
    assert g.events == []
    g.run_for(STEP, at.UNKNOWN)
    assert g.fired == [g.deadline]


def test_unknown_in_an_idle_stretch_neither_terminates_nor_resets_the_clock(idle_guard):
    # Catches: unknown counted as idle (terminating while it reads unknown) or as active
    # (an instance that is idle around a flaky read never terminating).
    g = idle_guard
    g.run_for(10 * 60, at.IDLE)
    g.run_for(WINDOW * 60, at.UNKNOWN)            # past the window, but can't tell
    assert g.events == []
    g.run_for(STEP, at.IDLE)                      # idle again, nothing active since arming
    assert g.fired == [START + 10 * 60 + WINDOW * 60 + STEP]


def test_a_fresh_arm_gets_a_full_window(idle_guard, tmp_path):
    # Catches: a re-arm (another 'up') keeping the old idle clock and terminating at once.
    g = idle_guard
    g.run_for(WINDOW * 60 - STEP, at.IDLE)
    key = tmp_path / "k2.env"
    key.write_text("LAMBDA_API_KEY=x\n")
    at.arm(HOURS, "i-abc", str(key), str(g.persistent), idle_minutes=WINDOW)
    rearmed = g.clock.now
    g.run_for(WINDOW * 60 - STEP, at.IDLE)
    assert g.events == []
    g.run_for(STEP, at.IDLE)
    assert g.fired == [rearmed + WINDOW * 60]


# --- disabled: exactly as before ------------------------------------------------------


@pytest.mark.parametrize("idle", [0, None], ids=["zero", "absent"])
def test_disabled_idle_only_terminates_at_the_ceiling(tmp_path, monkeypatch, idle):
    # Catches: idle termination switched on by default or by 0.
    g = IdleGuard(tmp_path, monkeypatch, idle=idle)
    g.run_for(HOURS * 3600 - STEP, at.IDLE)
    assert g.events == []
    assert not g.paths["IDLE_STATE_PATH"].exists()
    g.run_for(STEP, at.IDLE)
    assert g.fired == [g.deadline]


def test_a_conf_from_before_this_change_behaves_as_before(tmp_path, monkeypatch):
    # Catches: a KeyError, or idle state written, for a conf armed without the key.
    g = IdleGuard(tmp_path, monkeypatch)
    conf = json.loads(g.paths["CONF_PATH"].read_text())
    del conf["idle_terminate_minutes"]
    g.paths["CONF_PATH"].write_text(json.dumps(conf))
    g.paths["IDLE_STATE_PATH"].unlink()
    g.run_for(HOURS * 3600 - STEP, at.IDLE)
    assert g.events == [] and not g.paths["IDLE_STATE_PATH"].exists()
    g.run_for(STEP, at.IDLE)
    assert g.fired == [g.deadline]


# --- the idle state file --------------------------------------------------------------


def test_arm_starts_the_clock_in_root_only_state(idle_guard):
    # Catches: idle state left world-readable, or not started at arming.
    path = idle_guard.paths["IDLE_STATE_PATH"]
    assert os.stat(path).st_mode & 0o077 == 0
    assert json.loads(path.read_text())["last_active"] == START
    assert json.loads(idle_guard.paths["CONF_PATH"].read_text())["idle_terminate_minutes"] == WINDOW


@pytest.mark.parametrize("damage", ["missing", "corrupt", "wrong-shape", "other-arming"])
def test_a_missing_or_bad_idle_state_never_terminates_for_idleness(idle_guard, damage):
    # Catches: a lost or unreadable clock read as "idle since forever".
    g = idle_guard
    g.run_for(WINDOW * 60 - STEP, at.IDLE)
    path = g.paths["IDLE_STATE_PATH"]
    if damage == "missing":
        path.unlink()
    elif damage == "corrupt":
        path.write_text("{not json")
    elif damage == "wrong-shape":
        path.write_text(json.dumps(["last_active", 0]))
    else:
        path.write_text(json.dumps({"deadline_epoch": 1, "last_active": 0}))
    g.run_for(STEP, at.IDLE)                      # would have been the end of the window
    assert g.events == []
    g.run_for(WINDOW * 60 - STEP, at.IDLE)        # the clock started again at that run
    assert g.events == []
    g.run_for(STEP, at.IDLE)
    assert len(g.terminated_at()) == 1


def test_an_unreadable_idle_state_leaves_the_ceiling(idle_guard):
    # Catches: a broken idle clock taking the ceiling down with it.
    g = idle_guard
    g.paths["IDLE_STATE_PATH"].unlink()
    g.paths["IDLE_STATE_PATH"].mkdir()            # can be neither read nor written
    g.run_for(HOURS * 3600 - STEP, at.IDLE)
    assert g.events == []
    g.run_for(STEP, at.IDLE)
    assert g.fired == [g.deadline]


def test_disarm_removes_the_idle_state(tmp_path, monkeypatch):
    conf = tmp_path / "autoterminate.json"
    conf.write_text("{}")
    monkeypatch.setattr(at, "CONF_PATH", str(conf))
    sudo = []
    monkeypatch.setattr(at, "_sudo", lambda *cmd: sudo.append(list(cmd)))
    monkeypatch.setattr(at.subprocess, "run", lambda cmd, **k: None)
    at.disarm()
    assert at.IDLE_STATE_PATH in next(c for c in sudo if c[:2] == ["rm", "-f"])


# --- the retried request ---------------------------------------------------------------


def test_a_retried_request_after_an_idle_termination_does_not_sync_again(idle_guard):
    # Catches: the attempt record keyed only to a passed deadline, so every retry before
    # the deadline syncs again (or a retry that reads active again leaves the instance up
    # with its sync stopped).
    g = idle_guard
    g.terminate_fails = True
    g.run_for(WINDOW * 60, at.IDLE)
    first = len(g.sync_calls())
    assert first > 0 and len(g.terminated_at()) == 1
    record = json.loads(g.paths["FINAL_RECORD_PATH"].read_text())
    assert "idle" in record["rule"]
    g.reading = at.Reading(at.ACTIVE, "someone came back")
    g.clock.now += STEP
    assert at.check() == 1
    assert len(g.sync_calls()) == first
    assert len(g.terminated_at()) == 2
    assert len(g.guard_log()) == 1


# --- arming from the laptop ---------------------------------------------------------------


@pytest.mark.parametrize("extra, expected", [(["--idle-minutes", "45"], 45.0), ([], 0)],
                         ids=["given", "default-off"])
def test_the_remote_tool_passes_the_idle_window(tmp_path, monkeypatch, extra, expected):
    # Catches: the window dropped between the laptop and the root-only conf.
    seen = {}
    monkeypatch.setattr(at, "arm", lambda *a, **k: seen.update(args=a, kwargs=k))
    monkeypatch.setattr("sys.argv", ["cloudgpu-remote", "--persistent-dir", str(tmp_path),
                                     "autoterminate", "--hours", "2", "--instance-id", "i-abc",
                                     "--key-file", "k.env", *extra])
    remote_main.main()
    assert seen["args"] == (2.0, "i-abc", "k.env", str(tmp_path))
    assert seen["kwargs"] == {"idle_minutes": expected}


def _capture_remote(monkeypatch):
    monkeypatch.setenv("LAMBDA_API_KEY", "secret_abc")
    monkeypatch.setattr(cloudgpu.local.sync, "copy_file", lambda *a, **k: None)
    captured = {}
    monkeypatch.setattr(cloudgpu.local.ssh, "ssh_run",
                        lambda host, command, **k: captured.update(command=command)
                        or ssh.SSHResult(0, "", ""))
    return captured


def test_up_passes_the_idle_window_when_arming(monkeypatch):
    captured = _capture_remote(monkeypatch)
    cloudgpu.local.provisioning._configure_auto_terminate({"auto_terminate_hours": 8, "idle_terminate_minutes": 45},
                                  "ubuntu@h", "i-123", "/lambda/nfs/p")
    assert "--idle-minutes 45" in captured["command"]


@pytest.mark.parametrize("idle", [0, None], ids=["zero", "absent"])
def test_up_without_an_idle_window_arms_it_off(monkeypatch, idle):
    captured = _capture_remote(monkeypatch)
    cfg = {"auto_terminate_hours": 8}
    if idle is not None:
        cfg["idle_terminate_minutes"] = idle
    cloudgpu.local.provisioning._configure_auto_terminate(cfg, "ubuntu@h", "i-123", "/lambda/nfs/p")
    assert "--hours 8" in captured["command"]
    assert "--idle-minutes" not in captured["command"]


# --- the config ---------------------------------------------------------------------------


def _write(tmp_path, monkeypatch, extra):
    (tmp_path / "configs").mkdir(exist_ok=True)
    (tmp_path / "configs" / "c.toml").write_text(f'gpu = ["gh200"]\nssh_key = "mini"\n{extra}')
    monkeypatch.chdir(tmp_path)


def test_config_loads_the_idle_window_with_a_ceiling(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch, "auto_terminate_hours = 8\nidle_terminate_minutes = 30\n")
    assert configs.load_config("c")["idle_terminate_minutes"] == 30.0


def test_config_defaults_the_idle_window_off(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch, "")
    assert configs.load_config("c")["idle_terminate_minutes"] == 0.0


def test_config_rejects_an_idle_window_without_a_ceiling(tmp_path, monkeypatch):
    # Catches: idle termination taking the place of the cap the plan says always applies.
    _write(tmp_path, monkeypatch, "idle_terminate_minutes = 30\n")
    with pytest.raises(config.ConfigError, match="auto_terminate_hours"):
        configs.load_config("c")


def test_config_rejects_a_non_number_idle_window(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch, 'auto_terminate_hours = 8\nidle_terminate_minutes = "soon"\n')
    with pytest.raises(config.ConfigError, match="idle_terminate_minutes"):
        configs.load_config("c")


def test_the_config_template_lists_the_idle_window():
    text = configs._toml_template("c", filesystem=None, gpu=["gh200"], ssh_key="mini")
    assert "# idle_terminate_minutes" in text
