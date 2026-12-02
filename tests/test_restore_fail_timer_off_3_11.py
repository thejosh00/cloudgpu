"""Item 3.11: a failed restore leaves the sync timer off and says what is true.

In the person's Phase 3 session v3, step 9, `up` on a running instance installed a new remote and a
broken key, the restore failed, and the timer was started again, now pointed at a remote this
filesystem was never restored from, while `up` said "the sync timer was not started".

No sudo, systemd, rclone or real instance: the remote side uses the 3.3 recorder (RestoreBox), and
`up` runs against the fake Lambda with the restore call faked (tests/test_up_restore_3_3.py).
"""

from __future__ import annotations

import subprocess

import pytest

from cloudgpu.remote import datasync
from cloudgpu.remote import datasync_setup as ds
from tests.fake_lambda import FakeLambda
from tests.test_datasync_restore_setup_3_3 import REMOTE, RestoreBox
from tests.test_datasync_up_3_2 import _assert_stopped_still_billing, _rclone_conf
from tests.test_up_restore_3_3 import FAILED, _flat, _up

TIMER, SERVICE = f"{ds.UNIT_NAME}.timer", f"{ds.UNIT_NAME}.service"
# What the instance says after a failed restore when the timer had been running.
WAS_RUNNING = ("The sync timer was running; it was stopped and is left off, so nothing uploads "
               "until a restore from this remote succeeds.")


@pytest.fixture
def box(tmp_path, monkeypatch):
    return RestoreBox(tmp_path, monkeypatch)


def _starts(box):
    return [c for c in box.systemctl() if c[1] in ("start", "restart", "try-restart", "enable")]


# (a)
def test_a_running_timer_is_left_stopped_after_a_failed_restore(box):
    """Catches: the timer started again after the restore failed (the v3 step 9 bug)."""
    box.timer_active = True
    box.run_code = 1
    with pytest.raises(ds.SetupError) as e:
        ds.restore(str(box.fs))
    assert box.during_run == ["stopped"]
    assert not box.timer_active
    stop = box.index("systemctl", "stop", TIMER)
    assert not [c for c in box.calls[stop:] if c[:2] == ["systemctl", "start"]], box.calls
    assert ["systemctl", "stop", SERVICE] in box.calls[box.index("systemd-run"):]
    assert str(e.value).endswith(WAS_RUNNING)  # the sentence `up` relays, test (d)
    assert datasync.read_restore_record(str(box.fs)) is None


# (b)
def test_a_timer_that_was_off_stays_off_after_a_failed_restore(box):
    """Catches: a failed restore starting a timer that was not running before it."""
    box.run_code = 1
    with pytest.raises(ds.SetupError) as e:
        ds.restore(str(box.fs))
    assert not box.timer_active and _starts(box) == []
    assert "is off and stays off" in str(e.value) and "was running" not in str(e.value)


# (c)
def test_a_restore_that_succeeds_puts_a_running_timer_back(box):
    """Catches: the fix leaving the timer off after a good restore too."""
    box.timer_active = True
    ds.restore(str(box.fs))
    assert box.timer_active
    assert box.index("systemctl", "start", TIMER) > box.index("systemd-run")


def test_an_already_restored_filesystem_still_changes_nothing(box):
    """Catches: the fix touching the timer when there was nothing to restore."""
    ds.restore(str(box.fs))
    box.calls.clear()
    box.timer_active = True
    ds.restore(str(box.fs))
    assert box.calls == [] and box.timer_active


def test_a_record_that_cannot_be_written_leaves_the_timer_off(box, monkeypatch):
    """Catches: a restore that copied but was not recorded starting the timer (nothing says the
    filesystem came from this remote, so the next up restores again)."""
    box.timer_active = True

    def broken(*_a, **_k):
        raise OSError("disk full")
    monkeypatch.setattr(datasync, "write_restore_record", broken)
    with pytest.raises(ds.SetupError, match="could not record it"):
        ds.restore(str(box.fs))
    assert not box.timer_active and not [c for c in _starts(box) if c[-1] == TIMER]


def test_an_unreadable_record_leaves_a_running_timer_off(box):
    """Catches: a failure before the restore run leaving the new remote's timer running."""
    box.timer_active = True
    (box.fs / "cloudgpu").mkdir()
    (box.fs / "cloudgpu" / "state.json").write_text("{ not json")
    with pytest.raises(ds.SetupError, match="it was stopped and is left off"):
        ds.restore(str(box.fs))
    assert not box.timer_active and box.restore_runs() == []


def test_a_timed_out_restore_leaves_the_timer_off_and_says_so(box, monkeypatch, capsys):
    """Catches: a failure that is not a SetupError (the run timing out) bypassing the fix."""
    box.timer_active = True
    real = box.run

    def run(cmd, **kwargs):
        if list(cmd[1:2]) == ["systemd-run"]:
            raise subprocess.TimeoutExpired(cmd, 1)
        return real(cmd, **kwargs)
    monkeypatch.setattr(ds.subprocess, "run", run)
    assert ds.main("restore", str(box.fs)) == 1
    assert not box.timer_active
    assert "it was stopped and is left off" in capsys.readouterr().err


# (d)
def test_up_on_a_running_instance_says_the_timer_is_off_when_the_restore_fails(tmp_path):
    """Catches: `up` saying "the sync timer was not started" when it had been running, and
    suggesting the apps were stopped when they were left running."""
    _rclone_conf(tmp_path)
    said = FAILED.rstrip("\n") + " " + WAS_RUNNING + "\n"
    with FakeLambda() as fake:
        result = _up(fake, tmp_path, "reused", stderr=said, exit_code=1)
    _assert_stopped_still_billing(result, f"Could not restore from {REMOTE}")
    out = _flat(result)
    assert result.returncode == 1, result.output
    assert "The sync timer was running; it was stopped and is left off" in out, result.output
    assert "Sync is not running for this instance" in out, result.output
    assert "'cloudgpu up -C box' with a working bucket key restores and starts it" in out, result.output
    assert "App services were left as they were" in out, result.output
    assert "sync timer was not started" not in out and "No service was started" not in out, result.output
