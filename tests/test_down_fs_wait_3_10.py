"""3.10: `down --delete-filesystem` waits long enough for Lambda, shows it is waiting, and
says plainly what to do when the wait still runs out. Lambda and the clock are faked."""

from __future__ import annotations

import cloudgpu.local.down_flow
import pytest
from click.testing import CliRunner

from cloudgpu import cli
from cloudgpu.local import configs, lambda_api


class Clock:
    """time.time and time.sleep with nothing really slept."""

    def __init__(self, monkeypatch):
        self.now = 1000.0
        monkeypatch.setattr("time.time", lambda: self.now)
        monkeypatch.setattr("time.monotonic", lambda: self.now)
        monkeypatch.setattr("time.sleep", self.sleep)

    def sleep(self, seconds):
        self.now += seconds


def _setup(tmp_path, monkeypatch, *, gone_after: float | None):
    """An instance that Lambda shows terminated `gone_after` seconds after termination is asked
    (never, with None). Returns (clock, deleted filesystem ids)."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "myconf.toml").write_text(
        'gpu = ["gh200"]\nssh_key = "mini"\nfilesystem = "prof"\n')
    monkeypatch.chdir(tmp_path)
    configs.save_state("myconf", {
        "instance_id": "i-1", "ip": "1.2.3.4", "host": "ubuntu@1.2.3.4",
        "filesystem": "prof", "persistent_dir": "/lambda/nfs/prof",
    })
    clock = Clock(monkeypatch)
    asked = []
    deleted = []

    def get_instance(_):
        if not asked:
            return {"status": "active", "ip": "1.2.3.4"}
        if gone_after is not None and clock.now - asked[0] >= gone_after:
            return {"status": "terminated"}
        return {"status": "terminating"}

    def list_instances():
        # Agrees with get_instance: the instance is listed until it's terminated.
        inst = get_instance(None)
        return [] if inst["status"] == "terminated" else [{"id": "i-1", **inst}]

    monkeypatch.setattr(lambda_api, "get_instance", get_instance)
    monkeypatch.setattr(lambda_api, "list_instances", list_instances)
    monkeypatch.setattr(lambda_api, "terminate_instances", lambda ids: asked.append(clock.now))
    monkeypatch.setattr(lambda_api, "list_filesystems", lambda: [{"name": "prof", "id": "fs-1"}])
    def delete_filesystem(fid):
        # 3.12: the delete is now asked while the instance is terminating, so the fake refuses it
        # the way Lambda does while the instance still mounts the filesystem.
        if get_instance(None)["status"] != "terminated":
            raise lambda_api.LambdaAPIError("Lambda API request failed (HTTP 400): filesystems/filesystem-in-use",
                                            status=400, code="filesystems/filesystem-in-use", retryable=False)
        deleted.append(fid)

    monkeypatch.setattr(lambda_api, "delete_filesystem", delete_filesystem)
    return clock, deleted


def _down():
    return CliRunner().invoke(cli.down, ["--yes", "--delete-filesystem", "-C", "myconf"])


def test_an_instance_gone_after_six_minutes_gets_its_filesystem_deleted(tmp_path, monkeypatch):
    """Catches: giving up at 300s when Lambda takes a little over 5 minutes (session v3)."""
    _, deleted = _setup(tmp_path, monkeypatch, gone_after=6 * 60)
    result = _down()
    assert result.exit_code == 0, result.output
    assert deleted == ["fs-1"]
    assert "Deleted filesystem 'prof'" in result.output


def test_an_instance_that_never_goes_stops_at_the_bound_and_keeps_the_filesystem(tmp_path, monkeypatch):
    """Catches: deleting a filesystem an instance may still mount, waiting forever, or a vague
    message that doesn't say the filesystem is kept and how to finish."""
    clock, deleted = _setup(tmp_path, monkeypatch, gone_after=None)
    start = clock.now
    result = _down()
    assert result.exit_code != 0
    assert deleted == []
    waited = clock.now - start
    assert cloudgpu.local.down_flow.FILESYSTEM_WAIT_SECONDS <= waited <= cloudgpu.local.down_flow.FILESYSTEM_WAIT_SECONDS + 60
    out = " ".join(result.output.split())
    assert "'cloudgpu down -C myconf --delete-filesystem'" in out
    assert "NOT deleted" in out and "still billing" in out
    assert "Filesystem 'prof' was kept" in out


def test_the_bound_is_long_enough_for_what_lambda_was_seen_to_take():
    """Catches: the bound drifting back under the ~5m15s seen in session v3."""
    assert cloudgpu.local.down_flow.FILESYSTEM_WAIT_SECONDS >= 10 * 60


def test_a_long_wait_prints_progress_with_the_elapsed_time(tmp_path, monkeypatch):
    """Catches: a multi-minute wait with no output, which looks hung."""
    _, deleted = _setup(tmp_path, monkeypatch, gone_after=6 * 60)
    result = _down()
    assert result.exit_code == 0, result.output
    # 3.12: the line now names the filesystem and says what Lambda reported, not "for instance".
    lines = ["Still waiting" + p for p in " ".join(result.output.split()).split("Still waiting")[1:]]
    assert len(lines) >= 4, result.output
    assert "60s so far" in lines[0] and "120s so far" in lines[1]
