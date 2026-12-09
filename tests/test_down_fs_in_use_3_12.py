"""3.12: `down --delete-filesystem` asks Lambda to delete the filesystem as soon as the instance
is going, and keeps asking while Lambda says it is still in use, within the same 15-minute bound.
Lambda, liveness and the clock are faked: no network, nothing really slept."""

from __future__ import annotations

import cloudgpu.local.down_flow
from click.testing import CliRunner

from cloudgpu import cli
from cloudgpu.local import configs, lambda_api

MIN = 60


class Clock:
    def __init__(self, monkeypatch):
        self.now = 1000.0
        monkeypatch.setattr("time.time", lambda: self.now)
        monkeypatch.setattr("time.monotonic", lambda: self.now)
        monkeypatch.setattr("time.sleep", self.sleep)

    def sleep(self, seconds):
        self.now += seconds


def in_use():
    return lambda_api.LambdaAPIError(
        "Lambda API request failed (HTTP 400): filesystems/filesystem-in-use - "
        "The file system is in use and cannot be deleted.",
        status=400, code="filesystems/filesystem-in-use", retryable=False)


class Lambda:
    """An instance that goes `terminating` when asked and stays so for `terminating_for` seconds
    (then terminated), and a filesystem delete that `refuse(elapsed)` may refuse."""

    def __init__(self, tmp_path, monkeypatch, *, terminating_for=20 * MIN, refuse=None, status_after=None):
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs" / "myconf.toml").write_text(
            'gpu = ["gh200"]\nssh_key = "mini"\nfilesystem = "prof"\n')
        monkeypatch.chdir(tmp_path)
        configs.save_state("myconf", {
            "instance_id": "i-1", "ip": "1.2.3.4", "host": "ubuntu@1.2.3.4",
            "filesystem": "prof", "persistent_dir": "/lambda/nfs/prof",
        })
        self.clock = Clock(monkeypatch)
        self.asked: float | None = None
        self.deleted: list[str] = []
        self.delete_calls: list[tuple[float, str]] = []  # (seconds after terminate, instance status then)
        self.terminating_for = terminating_for
        self.refuse = refuse or (lambda elapsed: None)
        self.status_after = status_after  # overrides what the instance shows once asked

        monkeypatch.setattr(lambda_api, "get_instance", self.get_instance)
        monkeypatch.setattr(lambda_api, "list_instances", self.list_instances)
        monkeypatch.setattr(lambda_api, "terminate_instances", self.terminate)
        monkeypatch.setattr(lambda_api, "list_filesystems", lambda: [{"name": "prof", "id": "fs-1"}])
        monkeypatch.setattr(lambda_api, "delete_filesystem", self.delete_filesystem)

    def status(self):
        if self.asked is None:
            return "active"
        if self.status_after:
            return self.status_after
        if self.clock.now - self.asked >= self.terminating_for:
            return "terminated"
        return "terminating"

    def get_instance(self, _):
        return {"id": "i-1", "status": self.status(), "ip": "1.2.3.4"}

    def list_instances(self):
        """Agrees with get_instance: lists the instance until it's terminated."""
        status = self.status()
        return [] if status == "terminated" else [{"id": "i-1", "status": status, "ip": "1.2.3.4"}]

    def terminate(self, ids):
        self.asked = self.clock.now

    def delete_filesystem(self, fid):
        elapsed = self.clock.now - (self.asked if self.asked is not None else self.clock.now)
        self.delete_calls.append((elapsed, self.status()))
        error = self.refuse(elapsed)
        if error:
            raise error
        self.deleted.append(fid)


def _down():
    return CliRunner().invoke(cli.down, ["--yes", "--delete-filesystem", "-C", "myconf"])


def _flat(result):
    return " ".join(result.output.split())


def test_a_delete_lambda_accepts_while_terminating_happens_then(tmp_path, monkeypatch):
    """(a) Catches: waiting for the instance to be listed gone before asking, which gave up at 15
    minutes in session v4 although Lambda accepts the delete after about 5."""
    fake = Lambda(tmp_path, monkeypatch, terminating_for=20 * MIN,
                  refuse=lambda t: in_use() if t < 5 * MIN else None)
    result = _down()
    assert result.exit_code == 0, result.output
    assert fake.deleted == ["fs-1"]
    assert "Deleted filesystem 'prof'" in result.output
    accepted_at, status_then = fake.delete_calls[-1]
    assert 5 * MIN <= accepted_at <= 6 * MIN, fake.delete_calls
    assert status_then == "terminating"


def test_in_use_for_the_whole_bound_keeps_the_filesystem_and_says_why(tmp_path, monkeypatch):
    """(b) Catches: waiting forever, a vague give-up message, or progress lines that don't say what
    Lambda reported about the instance and the delete."""
    fake = Lambda(tmp_path, monkeypatch, terminating_for=10 ** 6, refuse=lambda t: in_use())
    start = fake.clock.now
    result = _down()
    assert result.exit_code == 1, result.output
    assert fake.deleted == []
    assert cloudgpu.local.down_flow.FILESYSTEM_WAIT_SECONDS <= fake.clock.now - start <= cloudgpu.local.down_flow.FILESYSTEM_WAIT_SECONDS + MIN
    out = _flat(result)
    assert "Filesystem 'prof' was kept: it was NOT deleted and is still billing" in out
    assert "'cloudgpu down -C myconf --delete-filesystem'" in out
    progress = ["Still waiting" + p for p in out.split("Still waiting")[1:]]
    assert len(progress) >= 10, result.output
    assert all("filesystem 'prof'" in p for p in progress)
    assert "60s so far" in progress[0]
    assert "instance i-1 is terminating" in progress[0]
    assert "Lambda refused the delete" in progress[0] and "filesystem-in-use" in progress[0]


def test_a_refusal_that_is_not_in_use_stops_at_once(tmp_path, monkeypatch):
    """(c) Catches: retrying for 15 minutes on a refusal asking again can't fix, or hiding what
    Lambda said."""
    forbidden = lambda_api.LambdaAPIError(
        "Lambda API request failed (HTTP 403): global/forbidden - Not allowed.",
        status=403, code="global/forbidden", retryable=False)
    fake = Lambda(tmp_path, monkeypatch, refuse=lambda t: forbidden)
    result = _down()
    assert result.exit_code == 1, result.output
    assert len(fake.delete_calls) == 1
    assert fake.clock.now - fake.asked < 2 * MIN
    out = _flat(result)
    assert "global/forbidden - Not allowed." in out
    assert "NOT deleted" in out and "'cloudgpu down -C myconf --delete-filesystem'" in out


def test_not_found_stops_at_once(tmp_path, monkeypatch):
    """(c) Catches: a filesystem Lambda doesn't have being retried as if it were busy."""
    missing = lambda_api.LambdaAPIError(
        "Lambda API request failed (HTTP 404): global/object-does-not-exist - Not found.",
        status=404, code="global/object-does-not-exist")
    fake = Lambda(tmp_path, monkeypatch, refuse=lambda t: missing)
    result = _down()
    assert result.exit_code == 1, result.output
    assert len(fake.delete_calls) == 1
    assert "global/object-does-not-exist" in _flat(result)


def test_a_server_error_is_asked_again(tmp_path, monkeypatch):
    """Catches: a passing 503 ending the wait as if it were a final refusal."""
    unavailable = lambda_api.LambdaAPIError("Lambda API request failed (HTTP 503)", status=503)
    fake = Lambda(tmp_path, monkeypatch, refuse=lambda t: unavailable if t < 2 * MIN else None)
    result = _down()
    assert result.exit_code == 0, result.output
    assert fake.deleted == ["fs-1"]


def test_an_instance_never_seen_going_gets_no_delete(tmp_path, monkeypatch):
    """(d) Catches: asking to delete a filesystem while its instance still shows running."""
    fake = Lambda(tmp_path, monkeypatch, status_after="active")
    result = _down()
    assert result.exit_code == 1, result.output
    assert fake.delete_calls == []
    assert fake.deleted == []
    assert "still listed as running" in _flat(result)


def test_an_instance_that_shows_running_again_gets_no_delete_until_it_goes(tmp_path, monkeypatch):
    """(d) Catches: the delete loop asking while a read shows the instance running."""
    fake = Lambda(tmp_path, monkeypatch, refuse=lambda t: in_use())
    shown = iter(["terminating"] + ["active"] * 1000)
    monkeypatch.setattr(fake, "status", lambda: "active" if fake.asked is None else next(shown))
    seen = {"status": "active"}  # one status per read: the listing shows what the per-id read just did

    def get_instance(_):
        seen["status"] = fake.status()
        return {"id": "i-1", "status": seen["status"], "ip": "1.2.3.4"}

    monkeypatch.setattr(lambda_api, "get_instance", get_instance)
    monkeypatch.setattr(lambda_api, "list_instances",
                        lambda: [{"id": "i-1", "status": seen["status"], "ip": "1.2.3.4"}])
    result = _down()
    assert result.exit_code == 1, result.output
    assert fake.delete_calls == []
    assert "instance i-1 is active" in _flat(result)


def test_plain_down_asks_no_delete(tmp_path, monkeypatch):
    """Catches: the delete loop running without --delete-filesystem."""
    fake = Lambda(tmp_path, monkeypatch)
    result = CliRunner().invoke(cli.down, ["--yes", "-C", "myconf"])
    assert result.exit_code == 0, result.output
    assert fake.delete_calls == []
