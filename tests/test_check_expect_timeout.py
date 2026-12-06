"""`want = { timed_out = true }`: a step that must overrun its timeout and be ended by the runner, promptly.

3-runner-fix: phase3-v6's `up` overran its 60-minute timeout by 93 minutes. phase3-v7 proves the fix with a
step that overruns on purpose; its verdict reads `pass` only when the runner ended it near its limit.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest

from cloudgpu.check import runner
from cloudgpu.check import session as session_mod
from cloudgpu.check.session import SessionError
from tests.test_check_runner import FakeClock


def _load(tmp_path: Path, step_text: str) -> session_mod.Session:
    path = tmp_path / "s.toml"
    path.write_text(f'name = "t"\nconfig = "box"\n[[step]]\nid = "s"\n{step_text}\n')
    return session_mod.load(path)


def _run(tmp_path: Path, step_text: str, clock=None):
    s = _load(tmp_path, step_text)
    transport = runner.LocalBashTransport(tmp_path / "sandbox")
    return runner._once(s.steps[0], s, transport, {}, clock or runner.Clock())


def test_a_step_that_wants_a_timeout_passes_when_the_runner_ends_it_at_the_limit(tmp_path):
    t0 = time.monotonic()
    outcome, _, _ = _run(tmp_path, 'remote = "sleep 600"\ntimeout = "1s"\nwant = { timed_out = true }')
    elapsed = time.monotonic() - t0
    assert outcome.status == "pass", outcome
    assert outcome.reason.startswith("timed out after 1s, as wanted"), outcome.reason
    assert elapsed < 15, f"took {elapsed:.0f}s for a 1s timeout"


def test_a_step_that_wants_a_timeout_fails_when_it_finishes_on_its_own(tmp_path):
    outcome, _, _ = _run(tmp_path, 'remote = "echo done"\ntimeout = "30s"\nwant = { timed_out = true }')
    assert outcome.status == "fail", outcome
    assert outcome.reason == "exited 0 on its own before its 30s timeout; wanted it to time out"


def test_a_step_that_wants_a_timeout_fails_when_it_ran_on_past_the_limit(tmp_path, monkeypatch):
    # The command's own deadline let it run on (as phase3-v6's 153-minute `up` did): a fail, not a pass.
    # Real time (time.monotonic) is what's measured, as the command's timeout is; here it is faked.
    now = [1000.0]
    monkeypatch.setattr(runner.time, "monotonic", lambda: now[0])

    class RunsOn:
        def run(self, script, timeout):
            now[0] += timeout + runner.TIMEOUT_OVERRUN_LIMIT + 30
            raise subprocess.TimeoutExpired(["bash"], timeout, output=b"still going")

    s = _load(tmp_path, 'remote = "sleep 600"\ntimeout = "1m"\nwant = { timed_out = true }')
    outcome, _, output = runner._once(s.steps[0], s, RunsOn(), {}, FakeClock())
    assert outcome.status == "fail", outcome
    assert "as wanted, but only ended 150s after it started" in outcome.reason
    assert output == "still going"


def test_a_normal_step_that_times_out_still_fails(tmp_path):
    outcome, _, _ = _run(tmp_path, 'remote = "sleep 600"\ntimeout = "1s"\nwant = { exit = 0 }')
    assert (outcome.status, outcome.reason) == ("fail", "timed out after 1s")


def test_a_normal_step_that_finishes_still_passes_on_its_want(tmp_path):
    outcome, _, _ = _run(tmp_path, "remote = \"echo hi\"\ntimeout = \"30s\"\nwant = { output = ['^hi$'] }")
    assert (outcome.status, outcome.exit_code) == ("pass", 0), outcome


@pytest.mark.parametrize("step_text, says", [
    ('remote = "sleep 9"\nwant = { timed_out = true, exit = 0 }', "stands alone"),
    ("remote = \"sleep 9\"\nwant = { timed_out = true, output = ['x'] }", "stands alone"),
    ('remote = "sleep 9"\nwant = { timed_out = "yes" }', "must be true or false"),
    ('wait = "1m"\nwant = { timed_out = true }', "for a local or remote step"),
    ('probe = { port = 8188 }\nwant = { timed_out = true }', "for a local or remote step"),
    ('poll = { remote = "true", within = "1m", until = { timed_out = true } }', "not a poll"),
])
def test_timed_out_is_refused_where_it_cannot_mean_anything(tmp_path, step_text, says):
    with pytest.raises(SessionError, match=says):
        _load(tmp_path, step_text)


def test_dry_run_shows_the_step_wants_to_time_out(tmp_path):
    s = _load(tmp_path, 'remote = "sleep 600"\ntimeout = "1m"\nwant = { timed_out = true }')
    lines: list[str] = []
    assert runner.dry_run(s, echo=lambda t="", err=False: lines.append(t)) == 0, lines
    assert any("sleep 600  (wants to time out)" in line for line in lines), lines
    assert lines[-1].endswith("No problems found.")
