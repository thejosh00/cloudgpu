"""`cloudgpu check` (gpu-check-runner M1), end to end against the fake Lambda.

Remote steps run through the test-only transport (CLOUDGPU_TEST_CHECK_TRANSPORT=local-bash):
local bash in a sandbox dir, so `want` matching, transcripts and teardown are tested for real.
"""

from __future__ import annotations

import cloudgpu.local.provisioning
import json
import re
from pathlib import Path

import pytest

from cloudgpu.check import session as session_mod
from cloudgpu.check.session import SessionError
from tests.fake_lambda import FakeLambda, run_cloudgpu

LOCAL_BASH = {"CLOUDGPU_TEST_CHECK_TRANSPORT": "local-bash"}
DUMMY_KEY = "dummy-key-not-real-0123456789"

SESSION = '''
name = "t"
config = "box"

[[step]]
id = "up"
local = ["up"]
want = { exit = 0 }
stop_on_fail = true
timeout = "2m"

[[step]]
id = "echo"
remote = "echo hello from $WHO"
want = { exit = 0, output = ['^hello from tester$'], absent = ['Traceback'] }

[[step]]
id = "wrong"
remote = "echo nope"
want = { output = ['^yes$'] }

[[step]]
id = "eyes"
manual = "Look at the ComfyUI page"

[vars]
WHO = "tester"
'''


def _write(tmp_path: Path, text: str, name="s.toml") -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def _check(fake, tmp_path, text, *extra, shim_env=None, **kw):
    _write(tmp_path, text)
    env = {**LOCAL_BASH, **(shim_env or {})}
    return run_cloudgpu(fake, tmp_path, ["check", "s.toml", "--out", "out", *extra], shim_env=env,
                        api_key=kw.pop("api_key", DUMMY_KEY), **kw)


def _verdict(tmp_path) -> dict:
    return json.loads((tmp_path / "out" / "verdict.json").read_text())


def _statuses(tmp_path) -> dict:
    return {s["id"]: s["status"] for s in _verdict(tmp_path)["steps"]}


# --- end to end ------------------------------------------------------------------------------


def test_session_runs_end_to_end_with_pass_fail_and_manual_entries(tmp_path):
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, SESSION)
        alive = fake.alive()

    assert result.returncode == 1, result.output  # one step failed
    assert alive == []
    assert _statuses(tmp_path) == {"up": "pass", "echo": "pass", "wrong": "fail", "eyes": "manual"}
    v = _verdict(tmp_path)
    assert v["teardown"]["ok"] is True
    assert v["instance_id"] == "fake-instance-1"
    assert v["instance_type"] == "gpu_1x_a10"
    assert len(v["session_sha256"]) == 64
    transcripts = sorted(p.name for p in (tmp_path / "out" / "transcripts").iterdir())
    assert transcripts == ["01-up.txt", "02-echo.txt", "03-wrong.txt", "teardown.txt"]
    assert "hello from tester" in (tmp_path / "out" / "transcripts" / "02-echo.txt").read_text()
    assert "output didn't match '^yes$'" in result.output  # the table


def test_all_steps_passing_exits_0(tmp_path):
    text = 'name = "t"\nconfig = "box"\n[[step]]\nid = "a"\nremote = "true"\n'
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, text)
    assert result.returncode == 0, result.output
    assert _statuses(tmp_path) == {"a": "pass"}


def test_want_exit_nonzero(tmp_path):
    text = 'name = "t"\nconfig = "box"\n[[step]]\nid = "a"\nremote = "exit 3"\nwant = { exit = "nonzero" }\n'
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, text)
    assert result.returncode == 0, result.output


def test_step_timeout_fails_the_step(tmp_path):
    text = 'name = "t"\nconfig = "box"\n[[step]]\nid = "slow"\nremote = "sleep 20"\ntimeout = "1s"\n'
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, text)
    assert result.returncode == 1
    assert _verdict(tmp_path)["steps"][0]["reason"] == "timed out after 1s"


# --- teardown always -------------------------------------------------------------------------


def test_teardown_runs_after_a_failed_step(tmp_path):
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, SESSION)
        assert fake.alive() == []
    assert _verdict(tmp_path)["teardown"]["ok"] is True, result.output


def test_teardown_runs_when_stop_on_fail_stops_the_run(tmp_path):
    text = SESSION.replace('id = "echo"', 'id = "echo"\nstop_on_fail = true').replace(
        "hello from $WHO", "hello from nobody")
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, text)
        assert fake.alive() == []
    assert result.returncode == 1
    assert _statuses(tmp_path) == {"up": "pass", "echo": "fail", "wrong": "not-run", "eyes": "not-run"}


def test_teardown_runs_on_sigint_mid_step(tmp_path):
    text = SESSION.replace('remote = "echo hello from $WHO"', 'remote = "touch started; sleep 30"')
    started = tmp_path / "out" / "remote-sandbox" / "started"
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, text, interrupt_when=started.exists)
        assert fake.alive() == []
    assert result.returncode == 130, result.output
    v = _verdict(tmp_path)
    assert v["interrupted"] is True
    assert _statuses(tmp_path)["echo"] == "fail"
    assert _statuses(tmp_path)["wrong"] == "not-run"


def test_teardown_runs_when_the_runner_raises(tmp_path):
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, SESSION, shim_env={"CLOUDGPU_TEST_CHECK_RAISE_AFTER": "up"})
        assert fake.alive() == []
    assert result.returncode == 1
    assert "RuntimeError" in _verdict(tmp_path)["runner_error"]


def test_failed_teardown_exits_nonzero_naming_what_may_still_bill(tmp_path):
    with FakeLambda(terminate_takes=False) as fake:
        result = _check(fake, tmp_path, SESSION, pace=1000, timeout=120)
        assert fake.alive() == ["fake-instance-1"]
    assert result.returncode == 3, result.output
    assert "TEARDOWN FAILED" in result.output
    assert "fake-instance-1" in result.output
    assert _verdict(tmp_path)["teardown"]["ok"] is False


# --- refusal at parse time -------------------------------------------------------------------


@pytest.mark.parametrize("argv", [["lambda", "terminate", "x"], ["down"], ["setup"], ["ssh"],
                                  ["lambda", "launch"], ["init"]])
def test_local_step_outside_the_allowlist_is_refused_before_anything_launches(tmp_path, argv):
    text = f'name = "t"\nconfig = "box"\n[[step]]\nid = "up"\nlocal = ["up"]\n[[step]]\nid = "x"\nlocal = {json.dumps(argv)}\n'
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, text)
        assert fake.launches == []
    assert result.returncode == 2
    assert "Refused" in result.output and "Nothing was launched" in result.output


@pytest.mark.parametrize("flag", [["-C", "other"], ["--config", "other"], ["--config=other"], ["-Cother"]])
def test_local_step_naming_another_config_is_refused(tmp_path, flag):
    text = f'name = "t"\nconfig = "box"\n[[step]]\nid = "s"\nlocal = {json.dumps(["status", *flag])}\n'
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, text)
        assert fake.launches == []
    assert result.returncode == 2
    assert "-C other" in result.output


def test_own_config_flag_is_allowed():
    session_mod.check_local(["status", "-C", "box"], "box", "step 1")


@pytest.mark.parametrize("bad", [
    'name = "t"\nconfig = "box"\n',  # no steps
    'name = "t"\nconfig = "box"\n[[step]]\nid = "a"\nremote = "x"\nmanual = "y"\n',  # two kinds
    'name = "t"\nconfig = "box"\n[[step]]\nid = "a"\nsoak = "16m"\n',  # not a step kind (was `wait`, M2 made it one)
    'name = "t"\nconfig = "box"\n[[step]]\nid = "a"\nwait = "soon"\n',  # not a duration
    'name = "t"\nconfig = "box"\n[[step]]\nid = "a"\nremote = "x"\nwant = { exit = "maybe" }\n',
    'name = "t"\nconfig = "box"\n[[step]]\nid = "a"\nremote = "x"\ntimeout = "soon"\n',
    'name = "t"\nconfig = "box"\n[[step]]\nid = "a"\nremote = "x"\n[[step]]\nid = "a"\nremote = "y"\n',
])
def test_malformed_sessions_are_refused(tmp_path, bad):
    with pytest.raises(SessionError):
        session_mod.load(_write(tmp_path, bad))


# --- redaction and history expansion ---------------------------------------------------------


def test_transcripts_never_contain_the_key_value(tmp_path):
    text = ('name = "t"\nconfig = "box"\n[[step]]\nid = "leak"\n'
            'remote = "echo key=$LAMBDA_API_KEY; echo tok=$HF_TOKEN; env"\n')
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, text, shim_env={"HF_TOKEN": "hf-dummy-token-value"})
    assert result.returncode == 0, result.output
    out = tmp_path / "out"
    everything = "".join(p.read_text() for p in out.rglob("*") if p.is_file() and "remote-sandbox" not in p.parts)
    assert "key=" in everything
    assert DUMMY_KEY not in everything
    assert "hf-dummy-token-value" not in everything
    assert "[REDACTED LAMBDA_API_KEY]" in everything
    assert DUMMY_KEY not in result.output


def test_remote_step_with_bang_runs_without_history_expansion(tmp_path):
    text = ('name = "t"\nconfig = "box"\n[[step]]\nid = "bang"\n'
            "remote = '''echo \"done!\"; [ ! -e nothing-here ] && echo \"not there!!\"'''\n"
            "want = { output = ['^done!$', '^not there!!$'] }\n")
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, text)
    assert result.returncode == 0, (result.output, (tmp_path / "out" / "transcripts" / "01-bang.txt").read_text())


def test_remote_steps_get_pipefail(tmp_path):
    text = 'name = "t"\nconfig = "box"\n[[step]]\nid = "p"\nremote = "false | cat"\nwant = { exit = 1 }\n'
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, text)
    assert result.returncode == 0, result.output


# --- dry run ---------------------------------------------------------------------------------


def test_dry_run_catches_unknown_subcommand_flag_and_syntax_error_and_launches_nothing(tmp_path):
    text = '''
name = "t"
config = "box"
[[step]]
id = "typo-flag"
local = ["up", "--no-such-flag"]
[[step]]
id = "typo-flag-2"
local = ["status", "--bogus"]
[[step]]
id = "syntax"
remote = "if then fi ("
[[step]]
id = "fine"
remote = "echo ok!"
'''
    # An unknown subcommand is refused by the allowlist before this; the click-tree check for it
    # is in the next test.
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, text, "--dry-run")
        assert fake.launches == []
        assert fake.requests == []
    assert result.returncode == 1, result.output
    assert "has no option --no-such-flag" in result.output
    assert "has no option --bogus" in result.output
    assert "syntax error" in result.output
    assert "Nothing was launched" in result.output
    assert not (tmp_path / "out").exists()


def test_dry_run_catches_an_allowlisted_path_missing_from_the_command_tree(tmp_path, monkeypatch):
    from cloudgpu.check import runner

    monkeypatch.setattr(session_mod, "ALLOWED_LOCAL", {*session_mod.ALLOWED_LOCAL, ("capacity", "reprot")})
    text = 'name = "t"\nconfig = "box"\n[[step]]\nid = "c"\nlocal = ["capacity", "reprot"]\n'
    lines: list[str] = []
    rc = runner.dry_run(session_mod.load(_write(tmp_path, text)), echo=lambda s="", err=False: lines.append(s))
    assert rc == 1
    assert any("is not a cloudgpu command" in line for line in lines)


def test_unknown_subcommand_is_refused_even_without_dry_run(tmp_path):
    text = 'name = "t"\nconfig = "box"\n[[step]]\nid = "c"\nlocal = ["capacity", "reprot"]\n'
    with pytest.raises(SessionError, match="not on the allowlist"):
        session_mod.load(_write(tmp_path, text))


def test_smoke_session_parses_and_dry_runs_clean():
    from cloudgpu.check import runner

    smoke = Path(__file__).parent.parent / "sessions" / "smoke.toml"
    s = session_mod.load(smoke)
    lines: list[str] = []
    assert runner.dry_run(s, echo=lambda t="", err=False: lines.append(t)) == 0, lines
    assert [st.id for st in s.steps if st.kind == "manual"] == ["look"]


def test_local_bash_transport_needs_the_fake_lambda(tmp_path, monkeypatch):
    import click

    from cloudgpu.check import runner

    monkeypatch.setenv(runner.TRANSPORT_ENV, "local-bash")
    monkeypatch.delenv("CLOUDGPU_TEST_LAMBDA_API_BASE", raising=False)
    s = session_mod.load(_write(tmp_path, 'name = "t"\nconfig = "box"\n[[step]]\nid = "a"\nremote = "true"\n'))
    with pytest.raises(click.UsageError):
        runner.make_transport(s, tmp_path)


def test_remote_script_starts_with_set_plus_H_and_exports_vars(tmp_path):
    # bash -c never expands history itself, so this pins the prelude for an interactive remote shell.
    from cloudgpu.check import runner

    s = session_mod.load(_write(tmp_path, 'name = "t"\nconfig = "box"\n[vars]\nD = "/x y"\n'
                                          '[[step]]\nid = "a"\nremote = "echo hi!"\n'))
    seen = []

    class Capture:
        def run(self, script, timeout):
            seen.append(script)
            return 0, ""

    runner.run_step(s.steps[0], s, Capture(), s.vars)
    assert seen[0].startswith("set +H; set -o pipefail\n")
    assert "export D='/x y'\n" in seen[0]
    assert seen[0].endswith("echo hi!")


# --- M2: injected clock, wait ----------------------------------------------------------------


class FakeClock:
    """Time moves only when the runner sleeps; `interrupt_at` raises Ctrl-C inside that sleep."""

    def __init__(self, interrupt_at: float | None = None):
        self.t = 1_000_000.0
        self.sleeps: list[float] = []
        self.interrupt_at = interrupt_at

    def now(self):
        from datetime import datetime, timezone

        return datetime.fromtimestamp(self.t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def monotonic(self):
        return self.t

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        if self.interrupt_at is not None and self.t + seconds >= self.interrupt_at:
            self.t = self.interrupt_at
            raise KeyboardInterrupt
        self.t += seconds


class Recorder:
    """A transport that records what it was asked to run."""

    def __init__(self, results=None):
        self.scripts: list[str] = []
        self.results = list(results or [])

    def run(self, script, timeout):
        self.scripts.append(script)
        return self.results.pop(0) if self.results else (0, "")

    def persistent_dir(self):
        return "/persist"


def _run_in_process(tmp_path, monkeypatch, text, clock, transport=None):
    from cloudgpu.check import runner

    monkeypatch.setattr(runner, "teardown", lambda *a, **k: runner.Teardown(ok=True, detail="test"))
    rec = transport or Recorder()
    monkeypatch.setattr(runner, "make_transport", lambda *a, **k: rec)
    s = session_mod.load(_write(tmp_path, text))
    lines: list[str] = []
    rc = runner.run(s, tmp_path / "out", echo=lambda t="", err=False: lines.append(t), clock=clock)
    return rc, rec, lines


WAIT_SESSION = '''
name = "t"
config = "box"
[[step]]
id = "before"
remote = "echo before"
[[step]]
id = "quiet"
wait = "16m"
[[step]]
id = "after"
remote = "echo after"
'''


def test_wait_records_start_and_end_and_runs_nothing(tmp_path, monkeypatch):
    clock = FakeClock()
    rc, rec, _ = _run_in_process(tmp_path, monkeypatch, WAIT_SESSION, clock)
    assert rc == 0
    assert clock.sleeps == [960.0]
    assert len(rec.scripts) == 2  # before and after; nothing ran during the wait
    assert rec.scripts[0].endswith("echo before") and rec.scripts[1].endswith("echo after")
    v = _verdict(tmp_path)
    assert [s["status"] for s in v["steps"]] == ["pass", "pass", "pass"]
    text = (tmp_path / "out" / "transcripts" / "02-quiet.txt").read_text()
    assert "1970-01-12T13:46:40Z" in text  # started
    assert "1970-01-12T14:02:40Z" in text  # ended, 16 minutes later
    assert v["total_minutes"] == 16.0


def test_interrupt_during_wait_marks_later_steps_not_run(tmp_path, monkeypatch):
    clock = FakeClock(interrupt_at=1_000_000.0 + 300)
    rc, rec, _ = _run_in_process(tmp_path, monkeypatch, WAIT_SESSION, clock)
    assert rc == 130
    assert len(rec.scripts) == 1
    v = _verdict(tmp_path)
    assert v["interrupted"] is True
    assert {s["id"]: s["status"] for s in v["steps"]} == {"before": "pass", "quiet": "fail", "after": "not-run"}
    assert v["steps"][1]["reason"] == "interrupted (Ctrl-C)"
    assert v["steps"][2]["reason"] == "run interrupted"


def test_wait_dry_runs_and_counts_toward_the_estimate(tmp_path):
    from cloudgpu.check import runner

    s = session_mod.load(_write(tmp_path, WAIT_SESSION))
    lines: list[str] = []
    assert runner.dry_run(s, echo=lambda t="", err=False: lines.append(t)) == 0, lines
    assert any("wait 16m, running nothing" in line for line in lines)


# --- M2: poll, placeholders, file_absent -----------------------------------------------------

POLL_UNIT = '''
name = "t"
config = "box"
[[step]]
id = "ready"
poll = { remote = "cat status", every = "10s", within = "35s", until = { output = ['^ready$'] } }
'''


def test_poll_passes_when_until_comes_true_within_within(tmp_path, monkeypatch):
    clock = FakeClock()
    rec = Recorder([(0, "booting"), (0, "booting"), (0, "ready")])
    rc, rec, _ = _run_in_process(tmp_path, monkeypatch, POLL_UNIT, clock, rec)
    assert rc == 0
    assert len(rec.scripts) == 3
    assert clock.sleeps == [10.0, 10.0]
    assert _verdict(tmp_path)["steps"][0]["reason"] == "held on try 3"


def test_poll_fails_at_within_with_the_last_output(tmp_path, monkeypatch):
    clock = FakeClock()
    rec = Recorder([(0, f"booting {n}") for n in range(10)])
    rc, rec, _ = _run_in_process(tmp_path, monkeypatch, POLL_UNIT, clock, rec)
    assert rc == 1
    assert len(rec.scripts) == 4  # t=0, 10, 20, 30; the next would be past 35s
    step = _verdict(tmp_path)["steps"][0]
    assert step["status"] == "fail"
    assert step["reason"].startswith("didn't hold within 35s (4 tries); last: output didn't match")
    assert "booting 3" in (tmp_path / "out" / "transcripts" / "01-ready.txt").read_text()


GONE = '''
name = "t"
config = "box"
[vars]
PY = "{py}"
[[step]]
id = "up"
local = ["up"]
stop_on_fail = true
timeout = "2m"
[[step]]
id = "self-terminate"
remote = "\\"$PY\\" -c \\"from cloudgpu.local import lambda_api; lambda_api.terminate_instances(['{{instance_id}}'])\\""
[[step]]
id = "gone"
# The fake (like Lambda for a while) still lists a terminated instance, so "gone" is "not running".
poll = {{ local = ["lambda", "instances"], every = "1s", until = {{ absent = ['{{instance_id}}\\W+(booting|active|unhealthy)'] }}, within = "4s" }}
'''


def test_poll_until_the_instance_is_gone_against_the_fake(tmp_path):
    import sys

    with FakeLambda() as fake:
        result = _check(fake, tmp_path, GONE.format(py=sys.executable))
    assert result.returncode == 0, (result.output, _verdict(tmp_path))
    assert _statuses(tmp_path) == {"up": "pass", "self-terminate": "pass", "gone": "pass"}


def test_poll_until_gone_fails_with_last_output_when_terminate_doesnt_take(tmp_path):
    import sys

    with FakeLambda(terminate_takes=False) as fake:
        result = _check(fake, tmp_path, GONE.format(py=sys.executable), pace=1000, timeout=120)
    assert result.returncode == 3, result.output  # and teardown can't confirm either
    step = _verdict(tmp_path)["steps"][2]
    assert step["status"] == "fail"
    assert step["reason"].startswith("didn't hold within 4s")
    assert "fake\\\\-instance\\\\-1" in step["reason"]  # the regex, filled with the (escaped) id
    assert "fake-instance-1" in (tmp_path / "out" / "transcripts" / "03-gone.txt").read_text()


def test_placeholders_fill_from_the_config_state_and_fail_the_step_when_unknown(tmp_path):
    text = '''
name = "t"
config = "box"
[[step]]
id = "early"
remote = "echo {instance_id}"
[[step]]
id = "up"
local = ["up"]
timeout = "2m"
[[step]]
id = "ids"
remote = "echo id={instance_id} host={host} pd={persistent_dir}"
want = { output = ['^id={instance_id} host={host} pd=.+remote-sandbox$'] }
'''
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, text)
    st = _verdict(tmp_path)["steps"]
    assert result.returncode == 1, result.output
    assert st[0]["status"] == "fail" and "{instance_id} is unknown" in st[0]["reason"]
    assert st[2]["status"] == "pass", st[2]
    assert "id=fake-instance-1 host=" in (tmp_path / "out" / "transcripts" / "03-ids.txt").read_text()


def test_file_absent_checks_remote_paths(tmp_path):
    text = '''
name = "t"
config = "box"
[vars]
D = "data dir"
[[step]]
id = "make"
remote = "mkdir -p \\"$D\\" && touch \\"$D/lock\\""
[[step]]
id = "absent-ok"
remote = "true"
want = { file_absent = ['"$D/nothing"', '/no/such/path'] }
[[step]]
id = "absent-bad"
remote = "true"
want = { file_absent = ['"$D"/lo*'] }
'''
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, text)
    st = {s["id"]: s for s in _verdict(tmp_path)["steps"]}
    assert result.returncode == 1, result.output
    assert st["absent-ok"]["status"] == "pass", st["absent-ok"]
    assert st["absent-bad"]["status"] == "fail"
    assert "data dir/lock" in st["absent-bad"]["reason"]


@pytest.mark.parametrize("bad", [
    '[[step]]\nid = "p"\npoll = { remote = "x", until = { exit = 0 } }\n',  # no within
    '[[step]]\nid = "p"\npoll = { remote = "x", local = ["status"], within = "1m" }\n',
    '[[step]]\nid = "p"\npoll = { local = ["lambda", "terminate", "x"], within = "1m" }\n',
    '[[step]]\nid = "p"\npoll = { remote = "x", within = "1m" }\nwant = { exit = 0 }\n',
    '[[step]]\nid = "p"\nlocal = ["status"]\nwant = { file_absent = ["/x"] }\n',
])
def test_malformed_m2_steps_are_refused(tmp_path, bad):
    with pytest.raises(SessionError):
        session_mod.load(_write(tmp_path, 'name = "t"\nconfig = "box"\n' + bad))


# --- M2: interrupt ---------------------------------------------------------------------------

INTERRUPT = '''
name = "t"
config = "box"
[[step]]
id = "ctrl-c-up"
interrupt = { local = ["up"], after = "3s" }
want = { exit = "nonzero", output = ['fake-instance-1'], absent = ['Traceback'] }
timeout = "1m"
[[step]]
id = "state-after"
local = ["lambda", "instances"]
want = { output = ['{instance_id}\\W+booting'] }
'''


def test_interrupt_sends_sigint_to_up_and_the_next_step_sees_what_it_left(tmp_path):
    # The runner sends the SIGINT itself after `after`, as run_cloudgpu's interrupt_when does for a test.
    with FakeLambda(boot_polls=10**6) as fake:
        result = _check(fake, tmp_path, INTERRUPT, poll_seconds=1, timeout=180)
        alive = fake.alive()
    assert alive == []  # teardown still ran
    st = {s["id"]: s for s in _verdict(tmp_path)["steps"]}
    assert st["ctrl-c-up"]["status"] == "pass", (st, result.output)
    assert st["state-after"]["status"] == "pass", st
    text = (tmp_path / "out" / "transcripts" / "01-ctrl-c-up.txt").read_text()
    assert "Ctrl-C after 3s" in text
    assert result.returncode == 0, result.output


def test_interrupt_fails_when_the_command_ends_before_the_ctrl_c(tmp_path):
    text = 'name = "t"\nconfig = "box"\n[[step]]\nid = "i"\ninterrupt = { local = ["status"], after = "30s" }\n'
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, text)
    assert result.returncode == 1
    assert "before the Ctrl-C at 30s" in _verdict(tmp_path)["steps"][0]["reason"]


@pytest.mark.parametrize("bad", [
    'interrupt = { local = ["lambda", "terminate", "x"], after = "3s" }',
    'interrupt = { local = ["up"] }',
    'interrupt = { local = ["up", "-C", "other"], after = "3s" }',
])
def test_interrupt_steps_are_held_to_the_allowlist(tmp_path, bad):
    with pytest.raises(SessionError):
        session_mod.load(_write(tmp_path, f'name = "t"\nconfig = "box"\n[[step]]\nid = "i"\n{bad}\n'))


# --- M2: the ssh shim and forward ------------------------------------------------------------

FORWARD_STATE = {"instance_id": "fake-instance-1", "host": "ubuntu@192.0.2.1", "persistent_dir": "/lambda/nfs/box-fs"}


def _free_port() -> int:
    """A port nothing on this machine is listening on, so a test never takes ComfyUI's 8188."""
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_ssh_shim_parses_forwards_L_spec_N_host(tmp_path):
    """Catches: the shim skipping `-L spec -N host` two at a time, so it loses the host (plan §3)."""
    log = tmp_path / "shim-calls.jsonl"
    port = str(_free_port())
    with FakeLambda() as fake:
        # The Ctrl-C goes to the whole group, as a terminal's does: the shimmed `ssh -N` holds the
        # tunnel until it gets one, and would otherwise hold the output pipe open forever.
        result = run_cloudgpu(fake, tmp_path, ["forward", "-C", "box", "-p", port], state=FORWARD_STATE,
                              timeout=30, interrupt_group=True,
                              interrupt_when=lambda: log.exists() and log.read_text().strip() != "")
    assert "Traceback" not in result.output, result.output
    assert result.shim_calls, result.output
    call = result.shim_calls[0]
    assert call["host"] == "ubuntu@192.0.2.1", call
    assert call["command"] == ""
    assert call["forwards"] == [f"{port}:localhost:{port}"]


class _App:
    """A local HTTP server standing in for the app on the instance (the shim forwards to this machine)."""

    def __init__(self, port=0):
        self.want_port = port

    def __enter__(self):
        import http.server
        import threading

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                code = 200 if self.path == "/" else 404
                self.send_response(code)
                self.end_headers()
                self.wfile.write(b"<title>ComfyUI</title>" if code == 200 else b"nope")

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", self.want_port), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()


def _tunnel_alive(pidfile: Path) -> bool:
    import os

    try:
        os.kill(int(pidfile.read_text()), 0)
    except ProcessLookupError:
        return False
    return True


def _probe_session(port, path="/", status=200, output="ComfyUI", timeout="20s"):
    return (f'name = "t"\nconfig = "box"\n[[step]]\nid = "up"\nlocal = ["up"]\nstop_on_fail = true\ntimeout = "2m"\n'
            f'[[step]]\nid = "app"\nprobe = {{ port = {port}, path = "{path}", status = {status} }}\n'
            f"want = {{ output = ['{output}'] }}\ntimeout = \"{timeout}\"\n")


def test_probe_gets_the_wanted_status_through_forward_and_kills_the_tunnel(tmp_path):
    pidfile = tmp_path / "tunnel.pid"
    with FakeLambda() as fake, _App() as app:
        result = _check(fake, tmp_path, _probe_session(app.port), shim_env={"FAKE_SHIM_FORWARD_PIDFILE": str(pidfile)},
                        timeout=120)
    st = _verdict(tmp_path)["steps"][1]
    assert st["status"] == "pass", (st, (tmp_path / "out" / "transcripts" / "02-app.txt").read_text())
    assert result.returncode == 0, result.output
    assert pidfile.exists() and not _tunnel_alive(pidfile)
    forwards = [c for c in result.shim_calls if c.get("forwards")]
    assert forwards and forwards[0]["forwards"][0].endswith(f":localhost:{app.port}")


def test_probe_fails_on_the_wrong_status_and_still_kills_the_tunnel(tmp_path):
    pidfile = tmp_path / "tunnel.pid"
    with FakeLambda() as fake, _App() as app:
        result = _check(fake, tmp_path, _probe_session(app.port, path="/missing", status=200, output="x", timeout="4s"),
                        shim_env={"FAKE_SHIM_FORWARD_PIDFILE": str(pidfile)}, timeout=120)
    st = _verdict(tmp_path)["steps"][1]
    assert result.returncode == 1
    assert st["status"] == "fail" and st["reason"] == "got HTTP 404, wanted 200", st  # retried until the timeout
    assert pidfile.exists() and not _tunnel_alive(pidfile)


def test_phase3_v6_session_parses_and_dry_runs_clean():
    from cloudgpu.check import runner

    path = Path(__file__).parent.parent / "sessions" / "phase3-v6.toml"
    s = session_mod.load(path)
    lines: list[str] = []
    assert runner.dry_run(s, echo=lambda t="", err=False: lines.append(t)) == 0, lines
    kinds = {st.kind for st in s.steps}
    assert {"local", "remote", "manual", "wait", "poll", "probe"} <= kinds
    assert s.delete_filesystem is True  # v5's step 9 (3.12) is the teardown


# --- phase3-v6 against the fake ----------------------------------------------------------------
#
# The real sessions/phase3-v6.toml, run in-process (FakeClock: the 16-minute wait and the 2-minute
# polls take no time) with local steps as real `cloudgpu` subprocesses against FakeLambda and the
# ssh shim. Only the session's config/profiles are swapped for the fake's `box` (the file's point at
# the user's real configs). Remote steps run in the local-bash sandbox with STUB_BIN first on PATH:
# test-only stand-ins for sudo/systemctl/journalctl, so nothing runs as root or touches this Mac's
# services or /etc.

STUBS = {
    # sudo: drops `-u user`, runs the rest only if every absolute path it names is in the sandbox.
    "sudo": '''#!/bin/bash
[ "$1" = "-u" ] && shift 2
for a in "$@"; do case "$a" in /*) case "$a" in "$CHECK_SANDBOX"*) ;; *) echo "stub sudo: skipped $*"; exit 0;; esac;; esac; done
case "$1" in systemctl|journalctl) exec "$(dirname "$0")/$1" "${@:2}";; esac
exec "$@"
''',
    "systemctl": '''#!/bin/bash
case "$1 $2" in
  "is-active "*) [ -e "$CHECK_SANDBOX/.timer-stopped" ] && { echo inactive; exit 3; }; echo active;;
  "stop cloudgpu-datasync.timer") cp "$FAKE_CLOCK_FILE" "$CHECK_SANDBOX/.timer-stopped";;
  "start cloudgpu-datasync.service") cp "$FAKE_CLOCK_FILE" "$CHECK_SANDBOX/.last-sync";;
  *) echo "stub systemctl: $*";;
esac
''',
    # ls: the instance's app files are root-owned (cloudgpu provisions as root); here they're the tester's.
    "ls": '''#!/bin/bash
/bin/ls "$@" | sed -E "s/^([-dl][^ ]+ +[0-9]+) +$(id -un) +$(id -gn) /\\1 root root /"
exit "${PIPESTATUS[0]}"
''',
    # The guard's unit logs autoterminate.py's `activity:` line (phase3-v10's 8.4); everything else is datasync's.
    "journalctl": '''#!/bin/bash
case "$*" in *cloudgpu-autoterminate*)
  echo ">>> activity: idle (gpu: utilisation 0% (at most 10%); comfyui: queue empty; ai-toolkit: no job running)"
  exit 0;; esac
echo "cloudgpu-datasync: sync ok"
''',
}


# In front of the 3.2 recording shims: the remote `datasync restore` answers as v6's fresh
# filesystem would the first time (an empty prefix) and as an already-restored one after.
V6_RESTORE_SHIM = '''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
while args and args[0].startswith("-"):
    args = args[2:]
command = " ".join(args[1:])
if " datasync restore" in command:
    with open(os.environ["FAKE_SHIM_LOG"], "a") as log:
        log.write(json.dumps({"tool": "ssh", "host": args[0], "command": command}) + "\\n")
    done = os.environ["FAKE_RESTORE_DONE"]
    if os.path.exists(done):
        sys.stderr.write(">>> This filesystem was already restored from b2:bkt/small at 2026-11-16T10:00:00Z; nothing downloaded.\\n")
    else:
        open(done, "w").close()
        sys.stderr.write(">>> restore copied from b2:bkt/small: 0 restored, 5 with nothing in the bucket; the caller records it\\n")
    sys.exit(0)
from cloudgpu.local import lambda_api
if not any(i.get("status") in ("booting", "active") for i in lambda_api.list_instances()):
    sys.stderr.write("ssh: connect to host port 22: Connection refused\\n")
    sys.exit(255)
box = os.environ["CHECK_SANDBOX"]
if " datasync start" in command and os.path.exists(box + "/.timer-stopped"):
    os.remove(box + "/.timer-stopped")
if " autoterminate --hours 0.1 " in command:
    # The guard, ~6 minutes on: its last sync fails (the key is gone), it logs that, then terminates.
    os.makedirs(box + "/cloudgpu", exist_ok=True)
    with open(box + "/cloudgpu/guard.log", "a") as f:
        f.write("2026-12-05T10:06:00Z final sync failed: rclone.conf missing; terminating anyway\\n")
    lambda_api.terminate_instances([command.split("--instance-id ")[1].split()[0]])
if command.endswith(" status"):
    import subprocess
    out = subprocess.run([sys.executable, os.environ["FAKE_NEXT_SSH"], *sys.argv[1:]], capture_output=True, text=True)
    data = json.loads(out.stdout)
    now = float(open(os.environ["FAKE_CLOCK_FILE"]).read())
    last = float(open(box + "/.last-sync").read()) if os.path.exists(box + "/.last-sync") else None
    data["sync"] = {"remote": "b2:bkt/small", "interval_minutes": 5,
                    "timer_active": not os.path.exists(box + "/.timer-stopped"),
                    "last_success": last and "2026-12-05T10:00:00Z", "age_seconds": last and now - last}
    print(json.dumps(data))
    sys.exit(out.returncode)
os.execv(sys.executable, [sys.executable, os.environ["FAKE_NEXT_SSH"], *sys.argv[1:]])
'''


class FileClock(FakeClock):
    """FakeClock that also writes its time to a file, so the stubs and shims share the session's clock."""

    def __init__(self, path):
        super().__init__()
        self.path = path
        path.write_text(str(self.t))

    def sleep(self, seconds):
        super().sleep(seconds)
        self.path.write_text(str(self.t))


def _run_phase3_against_the_fake(tmp_path, monkeypatch, name, prefix, edit=lambda st: st):
    """Run sessions/<name>.toml against the fake as described above; `edit` may adjust each step first.
    Returns the runner's exit code, the verdict, the shim's ssh commands and the run's wall time."""
    import dataclasses
    import os
    import time

    from cloudgpu.check import runner
    from cloudgpu.local import lambda_api
    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    for stub, text in STUBS.items():
        (stub_bin / stub).write_text(text)
        (stub_bin / stub).chmod(0o755)
    out = tmp_path / "out"
    sandbox = out / "remote-sandbox"
    (sandbox / "cloudgpu").mkdir(parents=True)
    (sandbox / "cloudgpu" / "state.json").write_text(f'{{"restore": {{"prefix": "{prefix}", "restored": 0}}}}\n')
    for marker in ("apps/comfyui", "apps/ai-toolkit/venv", "venvs/comfyui"):  # what provisioning leaves
        (sandbox / marker).mkdir(parents=True)
        (sandbox / marker / ".cloudgpu-app-shared").touch()
    # As 4.4 leaves them (phase3-v10's s1-markers): both app dirs' markers, a sealed venv per app per arch.
    (sandbox / "apps/ai-toolkit/.cloudgpu-app-shared").touch()
    for app in ("comfyui", "ai-toolkit"):
        (sandbox / "venvs/x64" / app).mkdir(parents=True)
        (sandbox / "venvs/x64" / app / ".cloudgpu-sealed").touch()
    clock = FileClock(tmp_path / "clock")

    s = session_mod.load(Path(__file__).parent.parent / "sessions" / f"{name}.toml")
    s = dataclasses.replace(s, config="box", profiles=[], steps=[edit(st) for st in s.steps])
    with FakeLambda() as fake:
        # run_cloudgpu with a no-op command writes configs/box.toml and gives the env the CLI needs.
        import sys

        from tests.test_datasync_up_3_2 import SYNC, _rclone_conf, _shim_env

        run_cloudgpu(fake, tmp_path, ["--help"], config_extra=SYNC)
        _rclone_conf(tmp_path)
        shim_env = _shim_env(tmp_path)
        front = tmp_path / "restore-shim"
        front.mkdir()
        (front / "ssh").write_text(V6_RESTORE_SHIM.replace("#!/usr/bin/env python3", f"#!{sys.executable}"))
        (front / "ssh").chmod(0o755)
        shim_env["FAKE_NEXT_SSH"] = os.path.join(shim_env["PATH"].split(os.pathsep)[0], "ssh")
        shim_env["FAKE_RESTORE_DONE"] = str(tmp_path / "restored")
        monkeypatch.chdir(tmp_path)
        for k, v in {
            **shim_env, "PATH": os.pathsep.join([str(stub_bin), str(front), shim_env["PATH"]]),
            "HOME": str(tmp_path / "home"), "COLUMNS": "200", lambda_api.API_BASE_ENV: fake.base_url,
            "http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9",
            "FAKE_SHIM_LOG": str(tmp_path / "shim-calls.jsonl"), "FAKE_SHIM_FILESYSTEM": fake.filesystems[0],
            "LAMBDA_API_KEY": DUMMY_KEY, "CHECK_SANDBOX": str(sandbox),
            "FAKE_CLOCK_FILE": str(clock.path), **LOCAL_BASH,
        }.items():
            monkeypatch.setenv(k, v)
        lines: list[str] = []
        # The apps, on free ports rather than the session's 8188/8675 (the shim forwards to this
        # machine, where a dev box may be running ComfyUI): each probe is pointed at its stand-in.
        with _App() as comfy, _App() as toolkit:
            moved = {8188: comfy.port, 8675: toolkit.port}
            s = dataclasses.replace(s, steps=[
                dataclasses.replace(st, probe={**st.probe, "port": moved[st.probe["port"]]}) if st.probe else st
                for st in s.steps])
            t0 = time.monotonic()
            rc = runner.run(s, out, echo=lambda t="", err=False: lines.append(t), clock=clock)
            wall = time.monotonic() - t0
    verdict = json.loads((out / "verdict.json").read_text())
    print("\n".join(lines))
    for st in verdict["steps"]:
        print(f"{st['status']:8} {st['id']}  {st.get('reason', '')}")
    calls = [json.loads(line)["command"] for line in (tmp_path / "shim-calls.jsonl").read_text().splitlines()]
    return rc, verdict, calls, wall


def test_phase3_v6_runs_against_the_fake(tmp_path, monkeypatch):
    rc, verdict, calls, _ = _run_phase3_against_the_fake(tmp_path, monkeypatch, "phase3-v6", "v2probe-v6")
    assert rc == 0, [(st["id"], st.get("reason")) for st in verdict["steps"] if st["status"] == "fail"]
    statuses = {st["status"] for st in verdict["steps"]}
    assert statuses == {"pass", "manual"}, statuses
    assert sum(st["status"] == "pass" for st in verdict["steps"]) == 23
    assert verdict["teardown"]["ok"] is True, verdict["teardown"]
    assert any(" datasync restore" in c for c in calls) and any("--hours 0.1 " in c for c in calls)


# --- phase3-v7: phase3-v6 again on the fixed runner and ssh ---------------------------------------

PHASE3_V7 = Path(__file__).parent.parent / "sessions" / "phase3-v7.toml"


def test_phase3_v7_session_parses_and_dry_runs_clean():
    from cloudgpu.check import runner

    s = session_mod.load(PHASE3_V7)
    lines: list[str] = []
    assert runner.dry_run(s, echo=lambda t="", err=False: lines.append(t)) == 0, lines
    assert lines[-1] == "Nothing was launched. No problems found."
    assert s.name == "phase3-v7" and s.config.endswith("/sync-v7.toml") and s.delete_filesystem is True
    steps = {st.id: st for st in s.steps}
    assert steps["s1-up"].timeout == 90 * 60
    overrun = steps["s1-overrun-timeout"]
    assert (overrun.kind, overrun.timeout, overrun.want.timed_out, overrun.stop_on_fail) == ("remote", 60, True, False)
    ids = [st.id for st in s.steps]
    assert ids.index("s1-overrun-timeout") == ids.index("s1-probe-ai-toolkit") + 1
    assert ids.index("s1-after-timeout") == ids.index("s1-overrun-timeout") + 1
    text = PHASE3_V7.read_text()
    assert not re.search(r"v2sync6|v2probe-v6|sync-v6|phase3-v6\.toml", text.split("\nname =")[1])


def test_phase3_v7_s1_up_wants_the_installers_phase_stamps():
    # The stamp as remote/utils.py phase() prints it, matched by s1-up's want; a bare log() line isn't.
    import io
    from contextlib import redirect_stderr

    from cloudgpu.check import runner
    from cloudgpu.remote import utils

    up = next(st for st in session_mod.load(PHASE3_V7).steps if st.id == "s1-up")
    rest = "Setting up sync to b2:x\n0 restored, 5 with nothing in the bucket\nSync timer running.\n"
    for started_ago in (5, 125, 3725):  # +5s, +2m05s, +1h02m05s
        buf = io.StringIO()
        with redirect_stderr(buf):
            saved = utils._STARTED
            utils._STARTED = utils.time.monotonic() - started_ago
            try:
                utils.phase("Creating venv (for PyTorch)...")
            finally:
                utils._STARTED = saved
        assert runner.check_want(up, 0, rest + buf.getvalue()) == (True, ""), buf.getvalue()
    assert runner.check_want(up, 0, rest + ">>> Creating venv (for PyTorch)...\n")[0] is False
    for bad in ("Enter passphrase for key '/x/id_ed25519':", "Connection was lost", "connection lost"):
        assert runner.check_want(up, 0, rest + "[12:00:00Z +5s] x\n>>> [12:00:00Z +5s] x\n" + bad)[0] is False, bad


_LINE_COMMENT = re.compile(r'^# [0-9A-Za-z][0-9A-Za-z.-]* "[^"]+"')


def test_phase3_v7_every_step_names_the_line_it_proves():
    # drive-flow.md "On-instance checks": a step without a line-naming comment directly above it proves nothing.
    lines = PHASE3_V7.read_text().splitlines()
    starts = [n for n, line in enumerate(lines) if line.strip() == "[[step]]"]
    assert len(starts) == len(session_mod.load(PHASE3_V7).steps)
    bare = [lines[n + 1] for n in starts if n == 0 or not _LINE_COMMENT.match(lines[n - 1])]
    assert not bare, f"steps with no line-naming comment directly above: {bare}"
    assert '# 3.12 "down -C <cfg> -y --skip-sync --delete-filesystem"' in lines[:starts[0]]  # the teardown's


def test_phase3_v7_runs_against_the_fake(tmp_path, monkeypatch):
    import dataclasses

    # The overrun step's 1m timeout is real time (the FakeClock only skips waits and polls): here it is 3s,
    # still far short of its `sleep 600`, so a pass shows the runner ended it at the limit.
    # The fake's `up` (profiles swapped out) installs no app, so prints no installer phase stamp: s1-up's
    # stamp pattern is dropped here, and test_phase3_v7_s1_up_wants_the_installers_phase_stamps covers it.
    def adapt(st):
        if st.id == "s1-overrun-timeout":
            return dataclasses.replace(st, timeout=3.0)
        if st.id == "s1-up":
            stamp = [p for p in st.want.output if p.startswith(">>> \\[")]
            assert len(stamp) == 1, st.want.output
            return dataclasses.replace(st, want=dataclasses.replace(
                st.want, output=[p for p in st.want.output if p not in stamp]))
        return st

    rc, verdict, calls, wall = _run_phase3_against_the_fake(tmp_path, monkeypatch, "phase3-v7", "v2probe-v7", adapt)
    steps = {st["id"]: st for st in verdict["steps"]}
    overrun = steps["s1-overrun-timeout"]
    print(f"s1-overrun-timeout: {overrun['status']} ({overrun['reason']}); whole session {wall:.1f}s wall")
    assert rc == 0, [(st["id"], st.get("reason")) for st in verdict["steps"] if st["status"] == "fail"]
    assert {st["status"] for st in verdict["steps"]} == {"pass", "manual"}
    assert sum(st["status"] == "pass" for st in verdict["steps"]) == 25  # v6's 23 + the two timeout steps
    assert overrun["status"] == "pass" and overrun["reason"].startswith("timed out after 3s, as wanted"), overrun
    assert steps["s1-after-timeout"]["status"] == "pass"
    assert wall < 300, f"the session took {wall:.0f}s: the overrun step ran on"
    assert verdict["teardown"]["ok"] is True, verdict["teardown"]
    assert any(" datasync restore" in c for c in calls) and any("--hours 0.1 " in c for c in calls)


# --- phase46-v2 (a-e): Phase 4 and Phase 6 on an instance, as five sessions ---------------------------
#
# Each real sessions/phase46-v2<x>.toml is dry-run, then run in-process against FakeLambda (FakeClock: its
# waits and polls take no time), config and profiles swapped for the fake's `box`. Remote steps run in the
# local-bash sandbox (stop_on_fail cleared, so every step runs) with every instance tool they name stubbed to print-and-exit-0 (nothing runs as root,
# touches this Mac's services, or reaches a local ComfyUI on 8188). The fake can't show what only a real
# instance prints (migration, sealing, locks, guard readings, a guard terminating the instance), so those
# steps fail on their `want` here; the expected pass/fail lists below pin which, so a step that stops
# parsing, loses its placeholder, or a teardown that deletes the wrong filesystem shows up.

PHASE46 = ["a", "b", "c", "d", "e"]

PHASE46_STUBS = ("sudo", "systemctl", "journalctl", "tail", "curl", "git", "uname")

# Steps the fake runs to a pass (everything not listed and not manual fails on its want).
PHASE46_FAKE_PASSES = {
    "a": {"s3-probe-comfyui", "s3-probe-ai-toolkit", "s4-hands"},
    "b": {"s6-hands", "s6-probe-comfyui", "s6-probe-ai-toolkit", "s7-hands", "s7-hands-stop"},
    "c": {"s9-past-idle-window"},
    "d": set(),
    "e": set(),
}


@pytest.mark.parametrize("part", PHASE46)
def test_phase46_v2_session_parses_and_dry_runs_clean(part):
    from click.testing import CliRunner

    from cloudgpu.cli import cli

    path = Path(__file__).parent.parent / "sessions" / f"phase46-v2{part}.toml"
    result = CliRunner().invoke(cli, ["check", "--dry-run", str(path)])
    assert result.exit_code == 0, result.output
    assert "No problems found." in result.output
    s = session_mod.load(path)
    assert s.delete_filesystem is (part == "e")  # only the last part deletes p46
    text = path.read_text()
    body = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert "p46" in s.config and not any(w in body for w in ("small\"", "small/", "/lora", "\"lora"))
    # Every non-wait step says which instance-checks line(s) it proves, in the comment above it or
    # (manual steps) in its text.
    blocks = text.split("[[step]]")[1:]
    for block in blocks:
        sid = block.split('id = "')[1].split('"')[0]
        kind = next(k for k in session_mod.STEP_KINDS if f"\n{k} = " in block)
        if kind != "wait":
            assert '# 4.' in block or '# 6.' in block, f"{part}/{sid} names no instance-checks line"


def _phase46_run(tmp_path, monkeypatch, part, *, session_path=None, edit=lambda st: st):
    import dataclasses
    import os

    from cloudgpu.check import runner
    from cloudgpu.local import lambda_api

    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    for name in PHASE46_STUBS:
        (stub_bin / name).write_text(f'#!/bin/bash\necho "stub {name}: $*"\n')
        (stub_bin / name).chmod(0o755)
    out = tmp_path / "out"
    s = session_mod.load(session_path or Path(__file__).parent.parent / "sessions" / f"phase46-v2{part}.toml")
    # The fake has no user profiles: a step's own -P (part d's krea2/qwen-image up) becomes a plain `up`.
    s = dataclasses.replace(s, config="box", profiles=[], steps=[
        dataclasses.replace(st, stop_on_fail=False, **({"local": ["up"]} if st.local and st.local[0] == "up" else {}))
        for st in s.steps])
    s = dataclasses.replace(s, steps=[edit(st) for st in s.steps])
    clock = FakeClock()
    with FakeLambda() as fake:
        from tests.test_datasync_up_3_2 import _shim_env

        run_cloudgpu(fake, tmp_path, ["--help"])
        shim_env = _shim_env(tmp_path)
        monkeypatch.chdir(tmp_path)
        for k, v in {
            **shim_env, "PATH": os.pathsep.join([str(stub_bin), shim_env["PATH"]]),
            "HOME": str(tmp_path / "home"), "COLUMNS": "200", lambda_api.API_BASE_ENV: fake.base_url,
            "http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9",
            "FAKE_SHIM_LOG": str(tmp_path / "shim-calls.jsonl"), "FAKE_SHIM_FILESYSTEM": fake.filesystems[0],
            "LAMBDA_API_KEY": DUMMY_KEY, **LOCAL_BASH,
        }.items():
            monkeypatch.setenv(k, v)
        lines: list[str] = []
        with _App() as comfy, _App() as toolkit:
            moved = {8188: comfy.port, 8675: toolkit.port}
            s = dataclasses.replace(s, steps=[
                dataclasses.replace(st, probe={**st.probe, "port": moved[st.probe["port"]]}) if st.probe else st
                for st in s.steps])
            rc = runner.run(s, out, echo=lambda t="", err=False: lines.append(t), clock=clock)
        alive = fake.alive()
        filesystems = list(fake.filesystems)
    verdict = json.loads((out / "verdict.json").read_text())
    for st in verdict["steps"]:
        print(f"{st['status']:8} {st['id']}  {st.get('reason', '')}")
    print("teardown:", verdict["teardown"])
    return s, rc, verdict, alive, filesystems


def _no_real_sleep(st, step_id: str, sleep: str):
    """The step's remote script with `sleep` made `sleep 0`: on the fake, what it waits for never comes or needs
    no wait, so it would only spend real time. Fails if the session no longer has that text."""
    import dataclasses

    if st.id != step_id:
        return st
    assert st.remote and st.remote.count(sleep) == 1, f"{step_id} no longer has {sleep!r}: update the test"
    return dataclasses.replace(st, remote=st.remote.replace(sleep, "sleep 0"))


@pytest.mark.parametrize("part", PHASE46)
def test_phase46_v2_runs_against_the_fake(tmp_path, monkeypatch, part):
    # s7-comfyui-active (part b) waits 10s for a ComfyUI prompt to start; the fake's autoterminate stub needs none.
    s, rc, verdict, alive, filesystems = _phase46_run(
        tmp_path, monkeypatch, part, edit=lambda st: _no_real_sleep(st, "s7-comfyui-active", "sleep 10"))
    by_status: dict[str, set[str]] = {}
    for st in verdict["steps"]:
        by_status.setdefault(st["status"], set()).add(st["id"])
    manual = {st.id for st in s.steps if st.kind == "manual"}
    assert by_status.get("manual", set()) == manual
    assert by_status.get("pass", set()) == PHASE46_FAKE_PASSES[part], by_status
    # stop_on_fail is cleared above: the `up`s provision on the fake but fail their want (it prints no
    # migration, no arming line), and every later step must still run.
    assert "not-run" not in by_status, by_status
    reasons = [st.get("reason", "") for st in verdict["steps"] if st["status"] == "fail"]
    assert not any("raised" in r or "placeholder" in r.lower() for r in reasons), reasons
    assert rc == 1
    assert verdict["teardown"]["ok"] is True, verdict["teardown"]
    assert not alive  # nothing left billing
    if part == "e":
        assert not filesystems  # the teardown deleted the session's own filesystem (p46 on a real run)
    else:
        assert filesystems  # parts a-d keep it


# --- 3-runner-fix: a timed-out step or teardown stops its whole process group; no terminal input ---

_GRANDCHILD = ("sleep 30 & echo $! > {pidfile}; echo started; wait")
# The script must start (write its pidfile, print `started`) before this runs out, so it is long enough for a new
# process to start on a busy machine, as test_step_timeout_0_7_fix's STEP_TIMEOUT is.
GRANDCHILD_TIMEOUT = 5


def _bash_cli(monkeypatch, script):
    """Make the runner's `cloudgpu <argv>` run a bash script instead, whatever the argv."""
    from cloudgpu.check import runner

    monkeypatch.setattr(runner, "_cli_argv", lambda args: ["bash", "-c", script])


def _local_step(timeout):
    from cloudgpu.check.session import Step

    return Step(id="s", kind="local", local=["status"], timeout=timeout)


def _session(tmp_path):
    from cloudgpu.check.session import Session

    return Session(name="t", config="box", path=tmp_path / "s.toml", sha256="0" * 64, steps=[])


def _gone(pid: int) -> bool:
    import os
    import time

    for _ in range(50):  # the killed sleep is reaped by init shortly after its parent dies
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


def test_timed_out_local_step_stops_its_grandchildren_and_ends_on_time(tmp_path, monkeypatch):
    # Phase 3 v6: `up` timed out at 60 min but its ssh child held the pipe, so the step ran 153 min.
    import time

    from cloudgpu.check import runner

    pidfile = tmp_path / "grandchild.pid"
    _bash_cli(monkeypatch, _GRANDCHILD.format(pidfile=pidfile))
    t0 = time.monotonic()
    outcome, _, output = runner._once(_local_step(GRANDCHILD_TIMEOUT), _session(tmp_path), None, {}, runner.Clock())
    elapsed = time.monotonic() - t0
    assert outcome.status == "fail" and outcome.reason == f"timed out after {GRANDCHILD_TIMEOUT}s"
    assert elapsed < GRANDCHILD_TIMEOUT + 10, f"step took {elapsed:.0f}s for a {GRANDCHILD_TIMEOUT}s timeout"
    assert "started" in output  # what it printed before the timeout is kept
    assert _gone(int(pidfile.read_text())), "the grandchild is still running"


def test_local_step_reads_eof_not_the_terminal(tmp_path, monkeypatch):
    # The runner's own stdin is a pipe nobody writes to, as a terminal nobody types at would be.
    import os
    import time

    from cloudgpu.check import runner

    _bash_cli(monkeypatch, "if read -r line; then echo got-a-line; else echo got-eof; fi")
    r, w = os.pipe()
    saved = os.dup(0)
    os.dup2(r, 0)
    try:
        t0 = time.monotonic()
        outcome, _, output = runner._once(_local_step(5), _session(tmp_path), None, {}, runner.Clock())
        elapsed = time.monotonic() - t0
    finally:
        os.dup2(saved, 0)
        for fd in (saved, r, w):
            os.close(fd)
    assert "got-eof" in output, (outcome, output)
    assert elapsed < 4


def test_timed_out_teardown_stops_its_grandchildren_and_still_confirms(tmp_path, monkeypatch):
    import time

    from cloudgpu.check import runner
    from cloudgpu.local import configs, liveness

    pidfile = tmp_path / "grandchild.pid"
    _bash_cli(monkeypatch, _GRANDCHILD.format(pidfile=pidfile))
    monkeypatch.setattr(runner, "TEARDOWN_TIMEOUT", GRANDCHILD_TIMEOUT)
    monkeypatch.setattr(configs, "load_state", lambda name: {})
    monkeypatch.setattr(configs, "load_config", lambda name: {"filesystem": "fs"})
    confirmed = []

    def find_mounting(fs):
        confirmed.append(fs)
        return liveness.Answer(liveness.Kind.GONE)

    monkeypatch.setattr(liveness, "find_mounting", find_mounting)
    t0 = time.monotonic()
    td = runner.teardown(_session(tmp_path), tmp_path / "out", lambda s: s)
    elapsed = time.monotonic() - t0
    assert elapsed < GRANDCHILD_TIMEOUT + 10, f"teardown took {elapsed:.0f}s for a {GRANDCHILD_TIMEOUT}s timeout"
    assert confirmed == ["fs"]  # still confirmed after `down` timed out
    assert td.ok is False and "down exited None" in td.detail
    assert "started" in (tmp_path / "out" / "transcripts" / "teardown.txt").read_text()
    assert _gone(int(pidfile.read_text())), "the grandchild is still running"


def test_ctrl_c_mid_step_stops_the_steps_whole_group_before_teardown(tmp_path, monkeypatch):
    # A background job in a bash script ignores SIGINT, as an ssh child busy on the instance may not stop
    # for it: the Ctrl-C passed on to the step must still leave nothing of its group running.
    import signal
    import time

    from cloudgpu.check import runner

    pidfile = tmp_path / "grandchild.pid"
    _bash_cli(monkeypatch, _GRANDCHILD.format(pidfile=pidfile))

    def ctrl_c(*_):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGALRM, ctrl_c)
    signal.setitimer(signal.ITIMER_REAL, 1.5)
    t0 = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            runner._once(_local_step(60), _session(tmp_path), None, {}, runner.Clock())
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    elapsed = time.monotonic() - t0
    assert elapsed < 20, f"took {elapsed:.0f}s to stop after the Ctrl-C"
    assert _gone(int(pidfile.read_text())), "the grandchild is still running"


def test_a_steps_output_is_shown_while_it_runs_and_still_kept_whole(tmp_path, monkeypatch):
    # phase3-v7: `up` printed nothing at the terminal for its whole run; its lines must show as they come.
    import time

    from cloudgpu.check import runner

    gate = tmp_path / "gate"
    _bash_cli(monkeypatch, f"echo first; while [ ! -e {gate} ]; do sleep 0.05; done; echo second")
    shown: list[tuple[str, bool]] = []

    def live(line):
        shown.append((line, gate.exists()))
        if line == "first\n":
            gate.touch()  # the step can only go on once its first line has been shown

    monkeypatch.setattr(runner, "_live", live)
    t0 = time.monotonic()
    outcome, _, output = runner._once(_local_step(10), _session(tmp_path), None, {}, runner.Clock())
    assert time.monotonic() - t0 < 8, "the first line wasn't shown until the step ended"
    assert shown == [("first\n", False), ("second\n", True)]
    assert output == "first\nsecond\n" and outcome.exit_code == 0


def test_a_remote_steps_output_is_shown_while_it_runs(tmp_path, monkeypatch):
    from cloudgpu.check import runner

    shown: list[str] = []
    monkeypatch.setattr(runner, "_live", shown.append)
    s = session_mod.load(_write(tmp_path, 'name = "t"\nconfig = "box"\n[[step]]\nid = "a"\n'
                                          'remote = "echo one; echo two >&2"\n'))
    outcome, _, output = runner._once(s.steps[0], s, runner.LocalBashTransport(tmp_path / "sb"), {}, runner.Clock())
    assert shown == ["one\n", "two\n"] and output == "one\ntwo\n" and outcome.status == "pass"


def test_a_polls_tries_are_not_shown_live(tmp_path, monkeypatch):
    from cloudgpu.check import runner

    shown: list[str] = []
    monkeypatch.setattr(runner, "_live", shown.append)
    s = session_mod.load(_write(tmp_path, 'name = "t"\nconfig = "box"\n[[step]]\nid = "a"\n'
                                          'poll = { remote = "echo try", every = "1s", within = "5s" }\n'))
    outcome, _, _ = runner.run_step(s.steps[0], s, runner.LocalBashTransport(tmp_path / "sb"), {}, FakeClock())
    assert outcome.status == "pass" and shown == []
    assert runner._live == shown.append  # put back after the poll


def test_run_shows_live_lines_indented_and_redacted(tmp_path, monkeypatch):
    from cloudgpu.check import runner

    monkeypatch.setenv("SOME_API_TOKEN", "s3cr3t-value")
    _bash_cli(monkeypatch, "echo token is s3cr3t-value")
    s = session_mod.load(_write(tmp_path, 'name = "t"\nconfig = "box"\n[[step]]\nid = "a"\nlocal = ["status"]\n'))
    monkeypatch.setattr(runner, "teardown", lambda *a: runner.Teardown(ok=True, detail="stub"))
    lines: list[str] = []
    runner.run(s, tmp_path / "out", echo=lambda t="", err=False: lines.append(t), clock=FakeClock())
    live = [ln for ln in lines if ln.startswith(runner.LIVE_PREFIX)]
    assert live and all("s3cr3t-value" not in ln for ln in live), lines
    assert runner._live is None


# --- phase02-v1 (+ v1b): Phase 0 and Phase 2 on an instance, two sessions ------------------------------------
#
# The real sessions/phase02-v1.toml and phase02-v1b.toml (v1b: section 14 on the second config, which lists its
# profiles). Each is dry-run through the CLI; every [[step]] must have a line-naming comment directly above it;
# then each runs in-process against FakeLambda as the phase46 sessions do (_phase46_run: config and profiles
# swapped for the fake's `box`, stop_on_fail cleared, instance tools stubbed to print-and-exit-0).

PHASE02 = {"v1": "p02.toml", "v1b": "p02-listed.toml"}
SESSIONS_DIR = Path(__file__).parent.parent / "sessions"

# What the fake can't express, so these steps fail on their want there (everything else not manual passes):
#  - remote steps that read a real instance (sealed venvs, cloudgpu-app's uid, systemd, journal, torch, node,
#    the npm probe, the marker refusal, a pip that hangs): their tools are stubs or absent here;
#  - `up`/`install`/`provision`/`status` wants that name installer and recovery output (phase stamps, the eight
#    steps' work, "Venv missing", "provisioning v2-probe again", a service failing) the fake never prints;
#  - Ctrl-C steps: the fake's `up` ends in seconds, before any Ctrl-C (`after` is raised here so that is certain);
#  - the guard firing (`autoterminate 0.1` terminates nothing on the fake), so s13-gone/-gone-again time out.
PHASE02_FAKE_PASSES = {
    "v1": {"s0-fresh-filesystem", "s0-no-instance", "s1-probe-comfyui", "s1-probe-ai-toolkit", "s4-status",
           "s4-install-comfyui", "s4-install-ai-toolkit", "s6-fix-unit", "s6-one-instance", "s7-venv-aside",
           "s7-rm-aside", "s9-rm-aitk-venv", "s10-rm-aitk-venv", "s10-rm-model", "s10-one-instance", "s13-arm",
           "s13-booted", "s13-one-instance", "s13-arm-again"},
    "v1b": {"s14-no-instance", "s14-one-instance"},
}


def _phase02_path(part):
    return SESSIONS_DIR / f"phase02-{part}.toml"


@pytest.mark.parametrize("part", PHASE02)
def test_phase02_v1_session_parses_and_dry_runs_clean(part):
    from click.testing import CliRunner

    from cloudgpu.cli import cli

    path = _phase02_path(part)
    result = CliRunner().invoke(cli, ["check", "--dry-run", str(path)])
    assert result.exit_code == 0, result.output
    assert "No problems found." in result.output
    s = session_mod.load(path)
    assert s.config == f"/Users/joshuahill/.otto/runs/16/artifacts/v2-probe-cfg/{PHASE02[part]}"
    assert s.delete_filesystem is (part == "v1b")  # v1 keeps v2p02 for v1b, which deletes it
    if part == "v1":
        assert s.profiles == ["/Users/joshuahill/.otto/runs/16/artifacts/v2-probe",
                              "/Users/joshuahill/.otto/runs/16/artifacts/v2-probe-aitk"]
        steps = {st.id: st for st in s.steps}
        # The prose's bare `up`s provision nothing: `-P ""` keeps the runner from adding the session's profiles.
        from cloudgpu.check import runner
        for sid in ("s4-up-bare", "s6-up-fails", "s7-up-rebuilds", "s13-up"):
            assert runner.local_argv(steps[sid], s)[:3] == ["up", "-P", ""], sid
        assert runner.local_argv(steps["s1-up"], s)[-1].endswith("/v2-probe,/Users/joshuahill/.otto/runs/16/artifacts/v2-probe-aitk")
        kinds = {st.kind for st in s.steps}
        assert {"local", "remote", "manual", "poll", "interrupt", "probe"} <= kinds
        # The boot Ctrl-C is last, so the runner's teardown `down` is what finds and terminates its instance.
        assert [st.kind for st in s.steps if st.kind != "manual"][-1] == "interrupt"
    else:
        assert s.profiles == []  # the config lists them: v1b's `up` has no -P
    # Never the person's own configs or profiles.
    body = "\n".join(line for line in path.read_text().splitlines() if not line.lstrip().startswith("#"))
    assert not re.search(r'"(small|lora|qwen-image|krea2)"|/small\b|configs/', body)


@pytest.mark.parametrize("part", PHASE02)
def test_phase02_v1_every_step_names_the_line_it_proves(part):
    # drive-flow.md "On-instance checks": a step without a line-naming comment directly above it proves nothing.
    path = _phase02_path(part)
    lines = path.read_text().splitlines()
    starts = [n for n, line in enumerate(lines) if line.strip() == "[[step]]"]
    assert len(starts) == len(session_mod.load(path).steps)
    bare = [lines[n + 1] for n in starts if n == 0 or not _LINE_COMMENT.match(lines[n - 1])]
    assert not bare, f"steps with no line-naming comment directly above: {bare}"
    # Only Phase 0, Phase 2 and R3 lines (or "none"), and one comment at the top for the teardown.
    named = {m.group(1) for line in lines if (m := re.match(r'^# (\S+) "', line))}
    assert all(re.fullmatch(r"0\.\d+(-fix)?|2\.\d|R3|none", n) for n in named), named
    top = lines[:starts[0]]
    if part == "v1":
        assert '# 0.8 "Ctrl-C a real `cloudgpu up -C <config>` while it waits for the instance to boot"' in top
    else:
        assert any(line.startswith('# none "teardown') for line in top)


@pytest.mark.parametrize("part", PHASE02)
def test_phase02_v1_runs_against_the_fake(tmp_path, monkeypatch, part):
    import dataclasses

    def edit(st):
        if st.kind == "interrupt":  # the fake's `up` ends first; never a race against a slow test machine
            return dataclasses.replace(st, after=600.0)
        if st.local and st.local[0] == "provision":  # the fake has no profiles: a fixed, missing one
            return dataclasses.replace(st, local=["provision", "-P", str(tmp_path / "no-such-profile")])
        # s11-image polls 36 x 5s for a PNG the fake never makes: it fails either way, without the 3 minutes.
        return _no_real_sleep(st, "s11-image", "sleep 5")

    s, rc, verdict, alive, filesystems = _phase46_run(tmp_path, monkeypatch, part,
                                                      session_path=_phase02_path(part), edit=edit)
    by_status: dict[str, set[str]] = {}
    for st in verdict["steps"]:
        by_status.setdefault(st["status"], set()).add(st["id"])
    manual = {st.id for st in s.steps if st.kind == "manual"}
    assert by_status.get("manual", set()) == manual
    assert by_status.get("pass", set()) == PHASE02_FAKE_PASSES[part], by_status
    assert "not-run" not in by_status, by_status
    reasons = [st.get("reason", "") for st in verdict["steps"] if st["status"] == "fail"]
    assert not any("raised" in r or "placeholder" in r.lower() or "no instance to run on" in r for r in reasons), reasons
    assert rc == 1
    assert verdict["teardown"]["ok"] is True, verdict["teardown"]
    assert not alive  # nothing left billing
    if part == "v1b":
        assert not filesystems  # the teardown deleted the session's own filesystem (v2p02 on a real run)
    else:
        assert filesystems  # v1 keeps it for v1b


# --- phase3-v8: phase3-v7 again, now that AI Toolkit's git requirement installs (4.4-vcs) -----------

PHASE3_V8 = Path(__file__).parent.parent / "sessions" / "phase3-v8.toml"


def test_phase3_v8_session_parses_and_dry_runs_clean():
    from cloudgpu.check import runner

    s = session_mod.load(PHASE3_V8)
    lines: list[str] = []
    assert runner.dry_run(s, echo=lambda t="", err=False: lines.append(t)) == 0, lines
    assert lines[-1] == "Nothing was launched. No problems found."
    assert s.name == "phase3-v8" and s.config.endswith("/sync-v8.toml") and s.delete_filesystem is True
    steps = {st.id: st for st in s.steps}
    assert steps["s1-up"].timeout == 90 * 60 and steps["s1-up"].want.exit == 0
    assert steps["s5-restore-from-v4-prefix"].kind == "manual"
    # Everything below the top comment is v8's own: no v7 filesystem, prefix or config is left.
    assert not re.search(r"v2sync7|v2probe-v7|sync-v7|phase3-v7", PHASE3_V8.read_text().split("\nname =")[1])
    # v7 is left as it was.
    assert session_mod.load(PHASE3_V7).config.endswith("/sync-v7.toml")


def _phase3_v8_up():
    return next(st for st in session_mod.load(PHASE3_V8).steps if st.id == "s1-up")


def test_phase3_v8_s1_up_wants_the_ai_toolkit_requirements_line():
    # 4.4-vcs: s1-up passes only if `up` got as far as AI Toolkit's requirements, as aitoolkit.py prints it.
    import io
    from contextlib import redirect_stderr

    from cloudgpu.check import runner
    from cloudgpu.remote import utils
    from cloudgpu.remote.apps import aitoolkit

    source = Path(aitoolkit.__file__).read_text()
    said = re.search(r'phase\("(Installing AI Toolkit requirements[^"]*)"\)', source).group(1)
    buf = io.StringIO()
    with redirect_stderr(buf):
        utils.phase(said)
    rest = "Setting up sync to b2:x\n0 restored, 5 with nothing in the bucket\nSync timer running.\n"
    up = _phase3_v8_up()
    assert runner.check_want(up, 0, rest + buf.getvalue()) == (True, ""), buf.getvalue()
    stamp_only = rest + ">>> [12:00:00Z +5s] Installing ComfyUI requirements...\n"
    assert runner.check_want(up, 0, stamp_only)[0] is False
    refused = rest + buf.getvalue() + "cloudgpu.remote.frozen.NotFrozen: diffusers @ git+https://x is not frozen\n"
    assert runner.check_want(up, 0, refused)[0] is False


def test_phase3_v8_s1_up_absent_matches_cloudgpus_lost_connection_message():
    # cli.py's own message when ssh drops during `up`'s install, built from its format string; v7's
    # '(?i)connection (was )?lost' never matched it, so a dropped connection read as just a failed exit.
    import ast

    from cloudgpu import cli
    from cloudgpu.check import runner

    tree = ast.parse(Path(cloudgpu.local.provisioning.__file__).read_text())
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            text = "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
            if text.startswith("Lost the ssh connection"):
                found.append(text)
    assert found, "cli.py no longer says 'Lost the ssh connection ...'"
    rest = ("Setting up sync to b2:x\n0 restored, 5 with nothing in the bucket\nSync timer running.\n"
            ">>> [12:00:00Z +5s] Installing AI Toolkit requirements...\n")
    up = _phase3_v8_up()
    assert runner.check_want(up, 0, rest) == (True, "")
    for fmt in found:
        message = fmt.replace("{}", "x", 1).replace("{}", "comfyui", 1).replace("{}", "255", 1).replace("{}", "y")
        ok, why = runner.check_want(up, 0, rest + message + "\n")
        assert ok is False, message
    # No step anywhere in v8 still has only the old pattern.
    for st in session_mod.load(PHASE3_V8).steps:
        pats = (st.want.absent if st.want else None) or []
        if "(?i)connection (was )?lost" in pats:
            assert "(?i)lost the ssh connection" in pats, st.id


def test_phase3_v8_every_step_names_the_line_it_proves():
    lines = PHASE3_V8.read_text().splitlines()
    starts = [n for n, line in enumerate(lines) if line.strip() == "[[step]]"]
    assert len(starts) == len(session_mod.load(PHASE3_V8).steps)
    bare = [lines[n + 1] for n in starts if n == 0 or not _LINE_COMMENT.match(lines[n - 1])]
    assert not bare, f"steps with no line-naming comment directly above: {bare}"
    assert '# 3.12 "down -C <cfg> -y --skip-sync --delete-filesystem"' in lines[:starts[0]]
    up = starts[[lines[n + 1] for n in starts].index('id = "s1-up"')]
    assert '# 4.4-vcs "a fresh up with AI Toolkit gets past Installing AI Toolkit requirements"' in lines[up - 4:up]


def _instances_as_the_runner_captures(monkeypatch, instances):
    # The runner reads `cloudgpu lambda instances` through a pipe: rich falls back to 80 columns there.
    import io

    from rich.console import Console

    from cloudgpu.local import display

    monkeypatch.delenv("COLUMNS", raising=False)
    buf = io.StringIO()
    monkeypatch.setattr(display, "console", Console(file=buf, width=80, force_terminal=False))
    display.show_instances(instances)
    return buf.getvalue()


def test_phase3_v8_gone_poll_waits_while_the_instance_is_live_and_stops_once_terminated(monkeypatch):
    # v7's s7-gone passed at once: at 80 columns the id was truncated, so `{instance_id}\W+(booting|...)`
    # never matched a live instance and "absent" held from the first poll.
    from cloudgpu.check import runner

    iid = "0920582c7ff041399e34823a0be62549"
    row = {"id": iid, "name": "cloudgpu-sync-v8-with-a-long-name", "instance_type": {"name": "gpu_1x_gh200"},
           "region": {"name": "us-east-3"}, "ip": "192.222.123.45"}
    other = {"id": "1" * 32, "name": "other", "status": "active", "instance_type": {"name": "gpu_1x_a10"},
             "region": {"name": "us-west-1"}, "ip": "10.0.0.1"}
    gone = next(st for st in session_mod.load(PHASE3_V8).steps if st.id == "s7-gone")
    patterns = [p.replace("{instance_id}", iid) for p in gone.poll.want.absent]
    for status in ("booting", "active", "unhealthy"):
        out = _instances_as_the_runner_captures(monkeypatch, [other, dict(row, status=status)])
        assert any(re.search(p, out) for p in patterns), (status, out)  # still there: the poll waits
    for status in ("terminating", "terminated"):
        out = _instances_as_the_runner_captures(monkeypatch, [other, dict(row, status=status)])
        assert not any(re.search(p, out) for p in patterns), (status, out)
    out = _instances_as_the_runner_captures(monkeypatch, [other])
    assert not any(re.search(p, out) for p in patterns), out


def test_phase3_v8_runs_against_the_fake(tmp_path, monkeypatch):
    import dataclasses

    # As v7's: the overrun step's 1m is 3s here. The fake's `up` installs no app, so prints neither the
    # installer phase stamp nor AI Toolkit's requirements line: both are dropped from s1-up here, and
    # test_phase3_v8_s1_up_wants_the_ai_toolkit_requirements_line covers them.
    def adapt(st):
        if st.id == "s1-overrun-timeout":
            return dataclasses.replace(st, timeout=3.0)
        if st.id == "s1-up":
            drop = [p for p in st.want.output if p.startswith(">>> \\[") or p.startswith("Installing AI Toolkit")]
            assert len(drop) == 2, st.want.output
            return dataclasses.replace(st, want=dataclasses.replace(
                st.want, output=[p for p in st.want.output if p not in drop]))
        return st

    rc, verdict, calls, wall = _run_phase3_against_the_fake(tmp_path, monkeypatch, "phase3-v8", "v2probe-v8", adapt)
    steps = {st["id"]: st for st in verdict["steps"]}
    assert rc == 0, [(st["id"], st.get("reason")) for st in verdict["steps"] if st["status"] == "fail"]
    assert {st["status"] for st in verdict["steps"]} == {"pass", "manual"}
    assert sum(st["status"] == "pass" for st in verdict["steps"]) == 25  # v7's steps, unchanged
    assert steps["s1-overrun-timeout"]["reason"].startswith("timed out after 3s, as wanted")
    assert steps["s1-after-timeout"]["status"] == "pass" and steps["s7-gone"]["status"] == "pass"
    assert wall < 300, f"the session took {wall:.0f}s: the overrun step ran on"
    assert verdict["teardown"]["ok"] is True, verdict["teardown"]
    assert any(" datasync restore" in c for c in calls) and any("--hours 0.1 " in c for c in calls)


def test_runner_captures_a_long_rich_message_from_a_local_step_on_one_line(monkeypatch, tmp_path):
    # Catches: rich wrapping at 80 columns in a local step's capture (the pipe isn't a terminal), which split
    # phase3-v8's restore count over two lines so its literal several-word pattern failed on a right `up`.
    import sys

    from cloudgpu.check import runner

    phrase = "0 restored, 5 with nothing in the bucket"
    message = ">>> restore copied from b2:cloudgpu-sync-bucket/v2probe/lambda-nfs-v2sync: " + phrase
    assert len(message) > 80 and message.index(phrase) < 80 < message.index(phrase) + len(phrase)
    monkeypatch.delenv("COLUMNS", raising=False)  # whatever width the child gets, the runner gives it
    monkeypatch.delenv("LINES", raising=False)
    # The step prints through cloudgpu's own console (display.info, as `up` reports), not click.
    script = "import sys; from cloudgpu.local import display; display.info(sys.argv[1])"
    monkeypatch.setattr(runner, "_cli_argv", lambda args: [sys.executable, "-c", script, message])
    s = session_mod.load(_write(tmp_path,
        'name = "wrap"\nconfig = "box"\n\n[[step]]\nid = "say"\nlocal = ["status"]\n'
        f"want = {{ exit = 0, output = ['{phrase}'] }}\ntimeout = \"1m\"\n"))
    outcome, _, output = runner._once(s.steps[0], s, None, {}, runner.Clock())
    assert message in output.splitlines(), output
    assert outcome.status == "pass", (outcome.reason, output)


# --- phase3-v10: phase3-v9 with s1-markers and s7-gone fixed, plus 3.4 timer-on, 3.13 lsf and 8.4's guard --

PHASE3_V10 = Path(__file__).parent.parent / "sessions" / "phase3-v10.toml"
PHASE3_V9 = Path(__file__).parent.parent / "sessions" / "phase3-v9.toml"

# v9's transcripts/13-s1-markers.txt (check-runs/phase3-v9-20261206T202817Z), the output its want rejected.
V9_MARKERS_TRANSCRIPT = """\
ls: cannot access '/lambda/nfs/v2sync9/apps/*/venv/.cloudgpu-app-shared': No such file or directory
ls: cannot access '/lambda/nfs/v2sync9/venvs/*/.cloudgpu-app-shared': No such file or directory
-rw-r--r-- 1 root cloudgpu-app 0 Dec  6 20:58 /lambda/nfs/v2sync9/apps/ai-toolkit/.cloudgpu-app-shared
-rw-r--r-- 1 root cloudgpu-app 0 Dec  6 20:36 /lambda/nfs/v2sync9/apps/comfyui/.cloudgpu-app-shared
"""

# What v10's `ls -la` prints on a filesystem as 4.4 leaves it: service.py installs the app markers root,
# group cloudgpu-app; seal_venv installs .cloudgpu-sealed as the installer (ubuntu) with its own group.
V10_MARKERS_44 = """\
-rw-r--r-- 1 root   cloudgpu-app 0 Dec  6 20:58 /lambda/nfs/v2sync10/apps/ai-toolkit/.cloudgpu-app-shared
-rw-r--r-- 1 root   cloudgpu-app 0 Dec  6 20:36 /lambda/nfs/v2sync10/apps/comfyui/.cloudgpu-app-shared
-rw-r--r-- 1 ubuntu ubuntu       0 Dec  6 20:50 /lambda/nfs/v2sync10/venvs/x64/comfyui/.cloudgpu-sealed
-rw-r--r-- 1 ubuntu ubuntu       0 Dec  6 21:05 /lambda/nfs/v2sync10/venvs/x64/ai-toolkit/.cloudgpu-sealed
"""


def _v10_step(step_id, path=PHASE3_V10):
    return next(st for st in session_mod.load(path).steps if st.id == step_id)


def test_phase3_v10_session_parses_and_dry_runs_clean():
    from cloudgpu.check import runner

    s = session_mod.load(PHASE3_V10)
    lines: list[str] = []
    assert runner.dry_run(s, echo=lambda t="", err=False: lines.append(t)) == 0, lines
    assert lines[-1] == "Nothing was launched. No problems found."
    assert s.name == "phase3-v10" and s.config.endswith("/sync-v10.toml") and s.delete_filesystem is True
    ids = [st.id for st in s.steps]
    # 3.13's lsf and 8.4's guard after s1-up; 3.4's timer-on pair after s2's syncs, before s3 stops the timer.
    assert ids.index("s1-up") < ids.index("s1-lsf-empty") < ids.index("s1-guard-activity") < ids.index("s1-guard-log")
    assert ids.index("s2-plant-and-sync") < ids.index("s2-status-synced") < ids.index("s2-last-success") < ids.index("s3-stop-timer")
    assert not re.search(r"v2sync9|v2probe-v9|sync-v9|phase3-v9", PHASE3_V10.read_text().split("\nname =")[1])
    assert session_mod.load(PHASE3_V9).config.endswith("/sync-v9.toml")  # v9 left as it was


def test_phase3_v10_every_step_names_the_line_it_proves():
    lines = PHASE3_V10.read_text().splitlines()
    starts = [n for n, line in enumerate(lines) if line.strip() == "[[step]]"]
    assert len(starts) == len(session_mod.load(PHASE3_V10).steps)
    bare = [lines[n + 1] for n in starts if n == 0 or not _LINE_COMMENT.match(lines[n - 1])]
    assert not bare, f"steps with no line-naming comment directly above: {bare}"
    above = {lines[n + 1]: lines[n - 1] for n in starts}
    assert above['id = "s1-lsf-empty"'] == '# 3.13 "up onto a fresh, empty B2 prefix"'
    for sid in ("s1-guard-activity", "s1-guard-log"):
        assert above[f'id = "{sid}"'] == '# 8.4 "after up installs both apps and arms the idle guard"'
    for sid in ("s2-status-synced", "s2-last-success"):
        assert above[f'id = "{sid}"'] == ('# 3.4 "cloudgpu status on a synced instance shows the remote, interval, '
                                          'timer state and a last sync time"')


def test_phase3_v10_s1_markers_wants_44s_layout_and_rejects_v9s_transcript():
    # v9's want (shared markers root root, a shared marker in venvs/) failed a right 4.4 instance; v10's must
    # pass 4.4's layout and fail what v9's run printed (no sealed venvs listed, `ls` errors).
    from cloudgpu.check import runner

    v10, v9 = _v10_step("s1-markers"), _v10_step("s1-markers", PHASE3_V9)
    assert runner.check_want(v10, 0, V10_MARKERS_44) == (True, "")
    assert runner.check_want(v10, 2, V9_MARKERS_TRANSCRIPT)[0] is False
    assert runner.check_want(v10, 0, V9_MARKERS_TRANSCRIPT)[0] is False  # even had ls exited 0
    assert runner.check_want(v9, 0, V10_MARKERS_44)[0] is False  # the bug v9 hit
    # A sealed marker cloudgpu-app could have planted (its owner or group) doesn't count as sealed.
    planted = V10_MARKERS_44.replace("ubuntu ubuntu       0 Dec  6 20:50", "cloudgpu-app cloudgpu-app 0 Dec  6 20:50")
    assert runner.check_want(v10, 0, planted)[0] is False
    # An app marker still root root (before 4.4's -g cloudgpu-app) fails.
    assert runner.check_want(v10, 0, V10_MARKERS_44.replace("root   cloudgpu-app", "root   root", 1))[0] is False
    # Its command lists only the paths 4.4 means to exist.
    assert "venv/.cloudgpu-app-shared" not in v10.remote and "venvs/*/.cloudgpu-app-shared" not in v10.remote


def test_phase3_v10_s1_markers_matches_where_the_code_puts_the_markers():
    # The want's paths and owners come from the code: SEALED_MARKER at the venv's top, seal_venv's `install -o
    # <installer> -g <its group>`, and service.py's app marker with `-g cloudgpu-app`.
    from cloudgpu.remote import service, utils

    assert utils.SEALED_MARKER == ".cloudgpu-sealed" and utils.LEGACY_SHARED_MARKER == ".cloudgpu-app-shared"
    source = Path(service.__file__).read_text()
    assert re.search(r'"-o", user\.pw_name, "-g", group, "/dev/null",\s*os\.path\.join\(venv_dir, SEALED_MARKER\)', source)
    # The app marker: `sudo install` with no -o (so root), group APP_USER.
    assert utils.APP_USER == "cloudgpu-app"
    assert re.search(r'"sudo", "install", "-m", "644", "-g", APP_USER, "/dev/null",\s*os\.path\.join\(path, SHARED_MARKER\)', source)


def _gone_matches(step, iid, out):
    return any(re.search(p.replace("{instance_id}", iid), out) for p in step.poll.want.absent)


def test_phase3_v10_gone_poll_waits_through_terminating_and_stops_once_absent_or_terminated(monkeypatch):
    # v9's s7-gone held while Lambda still listed the instance `terminating`, so s8-up-again was refused.
    iid = "bb36dbc271814cc3b637a78a17a3fa6d"
    row = {"id": iid, "name": "sync-v10", "instance_type": {"name": "gpu_1x_a100_sxm4"},
           "region": {"name": "asia-south-1"}, "ip": "130.210.75.97"}
    other = {"id": "1" * 32, "name": "other", "status": "active", "instance_type": {"name": "gpu_1x_a10"},
             "region": {"name": "us-west-1"}, "ip": "10.0.0.1"}
    v10, v9 = _v10_step("s7-gone"), _v10_step("s7-gone", PHASE3_V9)
    terminating = _instances_as_the_runner_captures(monkeypatch, [other, dict(row, status="terminating")])
    assert not _gone_matches(v9, iid, terminating)  # v9's until held here: the bug
    for status in ("booting", "active", "unhealthy", "terminating"):
        out = _instances_as_the_runner_captures(monkeypatch, [other, dict(row, status=status)])
        assert _gone_matches(v10, iid, out), (status, out)  # the poll keeps waiting
    for instances in ([other], [other, dict(row, status="terminated")]):
        out = _instances_as_the_runner_captures(monkeypatch, instances)
        assert not _gone_matches(v10, iid, out), out  # gone: the poll holds
    assert v10.within == 40 * 60


def test_phase3_v10_guard_steps_match_what_arm_writes_and_the_guard_logs(monkeypatch, capsys):
    # 8.4: s1-guard-activity's patterns against json.dumps of the `activity` arm writes (the app registry),
    # and s1-guard-log's against the guard's own `activity:` line for an idle instance with both apps.
    import json as _json

    from cloudgpu.check import runner
    from cloudgpu.remote import autoterminate as at

    activity = at.app_activity()
    assert set(activity) == {"comfyui", "ai-toolkit"}, activity
    printed = _json.dumps(activity) + "\nidle_terminate_minutes: 150.0\n"
    assert runner.check_want(_v10_step("s1-guard-activity"), 0, printed) == (True, "")
    broken = _json.dumps({**activity, "comfyui": ["read_comfy"]}) + "\nidle_terminate_minutes: 150.0\n"
    assert runner.check_want(_v10_step("s1-guard-activity"), 0, broken)[0] is False

    log_step = _v10_step("s1-guard-log").poll
    monkeypatch.setattr(at, "read_gpu", lambda: at.Reading(at.IDLE, "utilisation 0% (at most 10%)"))
    monkeypatch.setattr(at, "read_comfyui", lambda: at.Reading(at.IDLE, "queue empty"))
    monkeypatch.setattr(at, "read_aitoolkit", lambda d: at.Reading(at.IDLE, "no job running"))
    at._read_logged({"activity": activity, "persistent_dir": "/lambda/nfs/x"})
    logged = capsys.readouterr().err
    assert runner.check_want(log_step, 0, logged) == (True, ""), logged
    # A conf naming a reader autoterminate.py doesn't have reads unknown, and the step fails on it.
    at._read_logged({"activity": {**activity, "comfyui": ["read_comfy"]}, "persistent_dir": "/lambda/nfs/x"})
    assert runner.check_want(log_step, 0, capsys.readouterr().err)[0] is False


def test_phase3_v10_runs_against_the_fake(tmp_path, monkeypatch):
    import dataclasses

    sandbox = tmp_path / "out" / "remote-sandbox"
    # As v8's, plus: the instance's /etc/cloudgpu and /var/lib/cloudgpu-sync are the sandbox's (the stub sudo
    # runs only sandbox paths), the remote rclone lists nothing, the stub ls shows app markers root root, the
    # fake's `up` installs no app (status lists none) and its sync remote is b2:bkt/small.
    def adapt(st):
        if st.id == "s1-overrun-timeout":
            return dataclasses.replace(st, timeout=3.0)
        if st.id == "s1-up":
            drop = [p for p in st.want.output if p.startswith(">>> \\[") or p.startswith("Installing AI Toolkit")]
            assert len(drop) == 2, st.want.output
            return dataclasses.replace(st, want=dataclasses.replace(
                st.want, output=[p for p in st.want.output if p not in drop]))
        if st.id in ("s1-lsf-empty", "s1-guard-activity", "s2-last-success"):
            cmd = (st.remote.replace("/etc/cloudgpu/", f"{sandbox}/etc/cloudgpu/")
                   .replace("/var/lib/cloudgpu-sync/", f"{sandbox}/var/lib/cloudgpu-sync/")
                   .replace("sudo rclone --config", "true"))
            return dataclasses.replace(st, remote=cmd)
        if st.id == "s1-status-json":  # the fake's `up` installs no app, so status lists none
            return dataclasses.replace(st, want=dataclasses.replace(
                st.want, output=[p for p in st.want.output if '"apps"' not in p]))
        if st.id == "s2-status-synced":  # the fake's sync remote is b2:bkt/small
            return dataclasses.replace(st, want=dataclasses.replace(
                st.want, output=[p.replace("v2probe-v10", "small") for p in st.want.output]))
        if st.id == "s1-markers":
            return dataclasses.replace(st, want=dataclasses.replace(
                st.want, output=[p.replace("root +cloudgpu-app", "root +root") for p in st.want.output]))
        return st

    from cloudgpu.remote import autoterminate as at
    etc = sandbox / "etc" / "cloudgpu"
    etc.mkdir(parents=True)
    (etc / "datasync.json").write_text(json.dumps({"remote": "b2probe:bkt/v2probe-v10"}))
    (etc / "autoterminate.json").write_text(json.dumps(
        {"api_key": DUMMY_KEY, "idle_terminate_minutes": 150.0, "activity": at.app_activity()}))
    (sandbox / "var" / "lib" / "cloudgpu-sync").mkdir(parents=True)
    (sandbox / "var" / "lib" / "cloudgpu-sync" / "last-success").write_text("2026-12-06T21:00:00Z\n")

    rc, verdict, calls, wall = _run_phase3_against_the_fake(tmp_path, monkeypatch, "phase3-v10", "v2probe-v10", adapt)
    steps = {st["id"]: st for st in verdict["steps"]}
    assert rc == 0, [(st["id"], st.get("reason")) for st in verdict["steps"] if st["status"] == "fail"]
    assert {st["status"] for st in verdict["steps"]} == {"pass", "manual"}
    assert sum(st["status"] == "pass" for st in verdict["steps"]) == 31  # v9's 26 (v8's 25 and s1-status-json) and v10's five new steps
    for sid in ("s1-lsf-empty", "s1-guard-activity", "s1-guard-log", "s1-markers", "s2-status-synced",
                "s2-last-success", "s7-gone", "s8-up-again", "s8-guard-log"):
        assert steps[sid]["status"] == "pass", (sid, steps[sid])
    assert verdict["teardown"]["ok"] is True, verdict["teardown"]


# --- phase02-v2: every open Phase 0/2 line in one run, with check-runs-1207-read.md section 6's fixes ----------
#
# sessions/phase02-v2.toml, made from phase02-v1.toml (kept as it was). No part b: 2.1 is ticked. Its second probe
# profile, sessions/v2-probe-pin, pins ComfyUI-KJNodes so provisioning really runs git in the node (the hook test).

PHASE02_V2 = SESSIONS_DIR / "phase02-v2.toml"
PROBE_PIN = SESSIONS_DIR / "v2-probe-pin"
INSTANCE_CHECKS = Path("/Users/joshuahill/.otto/runs/16/artifacts/instance-checks.md")

# What the fake can't express, so these steps fail on their want there; every other non-manual step passes:
#  - remote steps that read a real instance (sealed venvs, cloudgpu-app, ps, systemd, journal, git, torch, pgrep,
#    the probes, the pip that hangs): their tools are stubs or absent here;
#  - `up`/`install`/`provision`/`status` wants that name installer, recovery and provisioning output (phase stamps,
#    "Venv missing", "provisioning v2-probe again", a service failing, the billing sentence) the fake never prints;
#  - Ctrl-C steps: the fake's `up` ends in seconds, before any Ctrl-C (`after` is raised here so that is certain);
#  - the guard firing (`autoterminate 0.1` terminates nothing on the fake), so s13-gone/-gone-again time out.
PHASE02_V2_FAKE_PASSES = {
    "s0-fresh-filesystem", "s0-no-instance", "s1-probe-comfyui", "s4-install-comfyui", "s6-fix-unit",
    "s9-rm-aitk-venv", "s10-rm-aitk-venv", "s10-rm-model", "s10-one-instance", "s12-up", "s13-arm",
    "s13-one-instance", "s13-arm-again",
}


def _v2_steps():
    return {st.id: st for st in session_mod.load(PHASE02_V2).steps}


def test_phase02_v2_session_parses_and_dry_runs_clean():
    from click.testing import CliRunner

    from cloudgpu.check import runner
    from cloudgpu.cli import cli

    result = CliRunner().invoke(cli, ["check", "--dry-run", str(PHASE02_V2)])
    assert result.exit_code == 0, result.output
    assert "No problems found." in result.output
    s = session_mod.load(PHASE02_V2)
    assert s.name == "phase02-v2"
    assert s.config == "/Users/joshuahill/.otto/runs/16/artifacts/v2-probe-cfg/p02.toml"
    assert s.profiles == ["/Users/joshuahill/.otto/runs/16/artifacts/v2-probe",
                          "/Users/joshuahill/.otto/runs/16/artifacts/v2-probe-aitk"]
    assert s.delete_filesystem is True  # no part b: the session's own v2p02 goes at the end
    steps = {st.id: st for st in s.steps}
    for sid in ("s4-up-bare", "s6-up-fails", "s8-up-rebuilds", "s13-up", "s13-up-after-setup"):
        assert runner.local_argv(steps[sid], s)[:3] == ["up", "-P", ""], sid
    # The boot Ctrl-C is last, so the runner's teardown `down` is what finds and terminates its instance.
    assert [st.kind for st in s.steps if st.kind != "manual"][-1] == "interrupt"
    # Never the person's own configs or profiles; v1 left as it was.
    body = "\n".join(line for line in PHASE02_V2.read_text().splitlines() if not line.lstrip().startswith("#"))
    assert not re.search(r'"(small|lora|qwen-image|krea2)"|/small\b|configs/', body)
    assert session_mod.load(_phase02_path("v1")).name == "phase02-v1"
    assert not (SESSIONS_DIR / "phase02-v2b.toml").exists()


def test_phase02_v2_every_step_names_the_line_it_proves():
    # drive-flow.md "On-instance checks": a step without a line-naming comment directly above it proves nothing.
    lines = PHASE02_V2.read_text().splitlines()
    starts = [n for n, line in enumerate(lines) if line.strip() == "[[step]]"]
    assert len(starts) == len(session_mod.load(PHASE02_V2).steps)
    bare = [lines[n + 1] for n in starts if n == 0 or not _LINE_COMMENT.match(lines[n - 1])]
    assert not bare, f"steps with no line-naming comment directly above: {bare}"
    named = [(m.group(1), m.group(2)) for line in lines if (m := re.match(r'^# (\S+) "([^"]+)"', line))]
    assert all(re.fullmatch(r"0\.\d+(-fix2?)?|2\.\d(-fix)?|R3", item) for item, _ in named), named
    # The three reruns the spec names each have a step.
    items = {item for item, _ in named}
    assert {"0.7-fix2", "2.2-fix", "2.3-fix"} <= items
    top = lines[:starts[0]]
    assert '# 0.8 "Ctrl-C a real `cloudgpu up -C <config>` while it waits for the instance to boot"' in top
    if INSTANCE_CHECKS.exists():  # the driver's machine: each quote is the line's own words, exactly
        text = INSTANCE_CHECKS.read_text()
        missing = [(item, words) for item, words in named if words not in text]
        assert not missing, missing


def test_phase02_v2_gone_polls_refuse_a_terminating_listing(monkeypatch):
    # v1's s13-gone held while Lambda still listed the instance `terminating`, so s13-ctrl-c-boot was refused.
    iid = "6736335b0a1e4c2d9f8e7d6c5b4a3921"
    row = {"id": iid, "name": "p02", "instance_type": {"name": "gpu_1x_a100"},
           "region": {"name": "us-south-2"}, "ip": "68.209.105.196"}
    other = {"id": "1" * 32, "name": "other", "status": "active", "instance_type": {"name": "gpu_1x_a10"},
             "region": {"name": "us-west-1"}, "ip": "10.0.0.1"}
    v1 = next(st for st in session_mod.load(_phase02_path("v1")).steps if st.id == "s13-gone")
    terminating = _instances_as_the_runner_captures(monkeypatch, [dict(row, status="terminating")])
    assert not re.search(v1.poll.want.absent[0], terminating)  # v1's until held here: the bug
    steps = _v2_steps()
    for sid in ("s13-gone", "s13-gone-again"):
        step = steps[sid]
        for status in ("booting", "active", "unhealthy", "terminating"):
            out = _instances_as_the_runner_captures(monkeypatch, [other, dict(row, status=status)])
            assert _gone_matches(step, iid, out), (sid, status, out)  # keeps waiting
        for instances in ([other], [other, dict(row, status="terminated")]):
            out = _instances_as_the_runner_captures(monkeypatch, instances)
            assert not _gone_matches(step, iid, out), (sid, out)  # gone: the poll holds
        assert step.within >= 40 * 60


def test_phase02_v2_session_fixes_from_the_read():
    from cloudgpu.check import runner
    from cloudgpu.local import up_flow

    steps = _v2_steps()
    ids = list(steps)
    # s2-services-as-app: a wide user column; v1's cut name fails, the whole name passes.
    svc = steps["s2-services-as-app"]
    assert "ps -o user:20=,args=" in svc.remote
    ok = ("cloudgpu-app         /lambda/nfs/v2p02/venvs/x64/comfyui/bin/python3 /lambda/nfs/v2p02/apps/comfyui/main.py\n"
          "cloudgpu-app         node /lambda/nfs/v2p02/apps/ai-toolkit/ui/node_modules/.bin/next start\n")
    assert runner.check_want(svc, 0, ok) == (True, "")
    cut = ok.replace("cloudgpu-app        ", "cloudgp+")
    assert runner.check_want(svc, 0, cut)[0] is False
    # s6-install-fails: no Traceback want any more.
    assert not any("Traceback" in p for p in steps["s6-install-fails"].want.absent)
    # s6-up-fails: the 2.3-fix sentence, naming this instance, once.
    iid = "6736335b0a1e4c2d9f8e7d6c5b4a3921"
    upf = runner.fill_placeholders(steps["s6-up-fails"], {"instance_id": iid})
    head = ("ERR Failed to recover comfyui: Service 'comfyui' didn't stay up after starting: activating/auto-restart, "
            "restarts: 3 in 10s. Last journal lines:\n  ...\nRecovery failed (exit code 1)\n")
    good = head + up_flow._still_billing("p02", iid) + "\nStep 4/8 stopped after 2m22s.\n"
    assert runner.check_want(upf, 1, good) == (True, "")
    assert runner.check_want(upf, 1, head + "Step 4/8 stopped after 2m22s.\n")[0] is False  # v1's output
    assert runner.check_want(upf, 1, good + up_flow._still_billing("p02", iid) + "\n")[0] is False  # twice
    assert runner.check_want(upf, 1, head + up_flow._still_billing("p02", "f" * 32) + "\n")[0] is False
    # Bug D: straight after the install Ctrl-C, pip under ubuntu; fails naming one that is still running.
    assert ids[ids.index("s10-ctrl-c-install") + 1] == "s10-pip-after-ctrl-c"
    d = steps["s10-pip-after-ctrl-c"]
    assert "pgrep -a -u ubuntu -f '[p]ip install'" in d.remote
    assert runner.check_want(d, 0, "installer pgrep exit=1\n") == (True, "")
    running = "41234 /lambda/nfs/v2p02/venvs/x64/ai-toolkit/bin/python -m pip install -r reqs.txt\ninstaller pgrep exit=0\n"
    assert runner.check_want(d, 0, running)[0] is False
    # s12-nothing-left looks under ubuntu too.
    assert "-u cloudgpu-app,ubuntu" in steps["s12-nothing-left"].remote
    assert runner.check_want(steps["s12-nothing-left"], 0, "sleep pgrep exit=1\ninstaller pgrep exit=1\n") == (True, "")
    assert runner.check_want(steps["s12-nothing-left"], 0, "5150 sleep 3000\nsleep pgrep exit=0\ninstaller pgrep exit=1\n")[0] is False
    # s8 (0.7-fix2): ComfyUI running first; the rebuild, CUDA torch, the service and no .nfs* after.
    assert ids.index("s8-break-torch") < ids.index("s8-up-rebuilds") < ids.index("s8-torch-and-mark")
    assert "Device or resource busy" in steps["s8-up-rebuilds"].want.absent
    assert "^nfs leftovers: 0$" in steps["s8-torch-and-mark"].want.output
    # s13-up (2.2-fix) follows the boot Ctrl-C, so it waits for that new instance and must get through step 2.
    assert ids.index("s13-gone") < ids.index("s13-ctrl-c-boot") == ids.index("s13-up") - 1
    assert "Cannot connect" in steps["s13-up"].want.absent and "Step 2/8 done in" in steps["s13-up"].want.output
    # Ctrl-C windows moved from v1's step timings (v1: 75 s landed in step 4, 20 s would too).
    assert steps["s10-ctrl-c-install"].after == 120
    assert 165 <= steps["s10-ctrl-c-provision"].after <= 200
    assert steps["s13-ctrl-c-setup"].after <= 6


def test_phase02_v2_pinned_probe_profile_really_moves_the_node():
    # v1's hook never fired: KJNodes unpinned, so provisioning left it alone. v2-probe-pin pins it to an older
    # commit; s4-provision-pin must name that profile and want the move, and the survey wants the hook's probe.
    steps = _v2_steps()
    prov = steps["s4-provision-pin"]
    assert prov.local[:2] == ["provision", "-P"] and prov.local[2].endswith("/cloudgpu/sessions/v2-probe-pin")
    rev = re.search(r'custom_node\("https://github.com/kijai/ComfyUI-KJNodes", rev="([0-9a-f]{40})"\)',
                    (PROBE_PIN / "provision.py").read_text()).group(1)
    assert any(rev[:8] in p and "moving custom node ComfyUI-KJNodes" in p for p in prov.want.output)
    assert '^KJNodes HEAD ' + rev[:8] in steps["s4-probe-survey"].want.output
    assert any("probe-cnhook" in p for p in steps["s4-probe-survey"].want.output)
    ids = list(steps)
    assert ids.index("s3-plant-app-writable") < ids.index("s4-provision-pin") < ids.index("s4-probe-survey")
    # Its comfylib is cloudgpu's template, unchanged (v1's stale copy would have failed provisioning).
    template = Path(__file__).parent.parent / "src/cloudgpu/templates/comfyui/comfylib.py"
    assert (PROBE_PIN / "comfylib.py").read_text() == template.read_text()
    from cloudgpu.local import profiles
    prof = profiles.load_profile(str(PROBE_PIN))
    assert prof["name"] == "v2-probe-pin" and prof["apps"] == ["comfyui"]


def test_phase02_v2_runs_against_the_fake(tmp_path, monkeypatch):
    import dataclasses

    def edit(st):
        if st.kind == "interrupt":  # the fake's `up` ends first; never a race against a slow test machine
            return dataclasses.replace(st, after=600.0)
        if st.local and st.local[0] == "provision":  # the fake has no profiles: a fixed, missing one
            return dataclasses.replace(st, local=["provision", "-P", str(tmp_path / "no-such-profile")])
        st = _no_real_sleep(st, "s10-pip-settled", "sleep 10")
        return _no_real_sleep(st, "s11-image", "sleep 5")

    s, rc, verdict, alive, filesystems = _phase46_run(tmp_path, monkeypatch, "v2", session_path=PHASE02_V2, edit=edit)
    by_status: dict[str, set[str]] = {}
    for st in verdict["steps"]:
        by_status.setdefault(st["status"], set()).add(st["id"])
    assert by_status.get("manual", set()) == {st.id for st in s.steps if st.kind == "manual"}
    assert by_status.get("pass", set()) == PHASE02_V2_FAKE_PASSES, by_status
    assert "not-run" not in by_status, by_status
    reasons = [st.get("reason", "") for st in verdict["steps"] if st["status"] == "fail"]
    assert not any("raised" in r or "placeholder" in r.lower() or "no instance to run on" in r for r in reasons), reasons
    assert rc == 1
    assert verdict["teardown"]["ok"] is True, verdict["teardown"]
    assert not alive and not filesystems  # nothing left billing; the session's own filesystem deleted
