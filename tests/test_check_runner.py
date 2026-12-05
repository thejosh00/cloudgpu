"""`cloudgpu check` (gpu-check-runner M1), end to end against the fake Lambda.

Remote steps run through the test-only transport (CLOUDGPU_TEST_CHECK_TRANSPORT=local-bash):
local bash in a sandbox dir, so `want` matching, transcripts and teardown are tested for real.
"""

from __future__ import annotations

import json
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


def test_ssh_shim_parses_forwards_L_spec_N_host(tmp_path):
    """Catches: the shim skipping `-L spec -N host` two at a time, so it loses the host (plan §3)."""
    log = tmp_path / "shim-calls.jsonl"
    with FakeLambda() as fake:
        result = run_cloudgpu(fake, tmp_path, ["forward", "-C", "box", "-p", "8188"], state=FORWARD_STATE,
                              timeout=30, interrupt_when=lambda: log.exists() and log.read_text().strip() != "")
    assert "Traceback" not in result.output, result.output
    assert result.shim_calls, result.output
    call = result.shim_calls[0]
    assert call["host"] == "ubuntu@192.0.2.1", call
    assert call["command"] == ""
    assert call["forwards"] == ["8188:localhost:8188"]


class _App:
    """A local HTTP server standing in for the app on the instance (the shim forwards to this machine)."""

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

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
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
