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


# --- teardown: waiting for a terminating instance to go (46-runner-fix) ----------------------

# `down` is done once Lambda shows the instance `terminating`; with delete_filesystem = false nothing else waits.
KEEP_FS = ('name = "t"\nconfig = "box"\n[teardown]\ndelete_filesystem = false\n'
           '[[step]]\nid = "up"\nlocal = ["up"]\nwant = { exit = 0 }\n')


def test_teardown_waits_for_a_terminating_instance_to_go(tmp_path):
    with FakeLambda(terminating_reads=6) as fake:
        result = _check(fake, tmp_path, KEEP_FS, pace=1000)
        assert fake.alive() == []
    assert result.returncode == 0, result.output
    td = _verdict(tmp_path)["teardown"]
    assert td["ok"] is True and td["still_billing"] == [], td
    assert "fake-instance-1 was terminating, and went after" in td["detail"]
    assert "TEARDOWN" not in result.output
    assert "Instance fake-instance-1 is terminating: waiting for Lambda to show it gone" in result.output
    said = (tmp_path / "out" / "transcripts" / "teardown.txt").read_text()
    note, downs_output = said.split("--- output ---")
    assert "went after" in note
    assert "Termination requested" in downs_output and "waiting for Lambda" not in downs_output


def test_teardown_waits_when_only_the_filesystem_listing_still_shows_it_terminating(tmp_path):
    with FakeLambda(listed_terminating_reads=6) as fake:
        result = _check(fake, tmp_path, KEEP_FS, pace=1000)
    assert result.returncode == 0, result.output
    td = _verdict(tmp_path)["teardown"]
    assert td["ok"] is True and td["still_billing"] == [], td
    assert "went after" in td["detail"]


def test_ctrl_c_during_the_wait_ends_it_and_still_reports(tmp_path):
    import math
    import time

    with FakeLambda(terminating_reads=math.inf) as fake:
        last = {"requests": 0, "at": 0.0}

        def waiting():  # down is done and the runner has gone quiet: it is in its 30 s sleep
            if len(fake.requests) != last["requests"]:
                last.update(requests=len(fake.requests), at=time.monotonic())
            polled = [m for m, p in fake.requests if p.endswith("/fake-instance-1")]
            asked = fake.count("POST", "/terminate")
            return bool(asked) and len(polled) >= 3 and time.monotonic() - last["at"] > 3

        t0 = time.monotonic()
        result = _check(fake, tmp_path, KEEP_FS, interrupt_when=waiting, interrupt_group=True, timeout=100)
        assert time.monotonic() - t0 < 60  # the bound is 90 minutes
    assert result.returncode == 3, result.output
    td = _verdict(tmp_path)["teardown"]
    assert td["ok"] is False and "Ctrl-C ended the wait" in td["detail"], td
    assert "status 'terminating'" in td["still_billing"][0]
    assert "TEARDOWN NOT CONFIRMED" in result.output
    assert re.search(r"^teardown +FAIL", result.output, re.M)  # the table
    assert "Ctrl-C ended the wait" in (tmp_path / "out" / "transcripts" / "teardown.txt").read_text()


def test_ctrl_c_during_down_does_not_cut_it_short(tmp_path):
    import threading
    import time

    in_down = threading.Event()
    with FakeLambda(terminating_reads=4) as fake:
        def slow_first_read_after_terminate(path):
            if path.endswith("/fake-instance-1") and not in_down.is_set() and fake.count("POST", "/terminate"):
                in_down.set()  # `down` is confirming: the Ctrl-C comes now
                time.sleep(2)

        fake.on_get = slow_first_read_after_terminate
        result = _check(fake, tmp_path, KEEP_FS, interrupt_when=in_down.is_set, interrupt_group=True, pace=10)
    assert result.returncode == 0, result.output
    td = _verdict(tmp_path)["teardown"]
    assert td["ok"] is True and "went after" in td["detail"], td
    assert "Termination requested" in (tmp_path / "out" / "transcripts" / "teardown.txt").read_text()


def _stand_ins_for_teardown(fake, monkeypatch, down="echo Termination requested."):
    """Point this process at the fake, at full pace, with `down` a stand-in: the test has already put the
    instances in the state `down` leaves."""
    from cloudgpu.local import configs, liveness

    monkeypatch.setenv("CLOUDGPU_TEST_LAMBDA_API_BASE", fake.base_url)
    monkeypatch.setenv("LAMBDA_API_KEY", DUMMY_KEY)
    monkeypatch.delenv("CLOUDGPU_TEST_LAMBDA_PACE", raising=False)
    monkeypatch.setattr(liveness, "RETRY_DELAYS_SECONDS", (0, 0))
    monkeypatch.setattr(configs, "load_state", lambda name: {"instance_id": "fake-instance-1"})
    monkeypatch.setattr(configs, "load_config", lambda name: {"filesystem": "box-fs"})
    _bash_cli(monkeypatch, down)


def _teardown_in_process(fake, tmp_path, monkeypatch, **stand_ins):
    """The real teardown on a fake clock. Returns (Teardown, the lines it said, the clock)."""
    from cloudgpu.check import runner

    _stand_ins_for_teardown(fake, monkeypatch, **stand_ins)
    clock = FakeClock()
    lines: list[str] = []
    td = runner.teardown(_session(tmp_path), tmp_path / "out", lambda s: s,
                         lambda t="", err=False: lines.append(t), clock)
    return td, lines, clock


BOUND = 90 * 60  # seconds: the item's, on purpose not read from the code


def test_an_instance_terminating_past_the_bound_is_reported_as_that(tmp_path, monkeypatch):
    import math

    with FakeLambda(terminating_reads=math.inf) as fake:
        fake.terminate(fake.add_instance())
        td, lines, clock = _teardown_in_process(fake, tmp_path, monkeypatch)
    assert td.ok is False
    assert sum(clock.sleeps) == BOUND == td.waited
    assert set(clock.sleeps) == {30}
    assert td.still_billing == ["instance fake-instance-1 (gpu_1x_a10, $0.75/h), status 'terminating'"]
    assert "termination was requested and Lambda still shows instance fake-instance-1" in td.detail
    assert "'terminating' after 90 minutes" in td.detail
    assert "billing" not in td.detail  # not claimed either way
    # It said so when the wait began, and about once a minute since.
    assert len(lines) == 90 and "fake-instance-1 is terminating" in lines[0]
    assert "still terminating, 1 minute so far" in lines[1] and "89 minutes so far" in lines[-1]


def test_past_the_bound_the_run_exits_3_without_calling_it_left_running(tmp_path):
    import math

    with FakeLambda(terminating_reads=math.inf) as fake:
        result = _check(fake, tmp_path, KEEP_FS, pace=5000)  # the bound is about a second
    assert result.returncode == 3, result.output
    assert "TEARDOWN NOT CONFIRMED" in result.output and "cloudgpu lambda instances" in result.output
    said = result.output[result.output.index("TEARDOWN NOT CONFIRMED"):]
    assert "fake-instance-1" in said and "'terminating'" in said and "billing" not in said
    assert "fake-instance-1" in _verdict(tmp_path)["teardown"]["still_billing"][0]


@pytest.mark.parametrize("status", ["active", "booting", "unhealthy", "preempted"])
def test_an_instance_not_terminating_after_down_alarms_with_no_wait(tmp_path, monkeypatch, status):
    with FakeLambda() as fake:
        fake.add_instance(status=status)
        td, lines, clock = _teardown_in_process(fake, tmp_path, monkeypatch)
    assert td.ok is False and clock.sleeps == [] and lines == []
    assert td.detail == ("down exited 0; may still be billing: instance fake-instance-1 (gpu_1x_a10, $0.75/h)")


def test_terminating_then_active_alarms_without_using_up_the_bound(tmp_path, monkeypatch):
    with FakeLambda(terminating_reads=4, terminating_ends="active") as fake:
        fake.terminate(fake.add_instance())
        td, _, clock = _teardown_in_process(fake, tmp_path, monkeypatch)
    assert td.ok is False and 0 < sum(clock.sleeps) < 300
    assert "may still be billing: instance fake-instance-1" in td.detail and td.not_going


# Reads by id, in order: the one before `down` (for the price), then the confirming ones. A read that can't
# tell is asked three times by liveness.
CANT_TELL = ["http_500"] * 3


def test_a_first_answer_that_cant_tell_alarms_at_once(tmp_path, monkeypatch):
    with FakeLambda(terminating_reads=2, instance_reads=["ok", *CANT_TELL]) as fake:
        fake.terminate(fake.add_instance())
        td, _, clock = _teardown_in_process(fake, tmp_path, monkeypatch)
    assert td.ok is False and clock.sleeps == []
    assert "may still be billing: instance fake-instance-1" in td.detail


def test_cant_tell_after_terminating_keeps_asking_until_it_is_gone(tmp_path, monkeypatch):
    with FakeLambda(terminating_reads=2, instance_reads=["ok", "ok", *CANT_TELL, *CANT_TELL]) as fake:
        fake.terminate(fake.add_instance())
        td, _, clock = _teardown_in_process(fake, tmp_path, monkeypatch)
    assert td.ok is True, td.detail
    assert clock.sleeps == [30, 30, 30]  # two can't-tells, then gone


def test_cant_tell_to_the_end_of_the_bound_alarms(tmp_path, monkeypatch):
    with FakeLambda(terminating_reads=2, instance_reads=["ok", "ok"], instance_reads_then="http_500") as fake:
        fake.terminate(fake.add_instance())
        td, _, clock = _teardown_in_process(fake, tmp_path, monkeypatch)
    assert td.ok is False and sum(clock.sleeps) == BOUND
    assert "may still be billing: instance fake-instance-1" in td.detail and td.not_going
    assert "had shown 'terminating'" in td.detail


@pytest.mark.parametrize("booting_first", [True, False])
def test_a_booting_instance_behind_a_terminating_one_alarms_at_once(tmp_path, monkeypatch, booting_first):
    import math

    with FakeLambda(terminating_reads=math.inf) as fake:
        fake.terminate(fake.add_instance())
        fake.add_instance(status="booting", ip=False)
        if booting_first:
            fake.instances.reverse()
        td, _, clock = _teardown_in_process(fake, tmp_path, monkeypatch)
    assert td.ok is False and clock.sleeps == []
    assert td.not_going == ["instance fake-instance-2 on filesystem 'box-fs'"]
    assert "may still be billing: instance fake-instance-2" in td.detail
    assert len(td.still_billing) == 2  # the terminating one is still listed, as that


@pytest.mark.parametrize("code", [1, None])
def test_no_wait_when_down_failed_or_was_stopped_at_its_timeout(tmp_path, monkeypatch, code):
    import math

    from cloudgpu.check import runner

    monkeypatch.setattr(runner, "TEARDOWN_TIMEOUT", 1)
    with FakeLambda(terminating_reads=math.inf) as fake:
        fake.terminate(fake.add_instance())
        td, _, clock = _teardown_in_process(fake, tmp_path, monkeypatch, down="exit 1" if code else "sleep 30")
    assert td.ok is False and clock.sleeps == [] and td.exit_code == code
    assert "'terminating'" in td.detail and "billing" not in td.detail


def test_the_cost_estimate_leaves_out_the_wait(tmp_path, monkeypatch):
    from cloudgpu.check import runner

    monkeypatch.setattr(runner, "make_transport", lambda *a, **k: Recorder())
    text = 'name = "t"\nconfig = "box"\n[[step]]\nid = "quiet"\nwait = "60m"\n'
    s = session_mod.load(_write(tmp_path, text))
    with FakeLambda(terminating_reads=22) as fake:
        fake.terminate(fake.add_instance())
        _stand_ins_for_teardown(fake, monkeypatch)
        rc = runner.run(s, tmp_path / "out", echo=lambda t="", err=False: None, clock=FakeClock())
    v = _verdict(tmp_path)
    assert rc == 0, v
    assert v["total_minutes"] == 70.5  # the hour's step, then 21 polls 30 s apart
    assert v["cost_estimate_usd"] == 0.75  # an hour at $0.75/h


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


def _phase46_run(tmp_path, monkeypatch, part, *, session_path=None, edit=lambda st: st, extra_stubs=(),
                 fake_kwargs=None, filesystem=None):
    """Run the session against the fake on its config `box`. fake_kwargs go to FakeLambda (filesystem=None: the fake
    starts with none); filesystem names box's filesystem (default: the fake's own)."""
    import dataclasses
    import os

    from cloudgpu.check import runner
    from cloudgpu.local import lambda_api

    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    for name in (*PHASE46_STUBS, *extra_stubs):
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
    with FakeLambda(**(fake_kwargs or {})) as fake:
        from tests.test_datasync_up_3_2 import _shim_env

        run_cloudgpu(fake, tmp_path, ["--help"])
        box = tmp_path / "configs" / "box.toml"
        filesystem = filesystem or fake.filesystems[0]
        box.write_text(re.sub(r'^filesystem = ".*"$', f'filesystem = "{filesystem}"', box.read_text(), count=1,
                              flags=re.M))
        shim_env = _shim_env(tmp_path)
        monkeypatch.chdir(tmp_path)
        for k, v in {
            **shim_env, "PATH": os.pathsep.join([str(stub_bin), shim_env["PATH"]]),
            "HOME": str(tmp_path / "home"), "COLUMNS": "200", lambda_api.API_BASE_ENV: fake.base_url,
            "http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9",
            "FAKE_SHIM_LOG": str(tmp_path / "shim-calls.jsonl"), "FAKE_SHIM_FILESYSTEM": filesystem,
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


# --- a want on the teardown (gate 009 "Teardown want") ---------------------------------------------------------
#
# `down` stays the runner's only (never a step, I33). A session may put a want on its teardown, checked against the
# runner's own `down` output, so a line's half that only the teardown can show ("`cloudgpu down -C <config>` finds
# and terminates it") gets its own pass/fail line in the verdict and the table.

TEARDOWN_WANT = '''
name = "t"
config = "box"

[teardown]
want = {{ output = [{output}], absent = ['No running instance for this config'] }}

[[step]]
id = "up"
local = ["up"]
want = {{ exit = 0 }}
timeout = "2m"
'''


def test_teardown_want_passes_when_downs_output_matches(tmp_path):
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, TEARDOWN_WANT.format(output="'Termination requested for {instance_id}\\.'"))
        assert not fake.alive()
    v = _verdict(tmp_path)
    assert result.returncode == 0, result.output
    assert v["teardown"]["ok"] is True
    assert v["teardown_want"]["status"] == "pass", v["teardown_want"]
    assert v["teardown_want"]["transcript"] == "transcripts/teardown.txt"


def test_teardown_want_fails_the_run_when_downs_output_doesnt_match(tmp_path):
    # The teardown itself still succeeds (nothing left billing): only its want fails, and the run exits 1, not 3.
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, TEARDOWN_WANT.format(output="'Termination requested for some-other-id'"))
        assert not fake.alive()
    v = _verdict(tmp_path)
    assert result.returncode == 1, result.output
    assert v["teardown"]["ok"] is True
    assert v["teardown_want"]["status"] == "fail"
    assert "some-other-id" in v["teardown_want"]["reason"]
    assert all(s["status"] == "pass" for s in v["steps"])  # nothing else failed


def test_teardown_want_is_its_own_line_in_the_verdict_and_the_table(tmp_path):
    with FakeLambda() as fake:
        result = _check(fake, tmp_path, TEARDOWN_WANT.format(output="'Termination requested for {instance_id}\\.'"))
    v = _verdict(tmp_path)
    assert set(v["teardown_want"]) >= {"status", "reason", "transcript"}
    assert [s["id"] for s in v["steps"]] == ["up"]  # not a step: `down` is never one
    rows = [line for line in result.output.splitlines() if line.startswith("teardown")]
    assert [r.split()[0] for r in rows] == ["teardown", "teardown-want"], rows
    assert rows[1].split()[1] == "pass"
    # A session with no teardown want has no such line, and a null in the verdict.
    with FakeLambda() as fake:
        _check(fake, tmp_path, 'name = "t"\nconfig = "box"\n[[step]]\nid = "up"\nlocal = ["up"]\n')
    assert _verdict(tmp_path)["teardown_want"] is None


def test_teardown_want_names_the_instance_the_state_held_when_down_ran(tmp_path, monkeypatch):
    # {instance_id} is the instance `down` acts on (read from the config's state just before it), not the one an
    # earlier step saw: here the state names another instance by the teardown, so a `down` output naming the
    # step's instance fails the want.
    from cloudgpu.check import runner
    from cloudgpu.local import configs

    monkeypatch.setattr(runner, "teardown", lambda *a, **k: runner.Teardown(
        ok=True, detail="test", output="Termination requested for 0123abcd.\n", exit_code=0))
    monkeypatch.setattr(runner, "make_transport", lambda *a, **k: Recorder())
    states = iter([{"instance_id": "0123abcd"}])  # before the step; then another instance, when `down` runs
    monkeypatch.setattr(configs, "load_state", lambda name: next(states, {"instance_id": "ffff0000"}))
    text = ('name = "t"\nconfig = "box"\n[teardown]\nwant = { output = [\'Termination requested for {instance_id}\\.\'] }\n'
            '[[step]]\nid = "a"\nremote = "echo hi"\n')
    s = session_mod.load(_write(tmp_path, text))
    rc = runner.run(s, tmp_path / "out", echo=lambda t="", err=False: None, clock=FakeClock())
    v = json.loads((tmp_path / "out" / "verdict.json").read_text())
    assert v["teardown_want"]["status"] == "fail" and "ffff0000" in v["teardown_want"]["reason"], v["teardown_want"]
    assert rc == 1


def test_dry_run_shows_the_teardown_want_and_refuses_a_malformed_one(tmp_path):
    from click.testing import CliRunner

    from cloudgpu.cli import cli

    good = _write(tmp_path, TEARDOWN_WANT.format(output="'Termination requested for {instance_id}\\.'"))
    result = CliRunner().invoke(cli, ["check", "--dry-run", str(good)])
    assert result.exit_code == 0, result.output
    assert "No problems found." in result.output
    assert "teardown wants: output 'Termination requested for {instance_id}\\.'" in result.output
    assert session_mod.load(good).teardown_want.output == ["Termination requested for {instance_id}\\."]
    for bad in ("want = { output = ['('] }",  # bad regex
                "want = { file_absent = ['/x'] }",  # a remote path: the teardown is local
                "want = { timed_out = true }",
                "want = { exit = 1 }",  # `down` must exit 0 for the teardown to pass at all
                "want = 'Termination'",  # not a table
                "wanted = { output = ['x'] }"):  # unknown key
        path = _write(tmp_path, f'name = "t"\nconfig = "box"\n[teardown]\n{bad}\n[[step]]\nid = "a"\nremote = "x"\n',
                      name="bad.toml")
        result = CliRunner().invoke(cli, ["check", "--dry-run", str(path)])
        assert result.exit_code == 2 and "Refused" in result.output and "teardown" in result.output, (bad, result.output)


def test_down_is_still_never_a_step_with_a_teardown_want(tmp_path):
    text = ('name = "t"\nconfig = "box"\n[teardown]\nwant = { output = [\'x\'] }\n'
            '[[step]]\nid = "d"\nlocal = ["down"]\n')
    with pytest.raises(SessionError, match="`down` is never a step"):
        session_mod.load(_write(tmp_path, text))


# --- phase02-v3: only what phase02-v2 failed or didn't show (check-runs-1208-read.md, gate 033) -----------------
#
# sessions/phase02-v3.toml, made from phase02-v2.toml (kept as it was). Its fixed wants are checked here against the
# text v2's transcripts actually held (check-runs/phase02-v2-20261208T005631Z, quoted below).

PHASE02_V3 = SESSIONS_DIR / "phase02-v3.toml"
V2_RUN = Path("/Users/joshuahill/workspace/cloudgpu/check-runs/phase02-v2-20261208T005631Z/transcripts")
# 45-s12-install-times-out.txt's last lines; 46-s12-nothing-left.txt's two process lines; 34-'s pip.
V2_T45_TAIL = (
    "  File \"/usr/lib/python3.12/subprocess.py\", line 2045, in _wait\n"
    "    raise TimeoutExpired(self.args, timeout)\n"
    "subprocess.TimeoutExpired: Command '['/lambda/nfs/v2p02/venvs/x64/comfyui/bin/pip', 'install', '--no-deps', "
    "'torchvision', 'torchaudio']' timed out after 599.9999870700003 seconds\n"
    "Installation failed (exit code 1)\n")
V2_T46_JUPYTER = ("2834 /home/ubuntu/.local/share/pipx/venvs/jupyter-core/bin/python /home/ubuntu/.local/share/pipx/venvs/"
                  "jupyter-core/bin/jupyter-lab --config /home/ubuntu/.jupyter/jupyter_config.py")
V2_T34_PIP = ("28905 /lambda/nfs/v2p02/venvs/x64/ai-toolkit/bin/python3 /lambda/nfs/v2p02/venvs/x64/ai-toolkit/bin/pip install "
              "--no-deps -r /lambda/nfs/v2p02/cloudgpu/locks/x64/ai-toolkit.txt --extra-index-url "
              "https://download.pytorch.org/whl/cu128")
V2_HUNG_PIP = "5150 /bin/sh /lambda/nfs/v2p02/venvs/x64/comfyui/bin/pip install --no-deps torchvision torchaudio"

# What the fake can't express, so these steps fail on their want there; every other non-manual step passes:
#  - remote steps that read a real instance (git, sudo, groups, the probes and their hooks, node and sqlite3, the UI,
#    the image, the hung pip, pgrep, uname): their tools are stubs or absent here (the s10/s12 pip patterns are
#    tested on v2's process lines by the tests above);
#  - `up`/`install`/`provision` wants that name installer and provisioning output (the eight steps' work, the UI
#    build, "moving custom node", the 600 s pip timeout) the fake never prints;
#  - Ctrl-C steps: the fake's `up` ends in seconds, before any Ctrl-C (`after` is raised here so that is certain);
#  - the guard firing (`autoterminate 0.1` terminates nothing on the fake), so s13-gone times out (its `within` is
#    cut to 4 min here: 45 tries of `lambda instances` would only spend real time).
# The teardown want passes on the fake: `down` terminates the instance the config's state holds.
PHASE02_V3_FAKE_PASSES = {"s10-rm-aitk-venv", "s13-arm"}
# Each [[step]]'s line, by its opening words as they are in instance-checks.md (line number in the comment).
PHASE02_V3_LINES = {
    "R3": "The R3 checks",  # 9
    "0.9": ("A real `git pull` works as `cloudgpu-app` on a repository first cloned as `ubuntu`",  # 28
            "A real UI build completes as `cloudgpu-app` on the NFS filesystem"),  # 29
    "0.10": "A second `up` works, with `ubuntu`'s `pip_install` over files `cloudgpu-app` wrote",  # 35
    "0.3": "No instance needed, but needs the key, and costs nothing",  # 39
    "0.7-fix": ("A step forced to time out leaves `pgrep -u cloudgpu-app pip` empty",  # 45
                "`sudo --version` on the instance is 1.9.9 or otherwise drops signals from its own process group"),  # 46
    "0.8": "Ctrl-C a real `cloudgpu up -C <config>` while it waits for the instance to boot",  # 50
    "2.2": "Ctrl-C `cloudgpu up -C <config>` once during",  # 62
}


def _v3_steps():
    return {st.id: st for st in session_mod.load(PHASE02_V3).steps}


def _bash_cmdline(remote: str) -> str:
    """The step's own process as pgrep -a shows it on the instance (46-): `bash -c <prelude and script>`, one line."""
    from cloudgpu.check import runner

    return "37267 bash -c " + (runner.REMOTE_PRELUDE + remote).replace("\n", " ")


def _pip_pattern(remote: str) -> str:
    pats = re.findall(r"pgrep -a -f '(/venvs/[^']+)'", remote)
    assert len(pats) == 1, pats
    return pats[0]


def _ere_matches(pattern: str, lines: list[str]) -> list[str]:
    """The lines pgrep -f's extended regex would match, by grep -E (the same regex dialect)."""
    import subprocess

    out = subprocess.run(["grep", "-E", "--", pattern], input="\n".join(lines) + "\n", capture_output=True, text=True)
    assert out.returncode in (0, 1), out.stderr
    return out.stdout.splitlines()


def test_phase02_v3_session_parses_and_dry_runs_clean():
    from click.testing import CliRunner

    from cloudgpu.check import runner
    from cloudgpu.cli import cli

    result = CliRunner().invoke(cli, ["check", "--dry-run", str(PHASE02_V3)])
    assert result.exit_code == 0, result.output
    assert "No problems found." in result.output
    assert "teardown wants: output 'Termination requested for {instance_id}\\.'" in result.output
    s = session_mod.load(PHASE02_V3)
    assert s.name == "phase02-v3"
    assert s.config == "/Users/joshuahill/.otto/runs/16/artifacts/v2-probe-cfg/p02.toml"  # same as v2
    assert s.profiles == ["/Users/joshuahill/.otto/runs/16/artifacts/v2-probe",
                          "/Users/joshuahill/.otto/runs/16/artifacts/v2-probe-aitk"]
    assert s.delete_filesystem is True
    steps = {st.id: st for st in s.steps}
    for sid in ("s4-up-bare", "s10-up-after-install", "s13-ctrl-c-boot"):
        assert runner.local_argv(steps[sid], s)[:3] == ["up", "-P", ""], sid
    # Short: only the lines it reruns, none of v2's ticked ones; v2 kept as it was.
    assert len(s.steps) <= 25
    gone_lines = {"s0-fresh-filesystem", "s3-plant-sealed", "s4-install-comfyui", "s4-provision-again", "s6-break-unit",
                  "s8-break-torch", "s9-rm-aitk-venv", "s10-ctrl-c-provision", "s12-up", "s13-up", "s13-arm-again",
                  "s13-gone-again", "s13-ctrl-c-boot-last"}
    assert not gone_lines & set(steps)
    assert session_mod.load(PHASE02_V2).name == "phase02-v2"
    assert {"s11-image-eyes", "s16-made-up-id"} == {st.id for st in s.steps if st.kind == "manual"}
    body = "\n".join(line for line in PHASE02_V3.read_text().splitlines() if not line.lstrip().startswith("#"))
    assert not re.search(r'"(small|lora|qwen-image|krea2)"|/small\b|configs/', body)


def test_phase02_v3_every_step_names_the_line_it_proves():
    # drive-flow.md "On-instance checks": a step without a line-naming comment directly above it proves nothing.
    lines = PHASE02_V3.read_text().splitlines()
    starts = [n for n, line in enumerate(lines) if line.strip() == "[[step]]"]
    assert len(starts) == len(session_mod.load(PHASE02_V3).steps)
    bare = [lines[n + 1] for n in starts if n == 0 or not _LINE_COMMENT.match(lines[n - 1])]
    assert not bare, f"steps with no line-naming comment directly above: {bare}"
    named = [(m.group(1), m.group(2)) for line in lines if (m := re.match(r'^# (\S+) "([^"]+)"', line))]
    allowed = {(item, w) for item, words in PHASE02_V3_LINES.items()
               for w in ((words,) if isinstance(words, str) else words)}
    assert set(named) <= allowed, set(named) - allowed
    assert set(named) == allowed  # each of the item's lines has a step (or, for 0.8's second half, the teardown)
    # The teardown's comment sits directly above its table, naming 0.8.
    t = lines.index("[teardown]")
    assert lines[t - 2].startswith('# 0.8 "Ctrl-C a real `cloudgpu up -C <config>` while it waits for the instance')
    if INSTANCE_CHECKS.exists():  # the driver's machine: each quote is the line's own words, exactly
        text = INSTANCE_CHECKS.read_text()
        missing = [(item, words) for item, words in named if words not in text]
        assert not missing, missing


def test_phase02_v3_s12_timeout_want_passes_on_transcript_45():
    # v2's `timed out after 600` failed on "timed out after 599.9999870700003 seconds".
    from cloudgpu.check import runner

    step = _v3_steps()["s12-install-times-out"]
    texts = [V2_T45_TAIL]
    if (V2_RUN / "45-s12-install-times-out.txt").exists():
        texts.append((V2_RUN / "45-s12-install-times-out.txt").read_text().split("--- output ---\n", 1)[1])
    for out in texts:
        assert runner.check_want(step, 1, out) == (True, ""), out[-300:]
    v2 = next(st for st in session_mod.load(PHASE02_V2).steps if st.id == "s12-install-times-out")
    assert runner.check_want(v2, 1, V2_T45_TAIL)[0] is False  # the v2 bug
    assert runner.check_want(step, 1, V2_T45_TAIL.replace("599.9999870700003", "600.0001"))[0] is True
    # Not just any timeout: a different limit, a success, or exit 0 fail it; the traceback is neither wanted nor refused.
    assert runner.check_want(step, 1, V2_T45_TAIL.replace("599.9999870700003", "120.0"))[0] is False
    assert runner.check_want(step, 0, V2_T45_TAIL)[0] is False
    assert runner.check_want(step, 1, V2_T45_TAIL + ">>> comfyui installed successfully\n")[0] is False
    assert not any("Traceback" in p for p in step.want.output + step.want.absent)


def test_phase02_v3_s12_nothing_left_pattern_ignores_jupyter_lab_and_its_own_command_line():
    from cloudgpu.check import runner

    step = _v3_steps()["s12-nothing-left"]
    pattern = _pip_pattern(step.remote)
    own = _bash_cmdline(step.remote)
    # What v2's `[p]ip` matched in 46-: jupyter-lab (pipx) and the step's own line (`set -o pipefail`). Neither now.
    assert re.search("[p]ip", V2_T46_JUPYTER) and re.search("[p]ip", own)
    assert _ere_matches(pattern, [V2_T46_JUPYTER, own]) == []
    # A real pip install is still caught: 34-'s ai-toolkit lock install, and s12's hung pip before its exec.
    assert _ere_matches(pattern, [V2_T34_PIP, V2_HUNG_PIP]) == [V2_T34_PIP, V2_HUNG_PIP]
    # The `sleep 3000` check is kept, and the want decides on 46-'s good half.
    assert "pgrep -a -f '[s]leep 3000'" in step.remote
    assert _ere_matches("[s]leep 3000", [own]) == []
    assert runner.check_want(step, 0, "sleep pgrep exit=1\ninstaller pgrep exit=1\n") == (True, "")
    assert runner.check_want(step, 0, f"sleep pgrep exit=1\n{V2_T34_PIP}\ninstaller pgrep exit=0\n")[0] is False
    assert runner.check_want(step, 0, "5150 sleep 3000\nsleep pgrep exit=0\ninstaller pgrep exit=1\n")[0] is False
    # s10's poll looks for the same command line.
    assert _pip_pattern(_v3_steps()["s10-pip-after-ctrl-c"].remote) == pattern


def _run_s10_poll(tmp_path, gone_after: float | None, limit: int | None = None):
    """Run s10-pip-after-ctrl-c's own script in bash with a stand-in pgrep: it matches the script's pattern (grep -E,
    as pgrep -f) against a process list holding v2's pip (34-) until `gone_after` seconds (None: never), jupyter-lab
    and the script's own command line. Returns the step's (pass?, why), its output and how long it took."""
    import subprocess
    import time

    from cloudgpu.check import runner

    step = _v3_steps()["s10-pip-after-ctrl-c"]
    remote = step.remote if limit is None else step.remote.replace("limit=30;", f"limit={limit};")
    assert remote.count("limit=") == 1
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    procs = tmp_path / "procs"
    (bin_ / "pgrep").write_text(f'''#!/bin/bash
# stand-in: pgrep -a [-u U] -f PATTERN
for a in "$@"; do pat="$a"; done
now=$(python3 -c 'import time; print(time.time())')
{{ echo "{V2_T46_JUPYTER}"; cat "{procs}/own"
   if python3 -c "import sys; sys.exit(0 if {gone_after!r} is None or float(sys.argv[1]) < float(open('{procs}/t0').read()) + {gone_after or 0} else 1)" "$now"; then
     echo "{V2_T34_PIP}"; fi; }} | grep -E -- "$pat"
''')
    (bin_ / "pgrep").chmod(0o755)
    procs.mkdir()
    (procs / "own").write_text(_bash_cmdline(remote) + "\n")
    (procs / "t0").write_text(str(time.time()))
    t0 = time.monotonic()
    out = subprocess.run(["bash", "-c", runner.REMOTE_PRELUDE + remote], capture_output=True, text=True,
                         env={"PATH": f"{bin_}:/usr/bin:/bin"}, timeout=60)
    took = time.monotonic() - t0
    return runner.check_want(step, out.returncode, out.stdout), out.stdout, took


def test_phase02_v3_s10_poll_passes_when_pip_goes_after_a_second(tmp_path):
    # v2's look-once caught pip in its last second (34-) and it was gone a second later (35-).
    (ok, why), out, took = _run_s10_poll(tmp_path, gone_after=1.0)
    assert ok, (why, out)
    assert took < 10, took
    v2 = next(st for st in session_mod.load(PHASE02_V2).steps if st.id == "s10-pip-after-ctrl-c")
    from cloudgpu.check import runner
    assert runner.check_want(v2, 0, f"{V2_T34_PIP}\ninstaller pgrep exit=0\n")[0] is False  # what v2 decided


def test_phase02_v3_s10_poll_fails_naming_a_pip_that_keeps_running(tmp_path):
    # The deadline is cut from 30 s to 2 s for the test; the script's logic is the session's own.
    (ok, why), out, took = _run_s10_poll(tmp_path, gone_after=None, limit=2)
    assert not ok, out
    assert "STILL INSTALLING after 2s:" in out and V2_T34_PIP in out
    assert 1 <= took < 15, took  # bash's SECONDS counts whole seconds: the deadline is 1-2 s here, 29-30 on the instance


def test_phase02_v3_boot_ctrl_c_follows_a_long_gone_wait_and_the_teardown_wants_its_instance(monkeypatch):
    # v2's boot Ctrl-C came after a 40-min wait that ran out with the instance `terminating`, so `up` refused (60-).
    from cloudgpu.check import runner

    s = session_mod.load(PHASE02_V3)
    ids = [st.id for st in s.steps]
    nonmanual = [st for st in s.steps if st.kind != "manual"]
    assert [st.id for st in nonmanual[-3:]] == ["s13-arm", "s13-gone", "s13-ctrl-c-boot"]
    gone = nonmanual[-2]
    assert gone.within >= 85 * 60 and gone.stop_on_fail
    iid = "1e39bc0aa124417ab9c11ed5178f94f5"
    row = {"id": iid, "name": "p02", "instance_type": {"name": "gpu_1x_a100"}, "region": {"name": "us-south-2"},
           "ip": "68.209.107.173"}
    for status in ("booting", "active", "terminating"):
        assert _gone_matches(gone, iid, _instances_as_the_runner_captures(monkeypatch, [dict(row, status=status)]))
    for instances in ([], [dict(row, status="terminated")]):
        assert not _gone_matches(gone, iid, _instances_as_the_runner_captures(monkeypatch, instances))
    # The boot Ctrl-C's want on v2's 51- (passes) and 60- (`up` refused: fails).
    boot = next(st for st in s.steps if st.id == "s13-ctrl-c-boot")
    t51 = ("Launched 1e39bc0aa124417ab9c11ed5178f94f5; waiting for it to become active...\n  status=booting ip=-\n"
           "Interrupted while waiting for the instance to boot.\nInstance 1e39bc0aa124417ab9c11ed5178f94f5 "
           "(gpu_1x_a100, us-south-2) is still running and billed, and is saved for this config. 'cloudgpu up -C x' "
           "picks it up again; 'cloudgpu down -C x' terminates it.\nStep 1/8 stopped after 1m30s.\n")
    assert runner.check_want(boot, 130, t51) == (True, "")
    t60 = "Instance 1e39bc0aa124417ab9c11ed5178f94f5 is 'terminating', so not launching another. It may still be billing.\n"
    assert runner.check_want(boot, 1, t60)[0] is False
    # The teardown want: v2's teardown.txt, with the instance the state held then, passes; with another, or a
    # `down` that found it already terminating, it fails.
    td_out = ("Termination requested for 1e39bc0aa124417ab9c11ed5178f94f5.\nDeleting filesystem 'v2p02' once Lambda "
              "accepts it: ...\nDeleted filesystem 'v2p02'.\n")
    held = runner.Teardown(ok=True, detail="", output=td_out, exit_code=0)
    assert runner.check_teardown_want(s, held, {"instance_id": iid}).status == "pass"
    assert runner.check_teardown_want(s, held, {"instance_id": "9fdb20dbc8364421a091da855c881b25"}).status == "fail"
    late = runner.Teardown(ok=True, detail="", output=f"Instance {iid} is already terminating.\n", exit_code=0)
    assert runner.check_teardown_want(s, late, {"instance_id": iid}).status == "fail"


def test_phase02_v3_runs_against_the_fake(tmp_path, monkeypatch):
    import dataclasses

    def edit(st):
        if st.kind == "interrupt":  # the fake's `up` ends first; never a race against a slow test machine
            return dataclasses.replace(st, after=600.0)
        if st.local and st.local[0] == "provision":  # the fake has no profiles: a fixed, missing one
            return dataclasses.replace(st, local=["provision", "-P", str(tmp_path / "no-such-profile")])
        if st.id == "s13-gone":
            return dataclasses.replace(st, within=240.0)
        return _no_real_sleep(st, "s11-image", "sleep 5")

    # pgrep stubbed too: this machine's own process table is not the instance's.
    s, rc, verdict, alive, filesystems = _phase46_run(tmp_path, monkeypatch, "v3", session_path=PHASE02_V3, edit=edit,
                                                      extra_stubs=("pgrep",))
    by_status: dict[str, set[str]] = {}
    for st in verdict["steps"]:
        by_status.setdefault(st["status"], set()).add(st["id"])
    assert by_status.get("manual", set()) == {st.id for st in s.steps if st.kind == "manual"}
    assert by_status.get("pass", set()) == PHASE02_V3_FAKE_PASSES, by_status
    assert "not-run" not in by_status, by_status  # _phase46_run clears stop_on_fail
    reasons = [st.get("reason", "") for st in verdict["steps"] if st["status"] == "fail"]
    assert not any("raised" in r or "placeholder" in r.lower() or "no instance to run on" in r for r in reasons), reasons
    assert rc == 1
    assert verdict["teardown"]["ok"] is True, verdict["teardown"]
    assert verdict["teardown_want"]["status"] == "pass", verdict["teardown_want"]
    assert not alive and not filesystems  # nothing left billing; the session's own filesystem deleted


# --- phase02-v4: the last Phase 0 session, every Phase 0 line still open (item 02-session-v4) --------------------

PHASE02_V4 = SESSIONS_DIR / "phase02-v4.toml"

# Each [[step]]'s line, by its opening words as they are in instance-checks.md (line number in the comment).
PHASE02_V4_LINES = {
    "0.1": "Time the extra `migrate_ownership` takes on the NFS filesystem during install and recovery",  # 16
    "0.2": ("`lora`'s snapshot fills `hf_cache` as `cloudgpu-app`, and ai-toolkit can read it",  # 23
            "`qwen-image`'s snapshot works as `cloudgpu-app`",  # 24
            "A custom node already cloned as `ubuntu` pulls as `cloudgpu-app` on the image's git version",  # 26
            "Time the `hf_cache` ownership step on NFS, roughly a 50 GB cache"),  # 27
    "0.9": ("A real `git pull` works as `cloudgpu-app` on a repository first cloned as `ubuntu`",  # 28
            "A real UI build completes as `cloudgpu-app` on the NFS filesystem",  # 29
            "Time the extra ownership walk over `app_dir` on NFS with a full `node_modules`"),  # 32
    "0.10": ("A real ComfyUI and ai-toolkit install complete with pip as `cloudgpu-app`",  # 34
             "Time the extra venv walks on NFS; one runs before every `-r` install"),  # 38
    "0.3": "No instance needed, but needs the key, and costs nothing",  # 39
    "0.3-fix": ("After a real termination, `status -C` and `down -C` on the tracked id reach a clear answer once the "
                "instance list drops it"),  # 40
}

# What the fake can't express, so these steps fail on their want there (everything else not manual passes):
#  - remote steps that read a real instance (owners and uids, cloudgpu-app, getent, GNU stat/find, the remote tool's
#    own Python, huggingface_hub/transformers, node, /proc, a background watcher): stubs or absent here;
#  - `up`/`provision`/`install` wants that name installer, provisioning and recovery output (the eight steps' work,
#    the profiles' downloads, the sqlite3 rebuild) the fake never prints, and the person's own profiles;
#  - the guard firing (`autoterminate 0.1` terminates nothing on the fake), so s9-gone times out, `status` reaches
#    the shim (exit 0), and the teardown's `down` terminates a live instance: the teardown want fails too.
#    test_phase02_v4_status_and_teardown_wants_decide_line_40_on_what_cloudgpu_prints covers those wants.
#  What does pass: the arm, the probes' tidy-up (sudo's rm stubbed, nothing there to find) and the plain
#  `install --app comfyui` (the fake's install prints "comfyui installed successfully!").
PHASE02_V4_FAKE_PASSES = {"s7-remove-probes", "s8-install-comfyui", "s9-arm"}


def _v4_steps():
    return {st.id: st for st in session_mod.load(PHASE02_V4).steps}


def test_phase02_v4_session_parses_and_dry_runs_clean():
    from click.testing import CliRunner

    from cloudgpu.check import runner
    from cloudgpu.cli import cli

    result = CliRunner().invoke(cli, ["check", "--dry-run", str(PHASE02_V4)])
    assert result.exit_code == 0, result.output
    assert "No problems found." in result.output
    assert "teardown wants: output 'Instance {instance_id} is already gone; clearing it from this config\\.'" in result.output
    s = session_mod.load(PHASE02_V4)
    assert s.name == "phase02-v4"
    assert s.config == "/Users/joshuahill/.otto/runs/16/artifacts/v2-probe-cfg/p02.toml"  # same as v3
    assert s.profiles == ["/Users/joshuahill/.otto/runs/16/artifacts/v2-probe",
                          "/Users/joshuahill/.otto/runs/16/artifacts/v2-probe-aitk"]
    assert s.delete_filesystem is True
    steps = {st.id: st for st in s.steps}
    # The manual made-up-id read first; the guard's termination, its gone poll and `status` last.
    assert s.steps[0].id == "s0-made-up-id" and s.steps[0].kind == "manual"
    assert [st.id for st in s.steps[-3:]] == ["s9-arm", "s9-gone", "s9-status"]
    assert steps["s9-gone"].stop_on_fail and steps["s9-gone"].within >= 85 * 60
    assert steps["s1-up"].stop_on_fail
    assert runner.local_argv(steps["s7-up-recover"], s)[:3] == ["up", "-P", ""]
    # The person's own profiles (gate 010 "Fix profiles"), by path, from the main checkout; no link step.
    assert steps["s4-provision-lora"].local[-1] == "/Users/joshuahill/workspace/cloudgpu/profiles/lora"
    assert steps["s5-provision-qwen-image"].local[-1] == "/Users/joshuahill/workspace/cloudgpu/profiles/qwen-image"
    body = "\n".join(line for line in PHASE02_V4.read_text().splitlines() if not line.lstrip().startswith("#"))
    assert not re.search(r"ln -s|_link_moved|venvs/(comfyui|ai-toolkit)\b", body)
    # v3 kept as it was; none of v3's ticked lines' steps come back.
    assert session_mod.load(PHASE02_V3).name == "phase02-v3"
    assert not {"s10-ctrl-c-install", "s11-image", "s12-hang-pip", "s13-ctrl-c-boot"} & set(steps)
    # The top comment says what to prepare by hand.
    top = PHASE02_V4.read_text().split("\nname =")[0]
    for needed in ("HF_TOKEN", "CIVITAI_TOKEN", "krea/Krea-2-Turbo", "flux-3-image-klein-comfy",
                   "auto_terminate_hours", "from 4 to 6", "venvs/<arch>/<app>", "CLOUDGPU_VENV", "Fix profiles",
                   "no leftover `v2p02`", "cloudgpu forget -C"):
        assert needed in top, needed


def test_phase02_v4_every_step_names_the_line_it_proves():
    # drive-flow.md "On-instance checks": a step without a line-naming comment directly above it proves nothing.
    lines = PHASE02_V4.read_text().splitlines()
    starts = [n for n, line in enumerate(lines) if line.strip() == "[[step]]"]
    assert len(starts) == len(session_mod.load(PHASE02_V4).steps)
    bare = [lines[n + 1] for n in starts if n == 0 or not _LINE_COMMENT.match(lines[n - 1])]
    assert not bare, f"steps with no line-naming comment directly above: {bare}"
    named = [(m.group(1), m.group(2)) for line in lines if (m := re.match(r'^# (\S+) "([^"]+)"', line))]
    allowed = {(item, w) for item, words in PHASE02_V4_LINES.items()
               for w in ((words,) if isinstance(words, str) else words)}
    assert set(named) <= allowed, set(named) - allowed
    assert set(named) == allowed  # each open Phase 0 line has a step (line 40's `down -C` half: the teardown)
    t = lines.index("[teardown]")
    assert _LINE_COMMENT.match(lines[t - 1]) and lines[t - 1].startswith('# 0.3-fix "After a real termination')
    if INSTANCE_CHECKS.exists():  # the driver's machine: each quote is the line's own words, exactly
        text = INSTANCE_CHECKS.read_text()
        missing = [(item, words) for item, words in named if words not in text]
        assert not missing, missing


def test_phase02_v4_made_up_id_text_has_nothing_a_shell_could_join():
    # v3's copy of `curl ...; echo` picked up a stray `\;` and Lambda answered 400 invalid UUID (gate 034).
    text = _v4_steps()["s0-made-up-id"].manual
    commands = [line for line in text.splitlines() if line.lstrip().startswith("curl")]
    assert len(commands) == 2, commands  # the made-up id, then this session's first instance
    for command in commands:
        assert ";" not in command and "\\" not in command, command
        assert "<" not in command and ">" not in command, command  # no redirection a placeholder could become
        assert command.startswith('curl -s -u "$LAMBDA_API_KEY:" https://cloud.lambda.ai/api/v1/instances/'), command
    assert ";" not in text and "\\" not in text
    made_up = commands[0].split("/instances/")[1].split()[0]
    assert re.fullmatch(r"[0-9a-f]{32}", made_up), made_up  # well-formed, like the real ids
    assert "global/object-does-not-exist" in text and "first instance" in text and "Launched" in text
    assert "FIRST_INSTANCE_ID" in commands[1]


def _cloudgpu_line40(tmp_path, args, *, mode, deadline_passed=True):
    """`cloudgpu <args>` on config box against the fake, tracking fake-instance-1, as line 40's reads find it:
    "gone" (Lambda has no such instance: 404), "stale" (per-id `active`, the list without it, as on 2026-12-09)
    or "alive" (listed and active). The instance can't be reached over ssh (a gone machine's ssh)."""
    import time

    state = {"instance_id": "fake-instance-1", "ip": "192.0.2.1", "host": "ubuntu@192.0.2.1",
             "persistent_dir": "/lambda/nfs/box-fs", "filesystem": "box-fs",
             "auto_terminate_at": time.time() - (600 if deadline_passed else -3600)}
    kw = {"instance_reads_then": "200_stale_active"} if mode == "stale" else {}
    with FakeLambda(**kw) as fake:
        if mode == "alive":
            fake.add_instance()
        result = run_cloudgpu(fake, tmp_path, args, state=state, pace=30,
                              shim_env={"FAKE_SHIM_FAIL_ON": "mkdir -p", "FAKE_SHIM_FAIL_EXIT": "255"})
    return result


@pytest.mark.parametrize("mode", ["gone", "stale", "alive"])
def test_phase02_v4_status_and_teardown_wants_decide_line_40_on_what_cloudgpu_prints(tmp_path, mode):
    # Line 40: a clear answer once the list drops it, or UNKNOWN naming both reads; never ALIVE for an unlisted id.
    from cloudgpu.check import runner

    s = session_mod.load(PHASE02_V4)
    status = _cloudgpu_line40(tmp_path / "status", ["status", "-C", "box"], mode=mode)
    ok, why = runner.check_want(_v4_steps()["s9-status"], status.returncode, status.output)
    down = _cloudgpu_line40(tmp_path / "down", ["down", "-C", "box", "-y", "--skip-sync"], mode=mode)
    td = runner.Teardown(ok=down.returncode == 0, detail="", output=down.output, exit_code=down.returncode)
    td_want = runner.check_teardown_want(s, td, {"instance_id": "fake-instance-1"})
    flat = " ".join(down.output.split())
    if mode == "gone":
        assert ok, (why, status.output)
        assert td_want.status == "pass", (td_want, down.output)
    elif mode == "stale":
        assert ok, (why, status.output)  # UNKNOWN naming both reads passes the status half
        # `down` stops on UNKNOWN (exit 1): the want fails on the exit, and teardown.txt names both reads.
        assert td_want.status == "fail" and td_want.reason == "exited 1, wanted 0", td_want
        assert "Lambda disagrees with itself" in flat and "instance list doesn't have it" in flat, down.output
    else:
        assert not ok and "is OVERDUE" in why, (why, status.output)
        assert td_want.status == "fail" and "Termination requested for fake-instance-1." in down.output, td_want
    # An UNKNOWN that doesn't name both reads fails the status want.
    bare = ("The auto-terminate deadline for config 'box' passed 10m ago, and the state of instance fake-instance-1 "
            "couldn't be read: it may still be running and billing.\nCouldn't tell whether instance fake-instance-1 "
            "is still there: HTTP 503\nCouldn't reach ubuntu@192.0.2.1 over ssh: the instance may be gone or still "
            "booting.\n")
    assert runner.check_want(_v4_steps()["s9-status"], 1, bare)[0] is False


def _heredoc_python(remote: str) -> list[str]:
    return re.findall(r"<<'PY'\n(.*?)\nPY\n", remote, re.S)


def test_phase02_v4_embedded_python_compiles_and_names_what_the_remote_tool_has():
    # A misnamed function would fail the timing step on the instance, hours in.
    import ast

    from cloudgpu.remote import arch, service, utils

    steps = _v4_steps()
    sources = {sid: _heredoc_python(st.remote) for sid, st in steps.items() if st.remote}
    assert {sid for sid, py in sources.items() if py} == {"s4-lora-cache", "s5-qwen-snapshot", "s6-time-walks"}
    modules = {"service": service, "utils": utils}
    for sid, pys in sources.items():
        for py in pys:
            tree = ast.parse(py, filename=sid)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in modules:
                    assert hasattr(modules[node.value.id], node.attr), f"{sid}: {node.value.id}.{node.attr}"
    timing = sources["s6-time-walks"][0]
    assert "from remote.arch import arch_venv_dir" in timing and hasattr(arch, "arch_venv_dir")
    for name in ("migrate_ownership", "is_shared", "SHARED_MARKER", "seal_venv"):
        assert f"service.{name}" in timing, name
    assert "utils.is_sealed" in timing
    # The real walk only once the marker is gone: the rm comes before the first timed call, for each tree.
    assert timing.index("SHARED_MARKER") < timing.index("timed(f\"migrate_ownership")


def test_phase02_v4_runs_against_the_fake(tmp_path, monkeypatch):
    import dataclasses

    def edit(st):
        if st.local and st.local[0] == "provision":  # the fake has no profiles: a fixed, missing one
            return dataclasses.replace(st, local=["provision", "-P", str(tmp_path / "no-such-profile")])
        if st.id == "s9-gone":
            return dataclasses.replace(st, within=240.0)
        return st

    # Every instance tool the scripts call stubbed: nothing runs as root, reads this machine's processes, or runs
    # the remote tool's Python or a background watcher here.
    s, rc, verdict, alive, filesystems = _phase46_run(
        tmp_path, monkeypatch, "v4", session_path=PHASE02_V4, edit=edit,
        extra_stubs=("pgrep", "python3", "setsid", "nohup", "getent", "stat", "find", "du", "node"))
    by_status: dict[str, set[str]] = {}
    for st in verdict["steps"]:
        by_status.setdefault(st["status"], set()).add(st["id"])
    assert by_status.get("manual", set()) == {"s0-made-up-id"}
    assert by_status.get("pass", set()) == PHASE02_V4_FAKE_PASSES, by_status
    assert "not-run" not in by_status, by_status  # _phase46_run clears stop_on_fail
    reasons = [st.get("reason", "") for st in verdict["steps"] if st["status"] == "fail"]
    assert not any("raised" in r or "placeholder" in r.lower() or "no instance to run on" in r for r in reasons), reasons
    assert rc == 1
    assert verdict["teardown"]["ok"] is True, verdict["teardown"]
    assert verdict["teardown_want"]["status"] == "fail"  # the fake's instance was alive: `down` terminated it
    assert not alive and not filesystems  # nothing left billing; the session's own filesystem deleted


# --- phase02-v5: phase02-v4's failed steps again, with the session's mistakes fixed (item 02-session-v5) ----------

PHASE02_V5 = SESSIONS_DIR / "phase02-v5.toml"
V4_INSTANCE_ID = "fdea614fea59414884341cec61b5c551"

# Each [[step]]'s line, by its opening words as they are in instance-checks.md (line number in the comment).
PHASE02_V5_LINES = {
    "0.9": ("A real `git pull` works as `cloudgpu-app` on a repository first cloned as `ubuntu`",  # 28
            "A real UI build completes as `cloudgpu-app` on the NFS filesystem"),  # 29
    "0.10": "A real ComfyUI and ai-toolkit install complete with pip as `cloudgpu-app`",  # 34
    "0.3": "No instance needed, but needs the key, and costs nothing",  # 39
}

# What the fake can't express, so these steps fail on their want there (everything else not manual passes):
#  - remote steps that read a real instance (owners and uids, cloudgpu-app, getent, GNU stat/find, systemd's
#    is-active, `sudo test`, node, /proc, a background watcher, the survey's Python on the watcher's log): stubs
#    or absent here;
#  - `up` wants that name installer, provisioning and recovery output (the eight steps' work, the sqlite3
#    rebuild) the fake never prints.
#  What does pass: the probes' tidy-up (sudo's rm stubbed, nothing there to find) and the plain
#  `install --app comfyui` (the fake's install prints "comfyui installed successfully!").
PHASE02_V5_FAKE_PASSES = {"s7-remove-probes", "s8-install-comfyui"}


def _v5_steps():
    return {st.id: st for st in session_mod.load(PHASE02_V5).steps}


def test_phase02_v5_session_parses_and_dry_runs_clean():
    from click.testing import CliRunner

    from cloudgpu.check import runner
    from cloudgpu.cli import cli

    result = CliRunner().invoke(cli, ["check", "--dry-run", str(PHASE02_V5)])
    assert result.exit_code == 0, result.output
    assert "No problems found." in result.output
    s = session_mod.load(PHASE02_V5)
    assert s.name == "phase02-v5"
    assert s.config == "/Users/joshuahill/.otto/runs/16/artifacts/v2-probe-cfg/p02.toml"  # same as v4
    assert s.profiles == ["/Users/joshuahill/.otto/runs/16/artifacts/v2-probe",
                          "/Users/joshuahill/.otto/runs/16/artifacts/v2-probe-aitk"]
    # Plain teardown: `down -y --skip-sync --delete-filesystem`, no want, no s9.
    assert s.delete_filesystem is True
    assert s.teardown_want is None
    assert [st.id for st in s.steps] == [
        "s0-terminated-reads", "s1-up", "s2-arch-env", "s2-clones", "s7-plant", "s7-up-recover", "s7-survey",
        "s7-remove-probes", "s8-env-watch", "s8-install-comfyui", "s8-env-survey"]
    steps = {st.id: st for st in s.steps}
    assert steps["s0-terminated-reads"].kind == "manual"
    assert steps["s1-up"].stop_on_fail
    assert runner.local_argv(steps["s7-up-recover"], s)[:3] == ["up", "-P", ""]
    # No provision step (no tokens, no profile prep); v4 kept as it was.
    assert not any(st.local and st.local[0] == "provision" for st in s.steps)
    assert session_mod.load(PHASE02_V4).name == "phase02-v4"
    # s7-up-recover, s7-remove-probes, s8-install-comfyui, s1-up and s2-clones as v4.
    v4 = _v4_steps()
    for sid in ("s1-up", "s2-clones", "s7-up-recover", "s8-install-comfyui"):
        assert steps[sid].want == v4[sid].want and steps[sid].local == v4[sid].local and \
            steps[sid].remote == v4[sid].remote, sid
    # Recovery must bring ai-toolkit back running.
    assert "running: .*ai-toolkit" in steps["s7-up-recover"].want.output
    assert "^ai-toolkit after recovery: active$" in steps["s7-survey"].want.output
    # The top comment says what to prepare by hand, the time and the cost.
    top = PHASE02_V5.read_text().split("\nname =")[0]
    for needed in ("no leftover `v2p02`", "running or terminating", "1-1.5", "$2-3", "auto_terminate_hours",
                   "down -y --skip-sync --delete-filesystem"):
        assert needed in top, needed


def test_phase02_v5_every_step_names_the_line_it_proves():
    lines = PHASE02_V5.read_text().splitlines()
    starts = [n for n, line in enumerate(lines) if line.strip() == "[[step]]"]
    assert len(starts) == len(session_mod.load(PHASE02_V5).steps)
    bare = [lines[n + 1] for n in starts if n == 0 or not _LINE_COMMENT.match(lines[n - 1])]
    assert not bare, f"steps with no line-naming comment directly above: {bare}"
    named = [(m.group(1), m.group(2)) for line in lines if (m := re.match(r'^# (\S+) "([^"]+)"', line))]
    allowed = {(item, w) for item, words in PHASE02_V5_LINES.items()
               for w in ((words,) if isinstance(words, str) else words)}
    assert set(named) == allowed, (set(named) ^ allowed)
    if INSTANCE_CHECKS.exists():  # the driver's machine: each quote is the line's own words, exactly
        text = INSTANCE_CHECKS.read_text()
        missing = [(item, words) for item, words in named if words not in text]
        assert not missing, missing


def test_phase02_v5_manual_curl_lines_are_complete_and_have_nothing_a_shell_could_join():
    # v4's copy dropped `instances/` and Lambda answered "endpoint doesn't exist" (gate 038).
    text = _v5_steps()["s0-terminated-reads"].manual
    commands = [line for line in text.splitlines() if "curl" in line and "LAMBDA_API_KEY:" in line]
    assert len(commands) == 2, commands  # phase02-v4's instance, then this session's own
    for command in commands:
        assert command == command.strip() and command.startswith("curl "), command
        assert ";" not in command and "\\" not in command, command
        assert "<" not in command and ">" not in command and "{" not in command, command
        assert "/api/v1/instances/" in command, command
        assert command.startswith('curl -s -u "$LAMBDA_API_KEY:" https://cloud.lambda.ai/api/v1/instances/'), command
    assert ";" not in text and "\\" not in text
    assert commands[0].split("/instances/")[1].split()[0] == V4_INSTANCE_ID
    assert V4_INSTANCE_ID in text
    assert "THIS_SESSION_INSTANCE_ID" in commands[1] and "Launched" in text
    for answer in ("global/object-does-not-exist", '"status": "terminated"', '"status": "active"'):
        assert answer in text, answer


def test_phase02_v5_s7_plant_stops_ai_toolkit_before_the_rm():
    from cloudgpu.remote.apps.aitoolkit import AIToolkitInstaller

    unit = AIToolkitInstaller.name.fget(None)  # service_spec()'s "name": the systemd unit install_service writes
    assert unit == "ai-toolkit"
    st = _v5_steps()["s7-plant"]
    stop = st.remote.index(f"sudo systemctl stop {unit} ")
    assert stop < st.remote.index("rm -rf $S/build")
    assert st.remote.index(f"systemctl is-active {unit}") < st.remote.index("rm -rf $S/build")
    for wanted in ("^stopped ai-toolkit$", "^ai-toolkit: inactive$", "^sqlite3 build gone$",
                   r"^\.nfs files under sqlite3: 0$", "^removed sqlite3.s build$"):
        assert wanted in st.want.output, wanted
    assert "{persistent_dir}/apps/ai-toolkit/ui/node_modules/sqlite3/build" in st.want.file_absent


def test_phase02_v5_s8_survey_judges_values_from_the_watchers_log(tmp_path):
    # The survey's Python, run here on a log shaped as v4's 19-s8-env-survey with values: the image's LANG at
    # cloudgpu-app's pip passes, the login's LC_TERMINAL or LD_LIBRARY_PATH fails, a LANG the image lacks fails.
    import ast
    import subprocess
    import sys

    steps = _v5_steps()
    sources = {sid: _heredoc_python(st.remote) for sid, st in steps.items() if st.remote}
    assert {sid for sid, py in sources.items() if py} == {"s8-env-survey"}
    py = sources["s8-env-survey"][0]
    ast.parse(py, filename="s8-env-survey")
    (tmp_path / "locale").write_text('LANG=C.UTF-8\n')
    (tmp_path / "login").write_text("LANG=C.UTF-8\nLC_TERMINAL=iTerm2\n")
    ok_log = (
        "seen pid 1 user=ubuntu env=[LANG=C.UTF-8 LC_TERMINAL=iTerm2] cmd=python3 -m remote install --app comfyui\n"
        "seen pid 2 user=ubuntu env=[] cmd=/d/venvs/x64/comfyui/bin/python3 /d/venvs/x64/comfyui/bin/pip install "
        "--no-deps torchvision\n"
        "parent of pid 2: pid 1 user=ubuntu env=[LANG=C.UTF-8 LC_TERMINAL=iTerm2] cmd=python3 -m remote\n"
        "seen pid 4 user=cloudgpu-app env=[LANG=C.UTF-8] cmd=/d/venvs/x64/comfyui/bin/python3 "
        "/d/venvs/x64/comfyui/bin/pip install --dry-run --quiet\n"
        "parent of pid 4: pid 3 user=root env=[] cmd=sudo -n -H -u cloudgpu-app -- /bin/sh -c umask 002\n")

    def survey(log_text):
        (tmp_path / "log").write_text(log_text)
        out = subprocess.run([sys.executable, "-c", py, str(tmp_path / "log"), str(tmp_path / "locale"),
                              str(tmp_path / "login")], capture_output=True, text=True, check=True).stdout
        # The step's want, on that output plus the shell's lines.
        from cloudgpu.check import runner
        return out, runner.check_want(steps["s8-env-survey"], 0, "sudo pam: 7:session required pam_env.so\n" + out)

    out, (ok, why) = survey(ok_log)
    assert ok, (why, out)
    assert "LANG: login C.UTF-8, image C.UTF-8: the same value" in out
    assert "login variables the image's locale file doesn't set: LC_TERMINAL" in out
    for bad in ("env=[LANG=C.UTF-8 LC_TERMINAL=iTerm2] cmd=/d/venvs/x64/comfyui/bin/python3 "
                "/d/venvs/x64/comfyui/bin/pip install --dry-run",
                "env=[LANG=C.UTF-8 LD_LIBRARY_PATH=/usr/local/cuda/lib64] cmd=/d/venvs/x64/comfyui/bin/python3 "
                "/d/venvs/x64/comfyui/bin/pip install --dry-run",
                "env=[LANG=en_US.UTF-8] cmd=/d/venvs/x64/comfyui/bin/python3 /d/venvs/x64/comfyui/bin/pip install "
                "--dry-run"):
        out, (ok, why) = survey(ok_log.replace(
            "env=[LANG=C.UTF-8] cmd=/d/venvs/x64/comfyui/bin/python3 /d/venvs/x64/comfyui/bin/pip install --dry-run",
            bad))
        assert not ok and "pip FROM-LOGIN pid 4 user=cloudgpu-app" in out, (bad, out)


def test_phase02_v5_runs_against_the_fake(tmp_path, monkeypatch):
    # Every instance tool the scripts call stubbed: nothing runs as root, reads this machine's processes, or runs
    # the survey's Python or a background watcher here.
    s, rc, verdict, alive, filesystems = _phase46_run(
        tmp_path, monkeypatch, "v5", session_path=PHASE02_V5,
        extra_stubs=("pgrep", "python3", "setsid", "nohup", "getent", "stat", "find", "du", "node"))
    by_status: dict[str, set[str]] = {}
    for st in verdict["steps"]:
        by_status.setdefault(st["status"], set()).add(st["id"])
    assert by_status.get("manual", set()) == {"s0-terminated-reads"}
    assert by_status.get("pass", set()) == PHASE02_V5_FAKE_PASSES, by_status
    assert "not-run" not in by_status, by_status  # _phase46_run clears stop_on_fail
    reasons = [st.get("reason", "") for st in verdict["steps"] if st["status"] == "fail"]
    assert not any("raised" in r or "placeholder" in r.lower() or "no instance to run on" in r for r in reasons), reasons
    assert rc == 1
    assert verdict["teardown"]["ok"] is True, verdict["teardown"]
    assert not alive and not filesystems  # `down` terminated the instance and deleted the session's filesystem


# --- phase46-v2f: a fresh install on a GH200, on its own filesystem p46f (item 46-session-v2f) ----------------------

PHASE46F = SESSIONS_DIR / "phase46-v2f.toml"
PHASE46F_CONFIG = Path("/Users/joshuahill/.otto/runs/16/artifacts/v2-probe-cfg/p46f-gh200.toml")

# Each [[step]]'s line, by its opening words as they are in instance-checks.md (both under "## Phase 4"; the 0.10
# one is the line starting "0.10 aarch64", quoted from after its parenthesis as 4.3's is).
PHASE46F_LINES = {
    "4.3": "a fresh install on a GH200 writes <fs>/cloudgpu/locks/arm64/<app>.txt",
    "0.10": "on 4.3's fresh GH200 install, ComfyUI's and ai-toolkit's pip installs complete as `ubuntu`",
}

# What the fake can't express, so every step fails on its want there:
#  - s1-up: the fake's `up` prints none of the installer's eight steps, provisioning or "Recorded package lock";
#  - s2-arch-builds: uname is stubbed (no `arch: aarch64`), there is no pip wheel cache and no recorded lock;
#  - s3-apps-run: systemctl and curl are stubs (no `active`, no HTTP 200 from ComfyUI).
PHASE46F_FAKE_PASSES: set[str] = set()


def _v2f_steps():
    return {st.id: st for st in session_mod.load(PHASE46F).steps}


def test_phase46_v2f_session_parses_and_dry_runs_clean():
    from click.testing import CliRunner

    from cloudgpu.cli import cli

    result = CliRunner().invoke(cli, ["check", "--dry-run", str(PHASE46F)])
    assert result.exit_code == 0, result.output
    assert "No problems found." in result.output
    s = session_mod.load(PHASE46F)
    assert s.name == "phase46-v2f"
    assert s.config == str(PHASE46F_CONFIG)
    # The probe profiles phase02-v5 uses: no tokens, nothing the person's own profiles need.
    assert s.profiles == session_mod.load(PHASE02_V5).profiles
    assert s.delete_filesystem is True and s.teardown_want is None
    assert [st.id for st in s.steps] == ["s1-up", "s2-arch-builds", "s3-apps-run"]
    steps = {st.id: st for st in s.steps}
    assert steps["s1-up"].local == ["up"] and steps["s1-up"].stop_on_fail
    assert not any(st.local and st.local[0] != "up" for st in s.steps)  # one `up`, no provision, no lock pull
    # s1-up: phase02-v5's s1-up want, plus both arm64 locks recorded.
    v5_up = _v5_steps()["s1-up"].want
    up = steps["s1-up"].want
    assert up.exit == 0
    assert set(v5_up.output) <= set(up.output) and set(v5_up.absent) <= set(up.absent)
    assert {p for p in up.output if p.startswith("Recorded package lock")} == {
        r"Recorded package lock \S*/cloudgpu/locks/arm64/comfyui\.txt",
        r"Recorded package lock \S*/cloudgpu/locks/arm64/ai-toolkit\.txt"}
    assert "Traceback" in up.absent
    # The top comment says what to prepare by hand, the time and the cost, and what happens with no GH200.
    top = PHASE46F.read_text().split("\nname =")[0]
    for needed in ("set `region`", "no leftover `p46f`", "running or terminating", "1-1.5", "$2-3", "keeps polling",
                   "max_hours", "auto_terminate_hours", "down -y --skip-sync --delete-filesystem"):
        assert needed in top, needed
    # The dry run's ceiling (sum of step timeouts) stays under the config's billing cap, if the config is here.
    ceiling_h = sum(st.timeout for st in s.steps) / 3600
    assert ceiling_h < 4
    if PHASE46F_CONFIG.exists():  # the driver's machine
        import tomllib

        cfg = tomllib.loads(PHASE46F_CONFIG.read_text())
        assert cfg["gpu"] == ["gh200"] and cfg["auto_terminate_hours"] > ceiling_h
        # s1-up outlasts the capacity polling plus phase02-v5's 90 minutes for the boot and install.
        assert steps["s1-up"].timeout >= cfg["max_hours"] * 3600 + 90 * 60


# What the driver puts in front of a checklist line's label once a verdict is in (workflows/drive-flow.md, "Reading
# the verdict"): a box, then one or more notes in parentheses. A note is prose with parentheses, quotes and colons
# of its own, so this never looks for where one ends: only that whatever stands between the box and the label
# opens with "(" and closes with ") ". Text added at the line's end needs nothing: the check reads a line's start.
_CHECKLIST_MARKS = r"(?:\[.\] )?(?:\(.*\) )?"


def _checklist_line_opens_with(label: str, words: str, section: str) -> bool:
    """Whether ``section`` has a line that is ``label``'s, however it is marked, whose own words open with ``words``:
    the label, its parenthesis, ``: `` and then the words."""
    return bool(re.search(rf"^- {_CHECKLIST_MARKS}{re.escape(label)} \([^)]*\): {re.escape(words)}", section, re.M))


def test_phase46_v2f_every_step_names_the_line_it_proves():
    lines = PHASE46F.read_text().splitlines()
    starts = [n for n, line in enumerate(lines) if line.strip() == "[[step]]"]
    assert len(starts) == len(session_mod.load(PHASE46F).steps)
    bare = [lines[n + 1] for n in starts if n == 0 or not _LINE_COMMENT.match(lines[n - 1])]
    assert not bare, f"steps with no line-naming comment directly above: {bare}"
    named = [(m.group(1), m.group(2)) for line in lines if (m := re.match(r'^# (\S+) "([^"]+)"', line))]
    assert set(named) == set(PHASE46F_LINES.items()), set(named) ^ set(PHASE46F_LINES.items())
    # Each step names the line it proves: s1-up both, s2 both (builds, lock headers), s3 0.10's "the apps start".
    per_step, current = {}, []
    for line in lines:
        if m := re.match(r'^# (\S+) "([^"]+)"', line):
            current.append(m.group(1))
        elif line.startswith("id = "):
            per_step[line.split('"')[1]] = set(current)
            current = []
    assert per_step == {"s1-up": {"4.3", "0.10"}, "s2-arch-builds": {"0.10", "4.3"}, "s3-apps-run": {"0.10"}}
    if INSTANCE_CHECKS.exists():  # the driver's machine: each quote is the line's own words, under "## Phase 4"
        phase4 = INSTANCE_CHECKS.read_text().split("\n## Phase 4", 1)[1].split("\n## ", 1)[0]
        for label, key in (("4.3", "4.3"), ("0.10 aarch64", "0.10")):
            assert _checklist_line_opens_with(label, PHASE46F_LINES[key], phase4), (
                f'{INSTANCE_CHECKS.name}, "## Phase 4": no line is {label}\'s and opens with {PHASE46F_LINES[key]!r}')


# The checklist is there to be marked, so the check above must hold however its lines are marked (item
# 46-session-v2f-fix). These run that same test over made-up checklists, on any machine. The shapes are the ones
# workflows/drive-flow.md ("Reading the verdict") gives a line; the notes are made up.
_V2F_LABELS = {"4.3": "4.3 (aaaaaaa, bbbbbbb)", "0.10": "0.10 aarch64 (moved from Phase 0, 2026-12-10)"}
_V2F_TAILS = {"4.3": " and on an A100 the x64 one", "0.10": ", including the source builds"}
_V2F_OTHER_ITEM = "- 4.4 (ccccccc): the package choice holds"
_V2F_SHAPES = {
    "as-first-written": "- {label}: {words}",
    "ticked": '- [x] (2026-12-11, check-runs/made-up-20261211T000000Z: transcripts/01-s1-up.txt shows "Recorded '
              'package lock" twice (comfyui, ai-toolkit), exit 0) {label}: {words}',
    "failed": "- [!] (s2-arch-builds, want 'arch: aarch64' not matched, transcripts/02-s2-arch-builds.txt) "
              "{label}: {words}",
    "not-reached": "- [ ] {label}: {words} NOT reached 2026-12-11, check-runs/made-up-20261211T000000Z: no GH200 "
                   "(any region) within 72 h",
    "note-in-front-no-box": '- (GH200 half holds, 2026-12-11, check-runs/made-up-20261211T000000Z: "locks: 2", pip '
                            "built 2 wheels (a-1.0 from git, b-2.0 sdist). The rest of the line (x64 lock, lock "
                            "pull/show) still waits on other sessions) {label}: {words}",
    "two-notes-in-front": "- [x] (2026-12-12, check-runs/made-up-20261212T000000Z: holds again) (2026-12-11: an "
                          'older note (with one inside it), "quoted: text") {label}: {words}',
    # A note is prose: a bracket in it need not have a partner, so nothing may count brackets to find its end.
    "note-with-a-lone-bracket": "- [x] (2026-12-11: two things hold, 1) both locks and 2) the builds) "
                                "{label}: {words}",
}


def _v2f_line(key: str, shape: str) -> str:
    return _V2F_SHAPES[shape].format(label=_V2F_LABELS[key], words=PHASE46F_LINES[key] + _V2F_TAILS[key])


def _v2f_made_up_checklist(tmp_path, monkeypatch, phase4: list[str], phase6: tuple[str, ...] = ()) -> None:
    """Point this module's INSTANCE_CHECKS at a made-up checklist whose "## Phase 4" section holds ``phase4``."""
    text = "\n".join(["# Instance checks", "", "## Phase 0", "", "- 0.9 (ddddddd): a Phase 0 line", "",
                      "## Phase 4", "", *phase4, "",
                      "## Phase 6", "", "- 6.1 (eeeeeee): a Phase 6 line", *phase6, ""])
    path = tmp_path / "instance-checks.md"
    path.write_text(text)
    monkeypatch.setitem(globals(), "INSTANCE_CHECKS", path)


@pytest.mark.parametrize(
    "shape43, shape010",
    [(shape, shape) for shape in _V2F_SHAPES] + [("note-in-front-no-box", "ticked")],  # the last: as on 2026-12-11
    ids=[*_V2F_SHAPES, "as-the-two-lines-are-today"])
def test_phase46_v2f_line_check_holds_however_the_lines_are_marked(tmp_path, monkeypatch, shape43, shape010):
    _v2f_made_up_checklist(tmp_path, monkeypatch,
                           [_v2f_line("4.3", shape43), _V2F_OTHER_ITEM, _v2f_line("0.10", shape010)])
    test_phase46_v2f_every_step_names_the_line_it_proves()


def test_phase46_v2f_line_check_holds_where_there_is_no_checklist(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "INSTANCE_CHECKS", tmp_path / "instance-checks.md")
    test_phase46_v2f_every_step_names_the_line_it_proves()


_V2F_WORDS43 = PHASE46F_LINES["4.3"] + _V2F_TAILS["4.3"]
_V2F_NOT_THE_LINES_OWN_WORDS = {
    # 4.3's line is there, with other words.
    "words-missing-from-phase-4": dict(phase4=["- [x] (2026-12-11: holds) 4.3 (aaaaaaa): a GH200 install records "
                                               "its lock", _V2F_OTHER_ITEM]),
    # 4.3's line, words and all, sits under "## Phase 6"; "## Phase 4" has no line for it.
    "words-only-under-another-heading": dict(phase4=[_V2F_OTHER_ITEM], phase6=(_v2f_line("4.3", "ticked"),)),
    "words-after-another-items-label": dict(phase4=["- 4.4 (ccccccc): " + _V2F_WORDS43]),
    "words-after-another-items-label-ticked": dict(phase4=["- [x] (2026-12-11: holds) 4.4 (ccccccc): "
                                                           + _V2F_WORDS43]),
    # Another item's line quotes 4.3's line in the note in front of it: still not 4.3's line.
    "words-only-in-another-lines-note": dict(phase4=["- [x] (2026-12-11: the same run as 4.3 (aaaaaaa): "
                                                     + _V2F_WORDS43 + ", which holds) 4.4 (ccccccc): the package "
                                                     "choice holds"]),
    # On 4.3's line, but not its opening words: they come after other words and another parenthesis.
    "words-later-in-the-line": dict(phase4=["- 4.3 (aaaaaaa): on an A100 the x64 lock is written (bbbbbbb): "
                                            + _V2F_WORDS43]),
}


@pytest.mark.parametrize("case", _V2F_NOT_THE_LINES_OWN_WORDS)
def test_phase46_v2f_line_check_fails_when_the_words_are_not_the_lines_own(tmp_path, monkeypatch, case):
    wrong = _V2F_NOT_THE_LINES_OWN_WORDS[case]
    line010 = _v2f_line("0.10", "as-first-written")  # right throughout, so only 4.3's line can be what fails
    # With 4.3's line in place the test passes, so what fails below is the checklist, not the session file.
    _v2f_made_up_checklist(tmp_path, monkeypatch, [_v2f_line("4.3", "as-first-written"), _V2F_OTHER_ITEM, line010])
    test_phase46_v2f_every_step_names_the_line_it_proves()
    _v2f_made_up_checklist(tmp_path, monkeypatch, [*wrong["phase4"], line010], wrong.get("phase6", ()))
    with pytest.raises(AssertionError):
        test_phase46_v2f_every_step_names_the_line_it_proves()


def _v2f_survey(tmp_path, arch: str, wheels: list[str], *, lock_arch: str = "arm64", locks=("comfyui", "ai-toolkit")):
    """s2-arch-builds' own script run here, on a made-up wheel cache and filesystem, uname answering ``arch``,
    and the step's want judged on its output."""
    import shutil
    import subprocess

    from cloudgpu.check import runner
    from cloudgpu.remote import locks as locks_mod
    from cloudgpu.remote.pins import get_pin

    root = tmp_path / f"{arch}-{len(wheels)}-{lock_arch}-{len(locks)}"
    home, fs, bin_ = root / "home", root / "fs", root / "bin"
    cache = home / ".cache" / "pip" / "wheels" / "ab" / "cd"
    cache.mkdir(parents=True)
    for w in wheels:
        (cache / w).write_text("")
    bin_.mkdir()
    (bin_ / "uname").write_text(f'#!/bin/sh\necho {arch}\n')
    (bin_ / "uname").chmod(0o755)
    for app, pin_names in locks_mod.LOCK_APPS.items():
        if app in locks:
            pins = {p: get_pin(p).commit for p in pin_names}
            locks_mod.write_lock(str(fs / "cloudgpu"), lock_arch, app, pins, "torch==2.5.1\n")
            if lock_arch != "arm64":  # a lock recorded for the other arch, where the arm64 one should be
                src = fs / "cloudgpu" / "locks" / lock_arch / f"{app}.txt"
                (fs / "cloudgpu" / "locks" / "arm64").mkdir(parents=True, exist_ok=True)
                shutil.copy(src, fs / "cloudgpu" / "locks" / "arm64" / f"{app}.txt")
    st = runner.fill_placeholders(_v2f_steps()["s2-arch-builds"], {"persistent_dir": str(fs)})
    env = {"PATH": f"{bin_}:/usr/bin:/bin", "HOME": str(home)}
    done = subprocess.run(["/bin/bash", "-c", st.remote], capture_output=True, text=True, env=env)
    return done.stdout, runner.check_want(st, done.returncode, done.stdout)


COMPILED = "pycocotools-2.0.8-cp310-cp310-linux_aarch64.whl"
PURE = ["diffusers-0.39.0.dev0-py3-none-any.whl", "lycoris_lora-1.8.3-py3-none-any.whl"]


def test_phase46_v2f_s2_passes_on_aarch64_with_a_compiled_wheel_and_both_arm64_locks(tmp_path):
    out, (ok, why) = _v2f_survey(tmp_path, "aarch64", [COMPILED, *PURE])
    assert ok, (why, out)
    assert "wheels pip built from source during the install: 3" in out
    assert f"built: {COMPILED} (platform linux_aarch64, compiled)" in out
    assert f"built: {PURE[0]} (platform any, pure-python)" in out


@pytest.mark.parametrize("arch, wheels, lock_arch, locks, failing", [
    ("x86_64", ["pycocotools-2.0.8-cp310-cp310-linux_x86_64.whl", *PURE], "arm64", ("comfyui", "ai-toolkit"),
     "^arch: aarch64$"),  # an A100: the aarch64 half stays open
    ("aarch64", [], "arm64", ("comfyui", "ai-toolkit"), r"during the install: [1-9]"),  # nothing built from source
    ("aarch64", PURE, "arm64", ("comfyui", "ai-toolkit"), "linux_aarch64"),  # only pure-Python builds: no compile
    ("aarch64", [COMPILED], "x64", ("comfyui", "ai-toolkit"), "# arch: arm64"),  # an x64-headed lock in arm64/
    ("aarch64", [COMPILED], "arm64", ("comfyui",), "ai-toolkit"),  # ai-toolkit's lock never recorded
])
def test_phase46_v2f_s2_fails_without_an_aarch64_compile_or_both_arm64_locks(tmp_path, arch, wheels, lock_arch,
                                                                             locks, failing):
    out, (ok, why) = _v2f_survey(tmp_path, arch, wheels, lock_arch=lock_arch, locks=locks)
    assert not ok, out
    assert failing in why, (why, out)


def test_phase46_v2f_s1_up_lock_wants_match_only_the_arm64_locks_cloudgpu_records():
    from cloudgpu.remote import locks as locks_mod

    wants = [p for p in _v2f_steps()["s1-up"].want.output if p.startswith("Recorded package lock")]
    assert len(wants) == len(locks_mod.LOCK_APPS) == 2
    for arch, matches in (("arm64", True), ("x64", False)):
        logged = "".join(f">>> Recorded package lock {locks_mod.recorded_lock_path('/lambda/nfs/p46f/cloudgpu', arch, app)}\n"
                         for app in locks_mod.LOCK_APPS)
        assert all(bool(re.search(p, logged, re.M)) == matches for p in wants), (arch, logged)


def test_phase46_v2f_s3_unit_names_and_port_are_cloudgpus_own():
    from cloudgpu.remote.apps import registry
    from cloudgpu.remote.apps.aitoolkit import AIToolkitInstaller
    from cloudgpu.remote.apps.comfyui import COMFYUI_PORT, ComfyUIInstaller

    # service_spec()'s "name" is the app's name, the systemd unit install_service writes.
    units = [ComfyUIInstaller.name.fget(None), AIToolkitInstaller.name.fget(None)]
    assert units == ["comfyui", "ai-toolkit"]
    assert {a.name for a in registry.APPS if a.is_service} == set(units)
    st = _v2f_steps()["s3-apps-run"]
    assert re.search(r"for u in (.+); do echo \"\$u service: \$\(systemctl is-active \$u\)\"", st.remote).group(1) \
        .split() == units
    for unit in units:
        assert f"^{unit} service: active$" in st.want.output
    assert f"http://127.0.0.1:{COMFYUI_PORT}/" in st.remote
    assert any(f"{COMFYUI_PORT} from the instance: HTTP 200$" in p for p in st.want.output)


def test_phase46_v2f_teardown_touches_only_p46f():
    from click.testing import CliRunner

    from cloudgpu.cli import cli

    s = session_mod.load(PHASE46F)
    assert s.delete_filesystem and s.config == str(PHASE46F_CONFIG)
    text = PHASE46F.read_text()
    body = text.split("\nname =", 1)[1]
    # No step names another filesystem (p46, small, lora), and none runs anything but `up` locally.
    for st in s.steps:
        step_text = " ".join([*(st.local or []), st.remote or "", st.manual or "", *st.want.output])
        assert not re.search(r"\bp46(?!f)\b|\bsmall\b|\blora\b|v2p02", step_text), st.id
    assert not re.search(r"\bp46(?!f)|v2p02", body)
    assert "{persistent_dir}" in _v2f_steps()["s2-arch-builds"].remote  # the session's own filesystem, by state
    # Teardown is `down` on the session's own config (whose filesystem is p46f), nothing else.
    out = CliRunner().invoke(cli, ["check", "--dry-run", str(PHASE46F)]).output
    assert f"then teardown: cloudgpu down -C {PHASE46F_CONFIG} -y --skip-sync --delete-filesystem\n" in out
    if PHASE46F_CONFIG.exists():  # the driver's machine: the config's filesystem is p46f, and only GH200
        import tomllib

        cfg = tomllib.loads(PHASE46F_CONFIG.read_text())
        assert cfg["filesystem"] == "p46f" and cfg["gpu"] == ["gh200"]


def test_phase46_v2f_runs_against_the_fake(tmp_path, monkeypatch):
    s, rc, verdict, alive, filesystems = _phase46_run(tmp_path, monkeypatch, "v2f", session_path=PHASE46F)
    by_status: dict[str, set[str]] = {}
    for st in verdict["steps"]:
        by_status.setdefault(st["status"], set()).add(st["id"])
    assert by_status.get("pass", set()) == PHASE46F_FAKE_PASSES, by_status
    assert by_status.get("fail", set()) == {"s1-up", "s2-arch-builds", "s3-apps-run"}, by_status
    assert "not-run" not in by_status, by_status  # _phase46_run clears stop_on_fail
    reasons = [st.get("reason", "") for st in verdict["steps"] if st["status"] == "fail"]
    assert not any("raised" in r or "placeholder" in r.lower() or "no instance to run on" in r for r in reasons), reasons
    assert rc == 1
    assert verdict["teardown"]["ok"] is True, verdict["teardown"]
    assert not alive and not filesystems  # `down` terminated the instance and deleted the session's filesystem


# --- phase46-v2g: phase46-v2f, waiting up to 72 h for a GH200 in any region (item 46-session-v2g) ------------------

PHASE46G = SESSIONS_DIR / "phase46-v2g.toml"
PHASE46G_CONFIG = Path("/Users/joshuahill/.otto/runs/16/artifacts/v2-probe-cfg/p46g-gh200.toml")
PHASE46G_CREATED = r"Creating filesystem 'p46g' in \S+"

# s1-up's wants the fake's `up` can't express (its ids aren't Lambda's; it installs no app, provisions nothing and
# records no lock), so on the fake s1-up fails on these and only these. Everything else it wants, the region line included, matches there.
PHASE46G_FAKE_CANT = {
    "Launched [0-9a-f]{32}",  # the fake's instance ids are fake-instance-<n>, not Lambda's 32 hex digits
    r"Installing UI dependencies \(npm install\)",
    "Provisioning 'v2-probe'",
    "Provisioning 'v2-probe-aitk'",
    "running: .*comfyui",
    "running: .*ai-toolkit",
    r"Recorded package lock \S*/cloudgpu/locks/arm64/comfyui\.txt",
    r"Recorded package lock \S*/cloudgpu/locks/arm64/ai-toolkit\.txt",
}


def _v2g_steps():
    return {st.id: st for st in session_mod.load(PHASE46G).steps}


def test_phase46_v2g_is_v2f_with_only_the_wait_changed():
    # The item: a copy of phase46-v2f.toml differing only in its config, s1-up's timeout and the region line s1-up
    # wants. A step, want, profile or teardown that drifted from v2f fails here.
    import dataclasses

    v2f, v2g = session_mod.load(PHASE46F), session_mod.load(PHASE46G)
    assert v2g.name == "phase46-v2g" and v2g.config == str(PHASE46G_CONFIG)
    assert v2g.profiles == v2f.profiles
    assert (v2g.delete_filesystem, v2g.teardown_want) == (v2f.delete_filesystem, v2f.teardown_want) == (True, None)
    f, g = _v2f_steps(), _v2g_steps()
    assert list(g) == list(f) == ["s1-up", "s2-arch-builds", "s3-apps-run"]
    assert g["s2-arch-builds"] == f["s2-arch-builds"] and g["s3-apps-run"] == f["s3-apps-run"]
    up_f, up_g = f["s1-up"], g["s1-up"]
    assert up_g.timeout == 4410 * 60 and up_f.timeout == 150 * 60
    assert list(up_g.want.output) == [up_f.want.output[0], PHASE46G_CREATED, *up_f.want.output[1:]]
    assert up_g == dataclasses.replace(up_f, timeout=up_g.timeout,
                                       want=dataclasses.replace(up_f.want, output=up_g.want.output))
    # Below the top comment, the file is v2f's but for the names, the timeout, the want and s1-up's comment.
    body_f = PHASE46F.read_text().split("\nname =", 1)[1]
    body_g = PHASE46G.read_text().split("\nname =", 1)[1]
    changed = sorted(set(body_g.splitlines()) - set(body_f.splitlines()))
    assert len(changed) == 7, changed  # name, config, teardown comment, s1-up's two new comment lines, want, timeout


def test_phase46_v2g_dry_runs_clean_and_its_top_comment_says_what_the_wait_means():
    from click.testing import CliRunner

    from cloudgpu.cli import cli

    result = CliRunner().invoke(cli, ["check", "--dry-run", str(PHASE46G)])
    assert result.exit_code == 0, result.output
    assert "No problems found." in result.output
    assert "s1-up            local  timeout 4410m" in result.output
    s = session_mod.load(PHASE46G)
    ceiling_h = sum(st.timeout for st in s.steps) / 3600
    assert 73.5 < ceiling_h < 75  # "about 74 h", nearly all of it polling
    top = PHASE46G.read_text().split("\nname =")[0]
    for needed in ("No region to set by hand", "72 h", "bills nothing", "caffeinate -i", "stay awake",
                   "1-1.5", "$2-3", "about 74 h, almost all of it polling", "counts from the launch",
                   "not from the start of polling", '"arm the cap"', "no leftover `p46g`", "running or terminating",
                   "down -y --skip-sync --delete-filesystem", "Creating filesystem 'p46g' in <region>"):
        assert needed in top, needed
    assert "SET-ME" not in top and "set `region`" not in top
    if PHASE46G_CONFIG.exists():  # the driver's machine: the config as the item describes it (read, never changed)
        import tomllib

        cfg = tomllib.loads(PHASE46G_CONFIG.read_text())
        assert "region" not in cfg and cfg["filesystem"] == "p46g" and cfg["gpu"] == ["gh200"]
        assert cfg["max_hours"] == 72 and cfg["auto_terminate_hours"] == 4
        # s1-up outlasts the whole poll plus phase02-v5's 90 minutes for the boot and install.
        assert _v2g_steps()["s1-up"].timeout >= cfg["max_hours"] * 3600 + 90 * 60
        # What the cap has to cover is what bills: s1-up's boot and install, then the surveys.
        assert 90 * 60 + sum(st.timeout for st in s.steps[1:]) < cfg["auto_terminate_hours"] * 3600


def test_phase46_v2g_billing_cap_is_armed_after_the_launch_not_before_polling():
    # The top comment's claim that the 4 h cap counts from the launch: `up` arms it in its own step, after the
    # step that polls and launches and before the slow install. Arming it before the poll would let 72 h of
    # polling use up the cap; arming it after the install would leave the install uncapped.
    from cloudgpu.local import up_flow

    steps = list(up_flow.UP_STEPS)
    assert steps.index("find or launch the instance") < steps.index("arm the cap") < steps.index("make apps match")
    src = Path(up_flow.__file__).read_text()
    launch, arm = src.index('_step("find or launch the instance")'), src.index('_step("arm the cap")')
    assert launch < src.index("_configure_auto_terminate(cfg", arm) < src.index('_step("make apps match")')


def test_phase46_v2g_every_step_names_the_line_it_proves():
    lines = PHASE46G.read_text().splitlines()
    named = [(m.group(1), m.group(2)) for line in lines if (m := re.match(r'^# (\S+) "([^"]+)"', line))]
    assert set(named) == set(PHASE46F_LINES.items()), set(named) ^ set(PHASE46F_LINES.items())
    starts = [n for n, line in enumerate(lines) if line.strip() == "[[step]]"]
    assert len(starts) == 3 and all(_LINE_COMMENT.match(lines[n - 1]) for n in starts)


def test_phase46_v2g_teardown_touches_only_p46g():
    from click.testing import CliRunner

    from cloudgpu.cli import cli

    body = PHASE46G.read_text().split("\nname =", 1)[1]
    assert not re.search(r"\bp46(?!g)|\bp46f\b|\bsmall\b|\blora\b|v2p02", body)
    out = CliRunner().invoke(cli, ["check", "--dry-run", str(PHASE46G)]).output
    assert f"then teardown: cloudgpu down -C {PHASE46G_CONFIG} -y --skip-sync --delete-filesystem\n" in out


@pytest.mark.parametrize("leftover", [False, True], ids=["fresh", "leftover-p46g"])
def test_phase46_v2g_runs_against_the_fake(tmp_path, monkeypatch, leftover):
    # The fake lists capacity in one region, us-fake-3. With no p46g, `up` creates it there and launches; s1-up's
    # transcript names that region and every want of s1-up the fake can express matches. With a leftover p46g
    # (the prep the top comment asks for, skipped) `up` reuses it and the region want is what fails.
    region = "us-fake-3"
    s, rc, verdict, alive, filesystems = _phase46_run(
        tmp_path, monkeypatch, "v2g", session_path=PHASE46G, filesystem="p46g",
        fake_kwargs={"filesystem": "p46g" if leftover else None, "region": region})
    steps = {st["id"]: st for st in verdict["steps"]}
    transcript = (tmp_path / "out" / steps["s1-up"]["transcript"]).read_text()
    up = _v2g_steps()["s1-up"].want
    unmatched = {p for p in up.output if not re.search(p, transcript, re.M)}
    present = {p for p in up.absent if re.search(p, transcript, re.M)}
    assert not present, present
    assert f"Capacity found: gpu_1x_a10 in {region}" in transcript
    if leftover:
        assert "Creating filesystem" not in transcript
        assert unmatched == PHASE46G_FAKE_CANT | {PHASE46G_CREATED}, unmatched
    else:
        assert f"Creating filesystem 'p46g' in {region}..." in transcript
        assert unmatched == PHASE46G_FAKE_CANT, unmatched
    # Each step fails only on what the fake can't express (PHASE46F_FAKE_PASSES: s2/s3 stubs), and teardown cleans up.
    assert {st["id"] for st in verdict["steps"] if st["status"] == "fail"} == {"s1-up", "s2-arch-builds", "s3-apps-run"}
    reasons = [st.get("reason", "") for st in verdict["steps"] if st["status"] == "fail"]
    assert not any("raised" in r or "placeholder" in r.lower() or "no instance to run on" in r for r in reasons), reasons
    assert rc == 1
    assert verdict["teardown"]["ok"] is True, verdict["teardown"]
    assert not alive and not filesystems  # `down` terminated the instance and deleted p46g


# --- phase46-v3 (a-e): Phase 4 and 6 again, one architecture at a time (item 46-session-v3) -------------------------
#
# phase46-v2a..e were never run for real; an audit found steps that would fail or leave a filesystem billing. The checks
# below that name a fault are also run on the phase46-v2 file that has it, so each is shown to catch it.

V3_ARTIFACTS = "/Users/joshuahill/.otto/runs/16/artifacts"
# Each part's config and what the session counts on it saying (compared with the file itself where it exists).
PHASE46V3 = {
    "a": dict(config="v2-probe-cfg/p46arm-gh200.toml", filesystem="p46arm", gpu=["gh200"], max_hours=72, cap=4, idle=None),
    "b": dict(config="configs/p46init-72h.toml", filesystem="p46arm", gpu=["gh200"], max_hours=72, cap=8, idle=None),
    "c": dict(config="v2-probe-cfg/p46x64-a100.toml", filesystem="p46x64", gpu=["a100"], max_hours=24, cap=4, idle=None),
    "d": dict(config="v2-probe-cfg/p46x64-ceiling.toml", filesystem="p46x64", gpu=["a100"], max_hours=24, cap=0.75, idle=20),
    "e": dict(config="v2-probe-cfg/p46x64-idle.toml", filesystem="p46x64", gpu=["a100"], max_hours=24, cap=3, idle=20),
}
# The `up` that launches (part a's session starts on an instance that is already up), and the parts that delete.
PHASE46V3_LAUNCHES = {"b": "s1-up", "c": "s1-up", "d": "s1-up-arms-ceiling", "e": "s1-up-arms-idle"}
PHASE46V3_DELETES = {"b", "e"}
BOOT_AND_INSTALL = 90 * 60

# Each checklist line's opening words, as in instance-checks.md under "## Phase 4" and "## Phase 6" on 2026-12-27.
PHASE46V3_LINES = {
    "4.1": "on the existing filesystem with flat venvs, `up` on a GH200 migrates venvs/comfyui and venvs/ai-toolkit to "
           "venvs/arm64/<app>",
    "4.2": "on the existing filesystem, `up` moves ComfyUI, ComfyUI-Manager and ai-toolkit to the commits "
           "`cloudgpu pin show` lists",
    "4.3": "a fresh install on a GH200 writes <fs>/cloudgpu/locks/arm64/<app>.txt and on an A100 an x64 one",
    "4.4": "`sudo -u cloudgpu-app touch <venv>/lib/python3*/site-packages/x.pth` refused on both venvs",
    "4.4-vcs lock": "a recorded ai-toolkit package lock (4.3) that holds the git diffusers line installs on a rebuilt "
                    "ai-toolkit venv",
    "6.1": "with a ComfyUI prompt running, then an ai-toolkit job running, then nothing",
    "6.2": "with `idle_terminate_minutes` set (e.g. 20) and `auto_terminate_hours` set",
    "6.3": "a config freshly made by `cloudgpu init --config <name> --ssh-key <key>` has `auto_terminate_hours = 8`",
}
_V3_LINE = re.compile(r'^# (\d\.\d+(?:-vcs lock)?) "([^"]+)" - \S')

# Steps the fake runs to a pass. The rest, `manual` aside, fail there on what only a real instance shows: the fake's `up`
# installs, arms and records nothing it prints; sudo, systemctl, journalctl, curl and git are print-only stubs (so no
# refusal, no guard reading, no ComfyUI answer, no generated image and no dropped connection); there is no venv or lock.
PHASE46V3_FAKE_PASSES = {
    "a": {"s3-probe-comfyui", "s3-probe-ai-toolkit"},
    "b": set(),
    "c": {"s3-probe-comfyui", "s3-probe-ai-toolkit", "s5-mark-start"},
    "d": {"s2-past-idle-window"},
    "e": set(),
}


def _v3_path(part):
    return SESSIONS_DIR / f"phase46-v3{part}.toml"


def _v3_step(part, step_id):
    return {st.id: st for st in session_mod.load(_v3_path(part)).steps}[step_id]


def _v3_scripts(session):
    return [(st.id, st.remote or (st.poll.remote if st.poll else None) or "") for st in session.steps]


def _venvs_removed_while_running(session) -> list[str]:
    """Steps that remove an app's venv without stopping its service earlier in the same step."""
    bad = []
    for sid, script in _v3_scripts(session):
        for m in re.finditer(r"rm -rf ([^\n;&|]*)", script):
            for app in re.findall(r"/venvs/(?:\S+/)?(comfyui|ai-toolkit)\b", m.group(1)):
                if not re.search(rf"systemctl stop [^\n;&|]*(?<![\w-]){app}(?![\w-])", script[:m.start()]):
                    bad.append(f"{sid}: {app}")
    return bad


def _gone_polls_taking_terminating_for_gone(session) -> list[str]:
    """Polls on `lambda instances` that end while Lambda still lists the instance as terminating."""
    iid = "0123456789abcdef0123456789abcdef"
    bad = []
    for st in session.steps:
        if st.poll and st.poll.local == ["lambda", "instances"]:
            pats = [p.replace("{instance_id}", re.escape(iid)) for p in st.poll.want.absent]
            assert any(re.search(p, f"{iid}  active", re.M) for p in pats), st.id
            if not any(re.search(p, f"{iid}  terminating  gpu_1x_a100", re.M) for p in pats):
                bad.append(st.id)
    return bad


def _launch_timeout_too_short(session, step_id: str, max_hours: float) -> bool:
    """Whether the launching `up` would be stopped by the runner while it may still poll, boot or install."""
    st = {s.id: s for s in session.steps}[step_id]
    assert st.local == ["up"] and st.stop_on_fail
    return st.timeout < max_hours * 3600 + BOOT_AND_INSTALL


@pytest.mark.parametrize("part", PHASE46V3)
def test_phase46_v3_session_parses_and_dry_runs_clean(part):
    from click.testing import CliRunner

    from cloudgpu.cli import cli

    cfg = PHASE46V3[part]
    result = CliRunner().invoke(cli, ["check", "--dry-run", str(_v3_path(part))])
    assert result.exit_code == 0, result.output
    assert "No problems found." in result.output
    s = session_mod.load(_v3_path(part))
    config = f"{V3_ARTIFACTS}/{cfg['config']}"
    assert (s.name, s.config) == (f"phase46-v3{part}", config)
    assert s.profiles == [f"{V3_ARTIFACTS}/v3-probe", f"{V3_ARTIFACTS}/v2-probe-aitk"]
    assert s.delete_filesystem is (part in PHASE46V3_DELETES)
    delete = " --delete-filesystem" if part in PHASE46V3_DELETES else ""
    assert f"then teardown: cloudgpu down -C {config} -y --skip-sync{delete}\n" in result.output
    text = _v3_path(part).read_text()
    assert "SET-ME" not in text and "set `region`" not in text
    # Only its own chain's filesystem is named: nothing of phase46-v2's, no other session's, not the person's.
    own = cfg["filesystem"]
    body = text.split("\nname =")[1].replace('"filename_prefix": "p46"', "")  # the images' prefix, not a filesystem
    assert set(re.findall(r"\bp46(?:arm|x64|[a-z])?\b(?!-)", body)) <= {own}
    assert not re.search(r"\bsmall\b(?! images)|\blora\b|v2p02|v2sync|v2-probe46", text)
    top = text.split("\nname =")[0]
    for needed in ("caffeinate -i", "a then b", "c, d, e", "Before running", "Time and cost", "Teardown", "p46arm", "p46x64",
                   "$2.59/h" if cfg["gpu"] == ["gh200"] else "$1.99/h",
                   "MUST BE PRESENT" if part == "c" else "Nobody needs to be present",
                   f"there must be NO {own}" if part in "ac" else f"MUST list {own}"):
        assert needed in top, needed
    if part in "de":
        assert "TERMINATES THIS INSTANCE ON PURPOSE" in top


@pytest.mark.parametrize("part", PHASE46V3)
def test_phase46_v3_config_is_as_the_session_counts_on(part):
    import tomllib

    path = Path(f"{V3_ARTIFACTS}/{PHASE46V3[part]['config']}")
    if not path.exists():  # another machine; or part b's, which `init` makes just before the run
        pytest.skip(f"no {path}")
    text, want = path.read_text(), PHASE46V3[part]
    cfg = tomllib.loads(text)
    assert "SET-ME" not in text and "region" not in cfg
    assert (cfg["filesystem"], cfg["gpu"], cfg["max_hours"]) == (want["filesystem"], want["gpu"], want["max_hours"])
    assert (cfg["auto_terminate_hours"], cfg.get("idle_terminate_minutes")) == (want["cap"], want["idle"])


def test_phase46_v3_config_check_catches_a_region_left_to_fill_in(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "V3_ARTIFACTS", str(tmp_path))
    path = tmp_path / PHASE46V3["d"]["config"]
    path.parent.mkdir()
    good = ('gpu = ["a100"]\nfilesystem = "p46x64"\nmax_hours = 24\nauto_terminate_hours = 0.75\n'
            'idle_terminate_minutes = 20\n')
    path.write_text(good)
    test_phase46_v3_config_is_as_the_session_counts_on("d")
    path.write_text(good + 'region = "SET-ME"\n')
    with pytest.raises(AssertionError):
        test_phase46_v3_config_is_as_the_session_counts_on("d")


def test_phase46_v3_line_check_holds_where_there_is_no_checklist(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "INSTANCE_CHECKS", tmp_path / "instance-checks.md")
    test_phase46_v3_every_step_names_the_line_it_proves_and_every_line_is_named()


def test_phase46_v3b_top_comments_sed_makes_the_config_from_what_init_writes():
    import subprocess
    import tomllib

    from cloudgpu.local import configs

    made = configs._toml_template("p46init", filesystem="p46arm", gpu=["gh200"], ssh_key="mini")
    script = re.search(r"sed '([^']+)' configs/p46init\.toml > configs/p46init-72h\.toml", _v3_path("b").read_text()).group(1)
    out = subprocess.run(["sed", script], input=made, capture_output=True, text=True, check=True).stdout
    changed = [(a, b) for a, b in zip(made.splitlines(), out.splitlines(), strict=True) if a != b]
    assert len(changed) == 1 and changed[0][0].startswith("max_hours"), changed
    cfg, want = tomllib.loads(out), PHASE46V3["b"]
    assert (cfg["filesystem"], cfg["gpu"], cfg["max_hours"], cfg["auto_terminate_hours"]) == (
        want["filesystem"], want["gpu"], want["max_hours"], want["cap"])
    assert "idle_terminate_minutes" not in cfg and "region" not in cfg


@pytest.mark.parametrize("part", PHASE46V3)
def test_phase46_v3_has_none_of_the_audits_faults(part):
    s = session_mod.load(_v3_path(part))
    assert _venvs_removed_while_running(s) == []
    assert _gone_polls_taking_terminating_for_gone(s) == []
    if part in PHASE46V3_LAUNCHES:
        assert not _launch_timeout_too_short(s, PHASE46V3_LAUNCHES[part], PHASE46V3[part]["max_hours"])
    else:
        assert _v3_step(part, "s2-up").timeout == BOOT_AND_INSTALL  # part a's instance is already up


def test_phase46_v3_fault_checks_catch_the_phase46_v2_files_that_have_them():
    v2 = {p: session_mod.load(SESSIONS_DIR / f"phase46-v2{p}.toml") for p in PHASE46}
    assert _venvs_removed_while_running(v2["b"]) == ["s6-freeze-then-delete: comfyui"]
    assert _gone_polls_taking_terminating_for_gone(v2["c"]) == ["s10-gone"]
    assert _gone_polls_taking_terminating_for_gone(v2["e"]) == ["s14-gone"]
    assert _launch_timeout_too_short(v2["d"], "s11-up", 12)  # `init`'s own max_hours


@pytest.mark.parametrize("part", ["d", "e"])
def test_phase46_v3_gone_poll_ends_on_absent_or_terminated_within_90_minutes(part):
    st = _v3_step(part, "s3-gone")
    iid = "0123456789abcdef0123456789abcdef"
    (pattern,) = [p.replace("{instance_id}", iid) for p in st.poll.want.absent]
    for status in ("booting", "active", "unhealthy", "terminating", "preempted"):
        assert re.search(pattern, f"{iid}  {status}  1.2.3.4", re.M), status
    assert not re.search(pattern, f"{iid}  terminated  1.2.3.4", re.M)
    assert not re.search(pattern, "No running instances", re.M)
    assert st.within == 90 * 60


def _named_lines(path) -> dict[str, list[tuple[str, str]]]:
    """Each step's line comments, directly above its [[step]]: id -> [(line, quoted words)]."""
    lines = path.read_text().splitlines()
    named = {}
    for n, line in enumerate(lines):
        if line.strip() == "[[step]]":
            above = []
            while m := _V3_LINE.match(lines[n - 1 - len(above)]):
                above.append((m.group(1), m.group(2)))
            named[lines[n + 1].split('"')[1]] = above
    return named


def _v3_checklist_has(label: str, words: str, text: str) -> bool:
    """Whether the label's own section has its line, however it is marked, opening with the words."""
    section = text.split(f"\n## Phase {label[0]}\n", 1)[1].split("\n## ", 1)[0]
    # 4.4-vcs lock's line has no parenthesis after its label, unlike the others.
    return bool(re.search(rf"^- {_CHECKLIST_MARKS}{re.escape(label)}(?: \([^)]*\)[^:]*)?: {re.escape(words)}", section, re.M))


def test_phase46_v3_every_step_names_the_line_it_proves_and_every_line_is_named():
    seen = set()
    for part in PHASE46V3:
        named = _named_lines(_v3_path(part))
        assert list(named) == [st.id for st in session_mod.load(_v3_path(part)).steps]
        assert not [sid for sid, above in named.items() if not above], part
        for sid, above in named.items():
            for label, words in above:
                assert PHASE46V3_LINES[label] == words, (part, sid, label)
                seen.add(label)
    assert seen == set(PHASE46V3_LINES)
    if INSTANCE_CHECKS.exists():  # the driver's machine
        text = INSTANCE_CHECKS.read_text()
        for label, words in PHASE46V3_LINES.items():
            assert _v3_checklist_has(label, words, text), f"{INSTANCE_CHECKS.name}: no line is {label}'s opening with {words!r}"


@pytest.mark.parametrize("mark", ["", "[x] (2026-12-28, check-runs/made-up: \"it holds\", 1) both) ", "[!] (s1-up failed) ",
                                  "(half holds (GH200), the rest waits) "])
def test_phase46_v3_checklist_check_holds_however_the_lines_are_marked(tmp_path, monkeypatch, mark):
    def checklist(lines):
        text = "# Checks\n"
        for phase in "46":
            text += f"\n## Phase {phase}\nA note.\n" + "".join(
                f"- {mark}{label}{'' if 'lock' in label else ' (aaaaaaa, bbbbbbb)'}: {words} and more\n"
                for label, words in lines.items() if label[0] == phase)
        path = tmp_path / "instance-checks.md"
        path.write_text(text)
        monkeypatch.setitem(globals(), "INSTANCE_CHECKS", path)

    checklist(PHASE46V3_LINES)
    test_phase46_v3_every_step_names_the_line_it_proves_and_every_line_is_named()
    checklist({**PHASE46V3_LINES, "4.4-vcs lock": "something else"})
    with pytest.raises(AssertionError, match="4.4-vcs lock"):
        test_phase46_v3_every_step_names_the_line_it_proves_and_every_line_is_named()


def test_phase46_v3c_order_rebuild_then_hands_on_then_profiles():
    s = session_mod.load(_v3_path("c"))
    ids = [st.id for st in s.steps]
    steps = {st.id: st for st in s.steps}
    order = ["s1-up", "s2-install-refused-comfyui", "s3-diffusers-in-lock", "s3-freeze-then-delete", "s3-up-from-locks",
             "s3-freeze-identical", "s4-queue", "s4-comfyui-active", "s4-images", "s5-mark-start", "s5-HANDS-manager-install",
             "s5-HANDS-aitk-job-running", "s5-aitk-database", "s5-HANDS-job-stopped-idle", "s6-up-profiles", "s6-nodes-load"]
    assert [i for i in ids if i in order] == order
    # No fixed windows: every hands-on part is its instructions, then a poll of 30 min at most that names itself.
    assert not [st.id for st in s.steps if st.kind == "wait"]
    manual = [n for n, st in enumerate(s.steps) if st.kind == "manual"]
    hands = [n for n, sid in enumerate(ids) if "HANDS" in sid]
    assert len(manual) == 3 and hands == [n + 1 for n in manual]
    for n in hands:
        assert s.steps[n].kind == "poll" and s.steps[n].within == 30 * 60
        assert ids[n] in s.steps[n - 1].manual  # the instructions name the step that waits for them
    # The locks are pulled before the job is stopped: once it is idle the session moves on.
    last = s.steps[manual[-1]].manual
    assert last.index("lock pull") < last.index("lock show") < last.index("stop the ai-toolkit job")
    # The rebuild needs no pulled lock: `up` is wanted to name the recorded ones, not the repo's copy.
    from cloudgpu.remote import locks as locks_mod

    for app in locks_mod.LOCK_APPS:
        want = [p for p in steps["s3-up-from-locks"].want.output if p.startswith(f"Installing {app} ")]
        said = f">>> Installing {app} from its package lock "
        assert re.search(want[0], said + locks_mod.recorded_lock_path("/lambda/nfs/p46x64/cloudgpu", "x64", app))
        assert not re.search(want[0], said + f"/lambda/nfs/p46x64/cloudgpu/remote/locks/x64/{app}.txt")
    assert steps["s6-up-profiles"].local[2].endswith(",qwen-image,krea2") and steps["s6-up-profiles"].timeout == 120 * 60


def _v3_bash(tmp_path, script: str, **stubs: str):
    """Run a step's remote script in bash, as the runner does, with these commands stubbed."""
    import os
    import subprocess

    from cloudgpu.check.runner import REMOTE_PRELUDE

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name, body in stubs.items():
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    r = subprocess.run(["bash", "-c", REMOTE_PRELUDE + script], capture_output=True, text=True, timeout=60,
                       env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"})
    return r.returncode, r.stdout + r.stderr


@pytest.mark.parametrize("wrong", [None, "comfyui", "comfyui-manager", "ai-toolkit", "no-git"])
def test_phase46_v3a_s3_heads_compares_each_repo_with_the_instances_pins(tmp_path, wrong):
    from cloudgpu.check.runner import check_want

    step = _v3_step("a", "s3-heads")
    pins = json.loads((SESSIONS_DIR.parent / "src/cloudgpu/remote/pins.json").read_text())
    remote = tmp_path / "fs" / "cloudgpu" / "remote"
    remote.mkdir(parents=True)
    (remote / "pins.json").write_text(json.dumps(pins))
    heads = {name: "0" * 40 if name == wrong else pin["commit"] for name, pin in pins.items()}
    # Stands in for `sudo -u cloudgpu-app -H git -C <repo> rev-parse HEAD`; anything else (no -H) is refused.
    sudo = ('[ "$*" = "-u cloudgpu-app -H git -C $6 rev-parse HEAD" ] || exit 9\ncase "$6" in\n'
            f'*/ComfyUI-Manager) echo {heads["comfyui-manager"]};;\n*/apps/comfyui) echo {heads["comfyui"]};;\n'
            f'*/apps/ai-toolkit) echo {heads["ai-toolkit"]};;\nesac')
    code, out = _v3_bash(tmp_path, step.remote.replace("{persistent_dir}", str(tmp_path / "fs")),
                         sudo="echo 'fatal: detected dubious ownership' >&2; exit 128" if wrong == "no-git" else sudo)
    assert check_want(step, code, out)[0] is (wrong is None), out


def test_phase46_v3c_s6_nodes_load_judges_only_the_last_start(tmp_path):
    from cloudgpu.check.runner import check_want

    step = _v3_step("c", "s6-nodes-load").poll
    nodes = "/lambda/nfs/p46x64/apps/comfyui/custom_nodes"
    good = [f"   0.1 seconds: {nodes}/comfyui-krea2edit", f"   0.2 seconds: {nodes}/ComfyUI_QwenVL_PromptCaption"]
    bad = f"   0.0 seconds (IMPORT FAILED): {nodes}/"

    def holds(*starts):
        log = "".join("run_comfyui[1]: Import times for custom nodes:\n" + "\n".join(s) + "\nStarting server\n" for s in starts)
        (tmp_path / "journal").write_text(log)
        code, out = _v3_bash(tmp_path, step.remote, sudo=f"cat '{tmp_path}/journal'")
        return check_want(step, code, out)[0]

    assert holds(good)
    assert holds([bad + "ComfyUI-KJNodes"], good)  # the start before s3's nodes had their requirements back
    assert holds([*good, bad + "ComfyUI-Impact-Pack"])  # the node whose install s5 wanted refused
    assert not holds(good, [*good, bad + "ComfyUI-KJNodes"])
    assert not holds(good, [good[0], bad + "ComfyUI_QwenVL_PromptCaption"])
    assert not holds(good, good[:1])
    assert not holds()


def test_phase46_v3d_and_e_wants_match_what_up_and_the_guard_print():
    for part, step_id in (("d", "s1-up-arms-ceiling"), ("e", "s1-up-arms-idle")):
        cfg = PHASE46V3[part]
        (want,) = [p for p in _v3_step(part, step_id).want.output if p.startswith("Arming")]
        assert re.search(want, f"Arming auto-terminate ({cfg['cap']:g}h, or after {cfg['idle']:g} minutes idle)...")
    # The wait is past the idle window and leaves the cap time to spare; the reading wanted after it is a late one.
    cfg = PHASE46V3["d"]
    wait = _v3_step("d", "s2-past-idle-window").wait / 60
    assert cfg["idle"] < wait == 26 < cfg["cap"] * 60 - 15
    (want,) = [p for p in _v3_step("d", "s2-active-readings").want.output if "deadline" in p]

    def said(minutes_after_arming):
        return f">>> deadline in {(cfg['cap'] * 60 - minutes_after_arming) / 60:.1f}h; nothing to do"

    assert all(re.search(want, said(m)) for m in range(21, 41))
    assert not any(re.search(want, said(m)) for m in range(0, 18))
    # Following the ceiling outlasts what is left of the cap plus the guard's 5-minute timer.
    assert _v3_step("d", "s3-ceiling-fires").timeout / 60 >= cfg["cap"] * 60 - wait + 5 + 10
    # Enough prompts for the whole cap even at a third of the minute each one takes.
    prompts = int(re.search(r"seq 2 (\d+)", _v3_step("d", "s1-flood").remote).group(1)) - 1
    assert prompts / 3 > cfg["cap"] * 60


@pytest.mark.parametrize("part", PHASE46V3)
def test_phase46_v3_runs_against_the_fake(tmp_path, monkeypatch, part):
    s, rc, verdict, alive, filesystems = _phase46_run(tmp_path, monkeypatch, part, session_path=_v3_path(part))
    by_status: dict[str, set[str]] = {}
    for st in verdict["steps"]:
        by_status.setdefault(st["status"], set()).add(st["id"])
    assert by_status.get("manual", set()) == {st.id for st in s.steps if st.kind == "manual"}
    assert by_status.get("pass", set()) == PHASE46V3_FAKE_PASSES[part], by_status
    assert "not-run" not in by_status, by_status  # _phase46_run clears stop_on_fail
    reasons = [st.get("reason", "") for st in verdict["steps"] if st["status"] == "fail"]
    assert not any("raised" in r or "placeholder" in r.lower() or "no instance to run on" in r for r in reasons), reasons
    assert rc == 1
    assert verdict["teardown"]["ok"] is True, verdict["teardown"]
    assert not alive  # nothing left billing
    assert bool(filesystems) is (part not in PHASE46V3_DELETES)  # b and e delete their chain's filesystem


# --- phase46-v4 (a-d): a new GH200 session, and v3c..e with the touch steps corrected (item 46-session-v4) ----------
#
# phase46-v3a's real run showed its touch steps could never pass, and v3b wanted a line a healthy repeat `up` never
# prints. v4 is held to v3's fault checks too, and each v3 step that was wrong is shown to fail the check that v4 passes.

PHASE46V4 = {
    "a": dict(config="configs/p46init4-72h.toml", filesystem="p46arm4", gpu=["gh200"], max_hours=72, cap=8, idle=None),
    "b": PHASE46V3["c"], "c": PHASE46V3["d"], "d": PHASE46V3["e"],
}
PHASE46V4_FROM = {"b": "c", "c": "d", "d": "e"}  # each part's phase46-v3 part
PHASE46V4_LAUNCHES = {"a": ["s1-up", "s4-up-second-gh200"], "b": ["s1-up"], "c": ["s1-up-arms-ceiling"], "d": ["s1-up-arms-idle"]}
PHASE46V4_DELETES = {"a", "d"}
PHASE46V4_REPEAT_UPS = ["s2-up-again", "s4-up-second-gh200"]
PHASE46V4_TOUCHES = [("a", "s1", "arm64", "comfyui"), ("a", "s1", "arm64", "ai-toolkit"), ("b", "s2", "x64", "comfyui"),
                     ("b", "s2", "x64", "ai-toolkit")]
# Proved by part b's teardown, which isn't a step: its top comment names it.
PHASE46V4_TEARDOWN_LINE = ("46-runner-fix", "a real session with `delete_filesystem = false` ends with teardown ok")
# As PHASE46V3_FAKE_PASSES. Part a's instance is terminated by the test in the guard's place, so its s3 steps pass.
PHASE46V4_FAKE_PASSES = {
    "a": {"s3-autoterminate", "s3-gone", "s4-probe-comfyui", "s4-probe-ai-toolkit"},
    **{new: PHASE46V3_FAKE_PASSES[old] for new, old in PHASE46V4_FROM.items()},
}

# What a healthy repeat `up` prints about the apps: check-runs/phase3-v10-20261207T021129Z, transcripts/36-s8-up-again.txt,
# L86-L104 (a new instance on a filesystem that already held both apps).
REAL_REPEAT_UP = """\
Step 4/8: make apps match
Recovering existing apps from persistent storage...
>>> Found 2 app(s) to recover: comfyui, ai-toolkit
>>> Recovering comfyui...
>>> Recovering ComfyUI...
>>> Launch script created: /lambda/nfs/v2sync10/cloudgpu/bin/comfyui
Created symlink /etc/systemd/system/multi-user.target.wants/comfyui.service → /etc/systemd/system/comfyui.service.
>>> Service 'comfyui' enabled and started (systemd, restarts on boot/crash).
>>> ComfyUI recovery complete!
>>> comfyui recovered successfully
>>> Recovering ai-toolkit...
>>> Recovering AI Toolkit...
>>> Launch script created: /lambda/nfs/v2sync10/cloudgpu/bin/ai-toolkit
Created symlink /etc/systemd/system/multi-user.target.wants/ai-toolkit.service → /etc/systemd/system/ai-toolkit.service.
>>> Service 'ai-toolkit' enabled and started (systemd, restarts on boot/crash).
>>> AI Toolkit recovery complete!
>>> ai-toolkit recovered successfully
>>> Added cloudgpu/bin to PATH in .bashrc
>>> Recovery complete!
"""


def _v4_path(part):
    return SESSIONS_DIR / f"phase46-v4{part}.toml"


def _v4_step(part, step_id):
    return {st.id: st for st in session_mod.load(_v4_path(part)).steps}[step_id]


@pytest.mark.parametrize("part", PHASE46V4)
def test_phase46_v4_session_parses_and_dry_runs_clean(part):
    from click.testing import CliRunner

    from cloudgpu.cli import cli

    cfg, own = PHASE46V4[part], PHASE46V4[part]["filesystem"]
    result = CliRunner().invoke(cli, ["check", "--dry-run", str(_v4_path(part))])
    assert result.exit_code == 0, result.output
    assert "No problems found." in result.output
    s = session_mod.load(_v4_path(part))
    config = f"{V3_ARTIFACTS}/{cfg['config']}"
    assert (s.name, s.config) == (f"phase46-v4{part}", config)
    assert s.profiles == [f"{V3_ARTIFACTS}/v3-probe", f"{V3_ARTIFACTS}/v2-probe-aitk"]
    assert s.delete_filesystem is (part in PHASE46V4_DELETES)
    delete = " --delete-filesystem" if part in PHASE46V4_DELETES else ""
    assert f"then teardown: cloudgpu down -C {config} -y --skip-sync{delete}\n" in result.output
    text = _v4_path(part).read_text()
    assert "SET-ME" not in text and "set `region`" not in text
    top, body = text.split("\nname =")
    body = body.replace('"filename_prefix": "p46"', "")  # the images' prefix, not a filesystem
    assert set(re.findall(r"\bp46(?:arm\d*|x64|[a-z])?\b(?!-)", body)) <= {own}
    assert not re.search(r"\bsmall\b(?! images)|\blora\b|v2p02|v2sync|v2-probe46", text)
    for needed in (f"part {part} of d", f"caffeinate -i cloudgpu check sessions/phase46-v4{part}.toml", "a alone", "b, c, d",
                   "phase46-v2a..e and phase46-v3b..e, none of which are to be run", "Before running", "Time and cost",
                   "Teardown", "p46arm4", "p46x64", "$2.59/h" if part == "a" else "$1.99/h",
                   "MUST BE PRESENT" if part == "b" else "Nobody needs to be present",
                   f"there must be NO {own}" if part in "ab" else f"MUST list {own}"):
        assert needed in top, needed
    assert ("TERMINATES TH" in top) is (part != "b")  # the guard ends a's first instance, and c's and d's only one
    if part == "a":
        assert not [st.id for st in s.steps if st.kind == "manual"]


@pytest.mark.parametrize("part", PHASE46V4)
def test_phase46_v4_config_is_as_the_session_counts_on(part):
    import tomllib

    path = Path(f"{V3_ARTIFACTS}/{PHASE46V4[part]['config']}")
    if not path.exists():
        pytest.skip(f"no {path}")  # another machine
    text, want = path.read_text(), PHASE46V4[part]
    cfg = tomllib.loads(text)
    assert "SET-ME" not in text and "region" not in cfg
    assert (cfg["filesystem"], cfg["gpu"], cfg["max_hours"]) == (want["filesystem"], want["gpu"], want["max_hours"])
    assert (cfg["auto_terminate_hours"], cfg.get("idle_terminate_minutes")) == (want["cap"], want["idle"])
    if part == "a":  # 6.3 is about what `init` writes, so nothing but max_hours may have been changed
        made = path.with_name("p46init4.toml").read_text()
        changed = [(a, b) for a, b in zip(made.splitlines(), text.splitlines(), strict=True) if a != b]
        assert len(changed) == 1 and changed[0][0].startswith("max_hours = 12 "), changed


@pytest.mark.parametrize("part", PHASE46V4)
def test_phase46_v4_has_none_of_the_audits_faults(part):
    s = session_mod.load(_v4_path(part))
    assert _venvs_removed_while_running(s) == []
    assert _gone_polls_taking_terminating_for_gone(s) == []
    for step_id in PHASE46V4_LAUNCHES[part]:
        assert not _launch_timeout_too_short(s, step_id, PHASE46V4[part]["max_hours"]), step_id
    for st in s.steps:
        if st.poll and st.poll.local == ["lambda", "instances"]:
            assert st.within == 90 * 60


def test_phase46_v4_every_step_names_the_line_it_proves_and_every_line_is_named():
    seen = set()
    for part in PHASE46V4:
        named = _named_lines(_v4_path(part))
        assert list(named) == [st.id for st in session_mod.load(_v4_path(part)).steps]
        assert not [sid for sid, above in named.items() if not above], part
        for sid, above in named.items():
            for label, words in above:
                assert PHASE46V3_LINES[label] == words, (part, sid, label)
                seen.add(label)
    assert seen == set(PHASE46V3_LINES)
    label, words = PHASE46V4_TEARDOWN_LINE
    top = _v4_path("b").read_text().split("\nname =")[0]
    assert f'{label} "{words}"' in top and not session_mod.load(_v4_path("b")).delete_filesystem
    if INSTANCE_CHECKS.exists():  # the driver's machine
        text = INSTANCE_CHECKS.read_text()
        for label, words in [*PHASE46V3_LINES.items(), PHASE46V4_TEARDOWN_LINE]:
            assert _v3_checklist_has(label, words, text), f"{INSTANCE_CHECKS.name}: no line is {label}'s opening with {words!r}"


@pytest.mark.parametrize("mark", [None, "", "[x] (2026-12-28, check-runs/made-up: \"it holds\", 1) both) ", "[!] (b failed) "])
def test_phase46_v4_line_check_holds_however_the_checklist_is_marked_or_without_one(tmp_path, monkeypatch, mark):
    path = tmp_path / "instance-checks.md"
    monkeypatch.setitem(globals(), "INSTANCE_CHECKS", path)

    def checklist(lines):
        path.write_text("# Checks\n" + "".join(
            f"\n## Phase {phase}\nA note.\n" + "".join(
                f"- {mark}{label}{'' if '-' in label else ' (aaaaaaa, bbbbbbb)'}: {words} and more\n"
                for label, words in lines.items() if label[0] == phase) for phase in "46"))

    lines = {**PHASE46V3_LINES, PHASE46V4_TEARDOWN_LINE[0]: PHASE46V4_TEARDOWN_LINE[1]}
    if mark is not None:
        checklist(lines)
    test_phase46_v4_every_step_names_the_line_it_proves_and_every_line_is_named()
    if mark is not None:
        checklist({**lines, "46-runner-fix": "something else"})
        with pytest.raises(AssertionError, match="46-runner-fix"):
            test_phase46_v4_every_step_names_the_line_it_proves_and_every_line_is_named()


def _touch_holds(tmp_path, step, arch, app, case) -> tuple[bool, str]:
    """Run a touch step on a made-up venv tree, `sudo` running the command as this user; whether its want holds."""
    from cloudgpu.check.runner import check_want

    fs = tmp_path / "fs"
    site = fs / "venvs" / arch / app / "lib" / "python3.10" / "site-packages"
    if case != "missing":
        site.mkdir(parents=True)
        site.chmod(0o555 if case == "refused" else 0o755)
    try:
        sudo = '[ "$1 $2 $3" = "-u cloudgpu-app touch" ] || exit 9\nshift 2\nexec "$@"'
        code, out = _v3_bash(tmp_path, step.remote.replace("{persistent_dir}", str(fs)), sudo=sudo)
        assert (site / "x.pth").exists() is (case == "writable" and code == 0), out
    finally:
        if case != "missing":
            site.chmod(0o755)
    return check_want(step, code, out)[0], out


@pytest.mark.parametrize("case", ["refused", "writable", "missing"])
@pytest.mark.parametrize("part,section,arch,app", PHASE46V4_TOUCHES)
def test_phase46_v4_touch_step_passes_only_when_the_venv_refuses_the_write(tmp_path, part, section, arch, app, case):
    import os

    if case == "refused" and os.geteuid() == 0:
        pytest.skip("root can write a read-only directory")
    holds, out = _touch_holds(tmp_path, _v4_step(part, f"{section}-touch-refused-{app}"), arch, app, case)
    assert holds is (case == "refused"), out


def test_phase46_v4_touch_want_takes_linuxs_own_words_but_not_an_unexpanded_path():
    from cloudgpu.check.runner import check_want

    for part, section, arch, app in PHASE46V4_TOUCHES:
        step = _v4_step(part, f"{section}-touch-refused-{app}")

        def said(python, why, arch=arch, app=app):
            return f"touch: cannot touch '/lambda/nfs/p46/venvs/{arch}/{app}/lib/{python}/site-packages/x.pth': {why}\n"

        assert check_want(step, 1, said("python3.10", "Permission denied"))[0]
        assert not check_want(step, 1, said("python3*", "Permission denied"))[0]
        assert not check_want(step, 1, said("python3*", "No such file or directory"))[0]  # phase46-v3a's real output
        assert not check_want(step, 1, "touch: cannot touch '/x.pth': Permission denied\n")[0]


@pytest.mark.parametrize("part,step_id,arch,app", [("a", "s3-touch-refused-comfyui", "arm64", "comfyui"),
                                                   ("c", "s2-touch-refused-comfyui", "x64", "comfyui"),
                                                   ("c", "s2-touch-refused-ai-toolkit", "x64", "ai-toolkit")])
def test_phase46_v3_touch_steps_fail_even_on_a_venv_that_refuses_the_write(tmp_path, part, step_id, arch, app):
    holds, out = _touch_holds(tmp_path, _v3_step(part, step_id), arch, app, "refused")
    assert not holds and "python3*/site-packages/x.pth" in out and "No such file" in out, out


def _repeat_up_said(step_id):
    """REAL_REPEAT_UP with the lines about the instance around it that the step also wants."""
    if step_id == "s2-up-again":
        return REAL_REPEAT_UP
    return ("Launched gpu_1x_gh200 in us-east-3 at 192.222.58.76 ($2.59/hr).\n" + REAL_REPEAT_UP
            + "Arming auto-terminate (8h)...\n")


@pytest.mark.parametrize("step_id", PHASE46V4_REPEAT_UPS)
def test_phase46_v4a_nothing_rebuilt_holds_on_a_real_repeat_up_and_fails_on_a_rebuild(step_id):
    from cloudgpu.check.runner import check_want

    step, said = _v4_step("a", step_id), _repeat_up_said(step_id)
    assert check_want(step, 0, said)[0], check_want(step, 0, said)
    for rebuilt in (">>> [22:31:05Z +3m12s] Creating venv (for PyTorch)...", ">>> Venv missing, recreating...",
                    ">>> PyTorch CUDA broken, rebuilding venv...", ">>> comfyui's last install failed; installing it again...",
                    ">>> /lambda/nfs/p46arm4/venvs/arm64/comfyui isn't sealed against cloudgpu-app (an earlier version shared it); ",
                    ">>> Moved /lambda/nfs/p46arm4/venvs/comfyui to /lambda/nfs/p46arm4/venvs/arm64/comfyui (built on arm64)",
                    ">>> Installing comfyui from its package lock /lambda/nfs/p46arm4/cloudgpu/locks/arm64/comfyui.txt",
                    ">>> Recorded package lock /lambda/nfs/p46arm4/cloudgpu/locks/arm64/comfyui.txt",
                    "Traceback (most recent call last):"):
        assert not check_want(step, 0, said + rebuilt + "\n")[0], rebuilt
    for app in ("comfyui", "ai-toolkit"):
        assert not check_want(step, 0, said.replace(f"{app} recovered successfully", ""))[0], app
    # The second one must be a new GH200, not the first still running.
    if step_id == "s4-up-second-gh200":
        assert not check_want(step, 0, REAL_REPEAT_UP + "Arming auto-terminate (8h)...\n")[0]


def test_phase46_v3b_s1_up_would_have_failed_on_a_real_repeat_up():
    from cloudgpu.check.runner import check_want

    ok, why = check_want(_v3_step("b", "s1-up"), 0, _repeat_up_said("s4-up-second-gh200"))
    assert not ok and "Venv already exists" in why, why


def test_phase46_v4a_goes_through_both_instances_in_order():
    s = session_mod.load(_v4_path("a"))
    assert [st.id for st in s.steps] == [
        "s1-up", "s1-guard-state", "s1-touch-refused-comfyui", "s1-touch-refused-ai-toolkit", "s2-up-again", "s2-status-pins",
        "s3-autoterminate", "s3-gone", "s4-up-second-gh200", "s4-status-pins", "s4-services-python", "s4-probe-comfyui",
        "s4-probe-ai-toolkit"]
    assert _v4_step("a", "s3-autoterminate").local == ["autoterminate", "0.1"]


@pytest.mark.parametrize("part", PHASE46V4_FROM)
def test_phase46_v4_b_to_d_are_v3_c_to_e_but_for_the_touch_steps_and_cross_references(part):
    old = PHASE46V4_FROM[part]
    # In one pass: c becomes b and d becomes c, so one after the other would turn a d into b.
    was = _v3_path(old).read_text().split("\nname =")[1]
    was = re.sub(r"\bpart ([c-e])\b", lambda m: "part " + {v: k for k, v in PHASE46V4_FROM.items()}[m.group(1)], was)
    was = was.replace(f"phase46-v3{old}", f"phase46-v4{part}").splitlines()
    now = _v4_path(part).read_text().split("\nname =")[1].splitlines()
    assert len(was) == len(now)
    step_id, changed = None, []
    for a, b in zip(was, now, strict=True):
        if b.startswith("id = "):
            step_id = b.split('"')[1]
        if a != b:
            changed.append((step_id, b.split(" = ")[0]))
    touches = ["s2-touch-refused-comfyui", "s2-touch-refused-ai-toolkit"] if part == "b" else []
    assert changed == [(t, key) for t in touches for key in ("remote", "want")]


@pytest.mark.parametrize("part", PHASE46V4)
def test_phase46_v4_runs_against_the_fake(tmp_path, monkeypatch, part):
    import dataclasses

    def guard_fires(st):
        """The fake has no guard, so part a's first instance is terminated here where `autoterminate` would have it go."""
        return dataclasses.replace(st, local=["lambda", "terminate", "-y", "{instance_id}"]) if st.id == "s3-autoterminate" else st

    s, rc, verdict, alive, filesystems = _phase46_run(tmp_path, monkeypatch, part, session_path=_v4_path(part), edit=guard_fires)
    by_status: dict[str, set[str]] = {}
    for st in verdict["steps"]:
        by_status.setdefault(st["status"], set()).add(st["id"])
    assert by_status.get("manual", set()) == {st.id for st in s.steps if st.kind == "manual"}
    assert by_status.get("pass", set()) == PHASE46V4_FAKE_PASSES[part], by_status
    assert "not-run" not in by_status, by_status  # _phase46_run clears stop_on_fail
    reasons = [st.get("reason", "") for st in verdict["steps"] if st["status"] == "fail"]
    assert not any("raised" in r or "placeholder" in r.lower() or "no instance to run on" in r for r in reasons), reasons
    if part == "a":  # both `up`s launched, the second after the first instance had gone
        said = {p.name.split("-", 1)[1]: p.read_text() for p in (tmp_path / "out" / "transcripts").glob("*-up*.txt")}
        launched = {name: re.findall(r"^Launched (\S+); waiting", text, re.M) for name, text in said.items()}
        first, again, second = (launched[f"{i}.txt"] for i in ("s1-up", "s2-up-again", "s4-up-second-gh200"))
        assert len(first) == len(second) == 1 and first != second and again == [], launched
    assert rc == 1
    assert verdict["teardown"]["ok"] is True, verdict["teardown"]
    assert not alive  # nothing left billing
    assert bool(filesystems) is (part not in PHASE46V4_DELETES)
