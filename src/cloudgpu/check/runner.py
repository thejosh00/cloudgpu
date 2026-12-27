"""Run a session: every step in order, teardown always, then transcripts, verdict.json and a table.

Local steps run the real CLI in a subprocess (argv, never a shell). Remote steps go through a
transport: ssh (`ssh.ssh_run`) for real, or local bash in a sandbox dir when
CLOUDGPU_TEST_CHECK_TRANSPORT=local-bash (tests only, so whole sessions run against the fake Lambda).
Teardown is `cloudgpu down -y --skip-sync [--delete-filesystem]`, confirmed through liveness: `down` is done once
Lambda shows the instance `terminating`, so the runner then waits, for a bounded time, for it to go. A session's
`[teardown] want` is checked against that `down`'s output and recorded as its own line (`teardown_want` in
verdict.json, `teardown-want` in the table); `down` itself is never a step.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import click

from cloudgpu.check import transcript
from cloudgpu.check.session import Session, SessionError, Step, command_path, config_flag_value
from cloudgpu.check.session import load as load_session

TRANSPORT_ENV = "CLOUDGPU_TEST_CHECK_TRANSPORT"  # "local-bash": tests only
RAISE_AFTER_ENV = "CLOUDGPU_TEST_CHECK_RAISE_AFTER"  # tests only: the runner raises after this step id
REMOTE_PRELUDE = "set +H; set -o pipefail\n"
TEARDOWN_TIMEOUT = 1800
# How long the teardown waits for a `terminating` instance to go, and how often it asks. Lambda has kept one
# `terminating` for more than 40 minutes, so this is about twice that.
TERMINATING_WAIT_SECONDS = 90 * 60
TERMINATING_POLL_SECONDS = 30
TERMINATING_PROGRESS_SECONDS = 60  # a line this often says it is still waiting
GROUP_GRACE = 5  # seconds between SIGTERM and SIGKILL to a timed-out command's process group, and after
# want.timed_out: the step passes only if the runner ended it at its timeout within this long after it.
TIMEOUT_OVERRUN_LIMIT = 60
LIVE_PREFIX = "    | "  # each line of a running step's output, as it is printed
EXIT_FAILED = 1
EXIT_TEARDOWN_FAILED = 3
EXIT_INTERRUPTED = 130


# The width rich gets in a local step's child (see _start): wider than any line cloudgpu prints, so nothing
# it says is wrapped in the capture.
LOCAL_COLUMNS = 1000


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Clock:
    """Wall time, monotonic time and sleeping, in one place so tests can inject a fake."""

    def now(self) -> str:
        return _now()

    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


def _shown(step: Step) -> str:
    if step.kind == "local":
        return "cloudgpu " + shlex.join(step.local or [])
    if step.kind == "wait":
        return f"wait {step.wait:.0f}s"
    if step.kind == "probe" and step.probe:
        return f"GET http://localhost{step.probe['path']} through cloudgpu forward -p {step.probe['port']}"
    if step.kind == "interrupt":
        return f"cloudgpu {shlex.join(step.local or [])}, Ctrl-C after {step.after or 0:.0f}s"
    if step.kind == "poll" and step.poll:
        return f"poll every {step.every:.0f}s within {step.within or 0:.0f}s: {_shown(step.poll)}"
    return step.remote or ""


def _cli_argv(args: list[str]) -> list[str]:
    return [sys.executable, "-c", "from cloudgpu.cli import cli; cli()", *args]


@dataclass
class Outcome:
    status: str  # pass | fail | not-run | manual
    reason: str = ""
    exit_code: int | None = None
    transcript: str | None = None
    started: str | None = None
    ended: str | None = None


@dataclass
class Teardown:
    ok: bool = False
    detail: str = "not run"
    instance_id: str | None = None
    instance_type: str | None = None
    price_cents_per_hour: int | None = None
    still_billing: list[str] = field(default_factory=list)  # everything not confirmed gone
    # The part of still_billing Lambda shows as neither gone nor `terminating`, or can't tell about.
    not_going: list[str] = field(default_factory=list)
    waited: float = 0.0  # seconds spent waiting for a `terminating` instance to go: not GPU time
    output: str = ""  # what `down` printed, for the session's teardown want
    exit_code: int | None = None


# --- live output -----------------------------------------------------------------------------

# Where a running step's output goes, line by line, as it is printed (set by run(); None: nowhere).
# Module-level so transports (and test fakes of them) keep their run(script, timeout) signature.
_live = None


class _Drain:
    """Reads a process's output in a thread as it comes: every line is kept and passed to the live sink.
    Stands in for communicate(), which shows nothing until the process ends."""

    def __init__(self, stream, live=None):
        self._parts: list[str] = []
        self._thread = threading.Thread(target=self._read, args=(stream, live), daemon=True)
        self._thread.start()

    def _read(self, stream, live) -> None:
        try:
            for line in iter(stream.readline, ""):
                self._parts.append(line)
                if live:
                    try:
                        live(line)
                    except Exception:  # noqa: BLE001 - showing it must never lose it
                        pass
        except (ValueError, OSError):  # the pipe was closed under us (_stop_group gave up on it)
            pass

    def text(self) -> str:
        return "".join(self._parts)

    def join(self, timeout: float | None) -> bool:
        """Wait for the end of the output; whether it came within timeout."""
        self._thread.join(timeout)
        return not self._thread.is_alive()


def _popen(cmd: list[str], live=None, **kw) -> tuple[subprocess.Popen, _Drain]:
    """Start cmd in its own session and process group, output (stdout and stderr) drained by a _Drain."""
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace", start_new_session=True, **kw)
    return proc, _Drain(proc.stdout, live)


def _communicate(proc: subprocess.Popen, drain: _Drain, timeout: float | None) -> str:
    """As proc.communicate(timeout)[0]: the whole output, once the process has ended and its pipe closed.
    TimeoutExpired (with the output so far) if either takes longer than timeout."""
    deadline = None if timeout is None else time.monotonic() + timeout
    proc.wait(timeout=timeout)
    if not drain.join(None if deadline is None else max(0.0, deadline - time.monotonic())):
        raise subprocess.TimeoutExpired(proc.args, timeout or 0, output=drain.text())
    return drain.text()


# --- transports ------------------------------------------------------------------------------


class SshTransport:
    """Remote steps on the instance, via ssh.ssh_run, host from the config's state."""

    def __init__(self, config_name: str):
        self.config_name = config_name

    def run(self, script: str, timeout: float) -> tuple[int, str]:
        from cloudgpu.local.targets import _resolve_target  # lazy: cli imports this package
        from cloudgpu.local import ssh

        host, _ = _resolve_target(config_name=self.config_name)
        return _run_streamed(["ssh", *ssh.SSH_OPTIONS, host, "bash -c " + shlex.quote(script)], timeout)

    def persistent_dir(self) -> str:
        from cloudgpu.local.targets import _resolve_target

        try:
            return _resolve_target(config_name=self.config_name)[1]
        except click.UsageError:
            return ""


class LocalBashTransport:
    """Tests only: remote steps run in local bash, in a sandbox dir, never on a machine."""

    def __init__(self, sandbox: Path):
        self.sandbox = sandbox

    def run(self, script: str, timeout: float) -> tuple[int, str]:
        self.sandbox.mkdir(parents=True, exist_ok=True)
        return _run_streamed(["bash", "-c", script], timeout, cwd=self.sandbox)

    def persistent_dir(self) -> str:
        return str(self.sandbox)


def _run_streamed(cmd: list[str], timeout: float, **kw) -> tuple[int, str]:
    """Run cmd, its output shown live as it comes; (exit code, output). At the timeout its whole group is
    stopped and TimeoutExpired raised with the output so far."""
    proc, drain = _popen(cmd, _live, **kw)
    try:
        out = _communicate(proc, drain, timeout)
    except subprocess.TimeoutExpired:
        raise subprocess.TimeoutExpired(cmd, timeout, output=_stop_group(proc, drain)) from None
    except BaseException:
        _stop_group(proc, drain)
        raise
    return proc.returncode, out


def make_transport(session: Session, out_dir: Path):
    if os.environ.get(TRANSPORT_ENV) == "local-bash":
        # Only beside the fake Lambda: never run "remote" scripts on this machine against a real instance.
        from cloudgpu.local import lambda_api

        if not os.environ.get(lambda_api.API_BASE_ENV):
            raise click.UsageError(f"{TRANSPORT_ENV} is for tests and needs {lambda_api.API_BASE_ENV} (the fake Lambda)")
        return LocalBashTransport(out_dir / "remote-sandbox")
    return SshTransport(session.config)


# --- placeholders ----------------------------------------------------------------------------

PLACEHOLDERS = ("instance_id", "host", "persistent_dir")


class PlaceholderError(Exception):
    """A step names {instance_id}/{host}/{persistent_dir} and the config's state has no value for it."""


def refresh_placeholders(values: dict[str, str], session: Session, transport) -> None:
    """Update values from the config's state file. A value the state no longer has keeps its last one,
    so a poll for the instance being gone can still name it after the state forgets it."""
    from cloudgpu.local import configs

    try:
        state = configs.load_state(session.config)
    except Exception:  # noqa: BLE001 - an unreadable state just leaves the last values
        state = {}
    for name in PLACEHOLDERS:
        if state.get(name):
            values[name] = str(state[name])
    if isinstance(transport, LocalBashTransport):
        values["persistent_dir"] = transport.persistent_dir()  # tests: the sandbox stands in for the instance


def _fill(text: str, values: dict[str, str], regex: bool) -> str:
    for name in PLACEHOLDERS:
        token = "{" + name + "}"
        if token in text:
            if not values.get(name):
                raise PlaceholderError(f"{token} is unknown: config state has no {name} yet")
            text = text.replace(token, re.escape(values[name]) if regex else values[name])
    return text


def fill_placeholders(step: Step, values: dict[str, str]) -> Step:
    """A copy of the step with {instance_id}, {host} and {persistent_dir} filled in (escaped in regexes)."""
    want = replace(step.want, output=[_fill(p, values, True) for p in step.want.output],
                   absent=[_fill(p, values, True) for p in step.want.absent],
                   file_absent=[_fill(p, values, False) for p in step.want.file_absent])
    return replace(step, want=want,
                   local=[_fill(a, values, False) for a in step.local] if step.local else step.local,
                   remote=_fill(step.remote, values, False) if step.remote else step.remote,
                   poll=fill_placeholders(step.poll, values) if step.poll else None)


# --- steps -----------------------------------------------------------------------------------


def check_want(step: Step, code: int, output: str) -> tuple[bool, str]:
    """Whether the output and exit code are what the step wants, and why not."""
    want = step.want
    if want.timed_out:
        return False, f"exited {code} on its own before its {step.timeout:.0f}s timeout; wanted it to time out"
    if want.exit == "nonzero":
        if code == 0:
            return False, "exited 0, wanted nonzero"
    elif code != want.exit:
        return False, f"exited {code}, wanted {want.exit}"
    for pattern in want.output:
        if not re.search(pattern, output, re.MULTILINE):
            return False, f"output didn't match {pattern!r}"
    for pattern in want.absent:
        if re.search(pattern, output, re.MULTILINE):
            return False, f"output matched {pattern!r}, which must be absent"
    return True, ""


def local_argv(step: Step, session: Session) -> list[str]:
    """The step's argv with -C <session config> (and -P for up) added where the command takes them."""
    from cloudgpu.cli import cli  # lazy: cli imports this package

    argv = list(step.local or [])
    cmd = _find_command(cli, argv)
    opts = {o for p in getattr(cmd, "params", []) for o in (*getattr(p, "opts", []), *getattr(p, "secondary_opts", []))}
    if "-C" in opts and not config_flag_value(argv):
        argv += ["-C", session.config]
    if command_path(argv) == ("up",) and session.profiles and "-P" not in argv and "--profile" not in argv:
        argv += ["-P", ",".join(session.profiles)]
    return argv


def _find_command(group, argv: list[str]):
    cmd = group
    for word in command_path(argv):
        cmd = getattr(cmd, "commands", {}).get(word)
        if cmd is None:
            return None
    return cmd


def run_step(step: Step, session: Session, transport, env_vars: dict[str, str],
             clock: Clock | None = None) -> tuple[Outcome, str, str]:
    """Run one step. Returns its outcome, the command as shown, and its output."""
    clock = clock or Clock()
    _now = clock.now  # noqa: N806 - every timestamp below comes from the (injectable) clock
    started = _now()
    if step.kind == "wait":
        # Runs nothing: just the time passing (e.g. the quiet minutes before autoterminate fires).
        clock.sleep(step.wait or 0)
        return Outcome("pass", "", None, started=started, ended=_now()), _shown(step), ""
    if step.kind == "poll" and step.poll:
        return _poll(step, session, transport, env_vars, clock)
    if step.kind == "probe":
        return _probe(step, session, clock)
    return _once(step, session, transport, env_vars, clock)


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _probe(step: Step, session: Session, clock: Clock) -> tuple[Outcome, str, str]:
    """GET http://localhost:<local port><path> through `cloudgpu forward` single-port mode, retrying until the
    wanted status or the step's timeout. The tunnel is always killed, whatever happens."""
    import urllib.error
    import urllib.request

    assert step.probe is not None
    started = clock.now()
    port, path, want_status = step.probe["port"], step.probe["path"], step.probe["status"]
    lport = step.probe.get("local_port") or _free_port()
    argv = ["forward", "-C", session.config, "-p", str(port), "--local-port", str(lport)]
    shown = f"cloudgpu {shlex.join(argv)}; GET http://localhost:{lport}{path}"
    # Its own process group, so killing it takes its ssh child (the tunnel) too.
    proc, drain = _start(argv, live=None)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # localhost: never via a proxy
    status, body, last_error = None, "", ""
    deadline = time.monotonic() + step.timeout
    try:
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                with opener.open(f"http://127.0.0.1:{lport}{path}", timeout=10) as resp:
                    status, body = resp.status, resp.read(4096).decode(errors="replace")
            except urllib.error.HTTPError as e:
                status, body = e.code, e.read(4096).decode(errors="replace")
            except (urllib.error.URLError, OSError) as e:
                last_error = str(e)
                time.sleep(0.5)
                continue
            if status == want_status:
                break
            time.sleep(0.5)
    finally:
        forward_output = _stop_group(proc, drain)
    output = (f"HTTP {status}\n{body}" if status is not None else f"no answer: {last_error}") + \
        f"\n--- forward (killed) ---\n{forward_output}"
    if status != want_status:
        why = (f"got HTTP {status}, wanted {want_status}" if status is not None else
               f"no answer from localhost:{lport} within {step.timeout:.0f}s ({last_error or 'forward exited'})")
        return Outcome("fail", why, None, started=started, ended=clock.now()), shown, output
    ok, why = check_want(replace(step, want=replace(step.want, exit=0)), 0, f"HTTP {status}\n{body}")
    return Outcome("pass" if ok else "fail", why, None, started=started, ended=clock.now()), shown, output


def _start(argv: list[str], live=None) -> tuple[subprocess.Popen, _Drain]:
    """`cloudgpu <argv>` in its own session and process group, so stopping it takes its children (ssh, pip on
    the instance) too, with stdin closed so nothing it starts can stop to ask at the person's terminal.
    Its output goes to live line by line as it comes, and is all kept by the returned _Drain.

    Its stdout is a pipe, so rich would wrap what it prints at its default 80 columns and a several-word want
    could never match a long message across the break: COLUMNS (which rich's Console reads first, before
    any terminal size) is set very wide in its environment only. A person's own `cloudgpu` on a terminal,
    and remote steps (run by the transport, not here), are unchanged."""
    return _popen(_cli_argv(argv), live, env={**os.environ, "COLUMNS": str(LOCAL_COLUMNS)})


def _stop_group(proc: subprocess.Popen, drain: _Drain, grace: float = GROUP_GRACE) -> str:
    """SIGTERM to proc's whole process group, a short grace, then SIGKILL; returns what it printed.

    Bounded: if something outside the group still holds the pipe after that, stop waiting for it and keep
    what was read so far."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            return _communicate(proc, drain, grace)
        except subprocess.TimeoutExpired:
            pass
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    return drain.text()


def _poll(step: Step, session: Session, transport, env_vars: dict[str, str], clock: Clock) -> tuple[Outcome, str, str]:
    """Repeat step.poll every step.every until its want (poll.until) holds; fail at step.within with the last output."""
    assert step.poll is not None
    started = clock.now()
    deadline = clock.monotonic() + (step.within or 0)
    tries = 0
    while True:
        tries += 1
        outcome, _, output = _once(step.poll, session, transport, env_vars, clock, show=False)
        if outcome.status == "pass":
            return (Outcome("pass", f"held on try {tries}", outcome.exit_code, started=started, ended=clock.now()),
                    _shown(step), output)
        if clock.monotonic() + step.every > deadline:
            return (Outcome("fail", f"didn't hold within {step.within:.0f}s ({tries} tries); last: {outcome.reason}",
                            outcome.exit_code, started=started, ended=clock.now()), _shown(step), output)
        clock.sleep(step.every)


def _once(step: Step, session: Session, transport, env_vars: dict[str, str], clock: Clock,
          show: bool = True) -> tuple[Outcome, str, str]:
    """One local or remote command, checked against its want. Its output is shown live unless show is False
    (a poll's tries: only the poll's result is shown)."""
    global _live
    if not show:
        saved, _live = _live, None
        try:
            return _once(step, session, transport, env_vars, clock)
        finally:
            _live = saved
    _now = clock.now  # noqa: N806
    started = _now()
    t0 = time.monotonic()  # real time, as the command's timeout is (a test clock only skips waits)
    if step.kind in ("local", "interrupt"):
        argv = local_argv(step, session)
        shown = "cloudgpu " + shlex.join(argv)
        if step.kind == "interrupt":
            shown += f"  (Ctrl-C after {step.after or 0:.0f}s)"
        proc, drain = _start(argv, _live)
        try:
            if step.kind == "interrupt":
                # As tests/fake_lambda.run_cloudgpu's interrupt_when does: a SIGINT, as from a Ctrl-C.
                try:
                    proc.wait(timeout=step.after)
                except subprocess.TimeoutExpired:
                    proc.send_signal(signal.SIGINT)
                else:
                    output = _communicate(proc, drain, step.timeout)
                    return (Outcome("fail", f"exited {proc.returncode} before the Ctrl-C at {step.after:.0f}s",
                                    proc.returncode, started=started, ended=_now()), shown, output)
            output = _communicate(proc, drain, step.timeout)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            output = _stop_group(proc, drain)
            return _timed_out(step, t0, clock, started), shown, output
        except BaseException:
            # Ctrl-C reached us, not the child (it has its own process group): pass it on as a Ctrl-C, then
            # stop whatever of its group is left before teardown runs.
            # Wait on the process, not the pipe: a child of its that ignores the Ctrl-C may hold the pipe.
            try:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            finally:
                _stop_group(proc, drain)
            raise
    else:
        exports = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in env_vars.items())
        script = REMOTE_PRELUDE + exports + (step.remote or "")
        shown = step.remote or ""
        try:
            code, output = transport.run(script, step.timeout)
        except subprocess.TimeoutExpired as e:
            out = e.output or ""
            out = out.decode(errors="replace") if isinstance(out, bytes) else out
            return _timed_out(step, t0, clock, started), shown, out
        except click.UsageError as e:
            return Outcome("fail", f"no instance to run on: {e.format_message()}", None, started=started,
                           ended=_now()), shown, ""
    ok, why = check_want(step, code, output)
    if ok and step.want.file_absent:
        ok, why = _files_absent(step.want.file_absent, transport, env_vars, step.timeout)
    return Outcome("pass" if ok else "fail", why, code, started=started, ended=_now()), shown, output


def _timed_out(step: Step, t0: float, clock: Clock, started: str) -> Outcome:
    """A step the runner ended at its timeout: a fail, unless its want is timed_out and it ended promptly."""
    reason = f"timed out after {step.timeout:.0f}s"
    if not step.want.timed_out:
        return Outcome("fail", reason, None, started=started, ended=clock.now())
    took = time.monotonic() - t0
    if took > step.timeout + TIMEOUT_OVERRUN_LIMIT:
        return Outcome("fail", f"{reason}, as wanted, but only ended {took:.0f}s after it started "
                               f"(more than {TIMEOUT_OVERRUN_LIMIT}s past its timeout)", None,
                       started=started, ended=clock.now())
    return Outcome("pass", f"{reason}, as wanted (ended {took:.0f}s after it started)", None,
                   started=started, ended=clock.now())


def _files_absent(paths: list[str], transport, env_vars: dict[str, str], timeout: float) -> tuple[bool, str]:
    """want.file_absent: ask the instance which of these paths exist. Paths may use [vars] ($D)."""
    exports = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in env_vars.items())
    checks = "".join(f'for f in {p}; do [ -e "$f" ] && echo "$f"; done\n' for p in paths)
    try:
        code, out = transport.run(REMOTE_PRELUDE + exports + checks + "true\n", timeout)
    except (subprocess.TimeoutExpired, click.UsageError) as e:
        return False, f"couldn't check file_absent: {e}"
    found = [line for line in out.splitlines() if line.strip()]
    if code != 0:
        return False, f"couldn't check file_absent (exit {code})"
    if found:
        return False, f"file(s) that must be absent exist: {', '.join(found)}"
    return True, ""


# --- teardown --------------------------------------------------------------------------------


@dataclass
class _Left:
    """Something the teardown couldn't confirm gone."""

    label: str
    state: str  # "terminating" | "unknown" (Lambda's answer can't tell) | "up" (any other status)
    instance_id: str | None = None
    why: str = ""  # for "unknown"


class _Leftovers:
    """What Lambda still shows of a run after its `down`: the run's instance, and any on its filesystem."""

    def __init__(self, instance_id: str | None, instance_label: str, filesystem: str):
        self.instance_id = instance_id
        self.instance_label = instance_label
        self.filesystem = filesystem
        self.left: list[_Left] = []  # as of the last whole look
        self.seen_terminating: str | None = None  # the first instance seen `terminating`
        self._instance_gone = instance_id is None

    def look(self) -> bool:
        """Ask Lambda once about each. True if only waiting can settle it: something is left, all of it
        `terminating`, or unknown after something was seen `terminating`."""
        from cloudgpu.local import liveness

        found: list[_Left] = []
        if not self._instance_gone:
            read = liveness.read_instance(self.instance_id)
            self._instance_gone = read.kind is liveness.Kind.GONE
            if not self._instance_gone:
                found.append(_Left(self.instance_label, _state(read), self.instance_id, read.detail))
        for other in self._mounting():
            same = next((x for x in found if x.instance_id and x.instance_id == other.instance_id), None)
            if same is None:
                found.append(other)
            elif other.state == "up":  # the newer read
                same.state = "up"
        waitable = True
        for x in found:  # in the order they were asked: an unknown before any `terminating` isn't waited on
            if x.state == "terminating":
                self.seen_terminating = self.seen_terminating or x.instance_id
            elif x.state == "up" or not self.seen_terminating:
                waitable = False
        self.left = found
        return bool(found) and waitable

    def _mounting(self) -> list[_Left]:
        from cloudgpu.local import liveness

        first = liveness.find_mounting(self.filesystem)
        if first.kind is liveness.Kind.GONE:
            return []
        if first.kind is liveness.Kind.UNKNOWN:
            return [self._possibly(first.detail)]
        inst = first.instance or {}
        found = [_Left(self._on_filesystem(inst), _state(first), inst.get("id"))]
        if found[0].state != "terminating":
            return found
        # find_mounting names one instance, and a `terminating` one can hide a `booting` one behind it.
        listed, why = liveness.list_once()
        if listed is None:
            return [*found, self._possibly(why)]
        for other in listed:
            names = other.get("file_system_names") or []
            kind = liveness.kind_in_listing(other)
            if other.get("id") == inst.get("id") or kind is liveness.Kind.GONE:
                continue
            if not isinstance(names, list):
                found.append(self._possibly("Lambda listed an instance whose filesystems weren't a list"))
            elif self.filesystem in names:
                found.append(_Left(self._on_filesystem(other), _state(liveness.Answer(kind, instance=other)),
                                   other.get("id"), "Lambda listed it with a status it doesn't publish"))
        return found

    def _on_filesystem(self, inst: dict) -> str:
        return f"instance {inst.get('id')} on filesystem '{self.filesystem}'"

    def _possibly(self, why: str) -> _Left:
        return _Left(f"possibly an instance on filesystem '{self.filesystem}' ({why})", "unknown")


def _state(answer) -> str:
    from cloudgpu.local import liveness

    if answer.kind is liveness.Kind.UNKNOWN:
        return "unknown"
    return "terminating" if (answer.instance or {}).get("status") == "terminating" else "up"


def _minutes(seconds: float) -> str:
    n = int(seconds // 60)
    return "less than a minute" if n < 1 else "1 minute" if n == 1 else f"{n} minutes"


def _wait_until_gone(leftovers: _Leftovers, td: Teardown, clock: Clock, say) -> bool:
    """Keep looking while everything left is `terminating`, for up to TERMINATING_WAIT_SECONDS. Sets td.waited.
    Returns True if a Ctrl-C ended the wait: run() ignores Ctrl-C so that `down` can't be cut short, and this
    listens for it only while it waits. leftovers.left is then what the last whole look found."""
    from cloudgpu.local import lambda_api

    pace = lambda_api.pace()
    started = clock.monotonic()
    deadline = started + TERMINATING_WAIT_SECONDS / pace
    next_line = started + TERMINATING_PROGRESS_SECONDS / pace

    def ctrl_c(*_):
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # once is enough: a second can't cut the report short
        raise KeyboardInterrupt

    previous = signal.getsignal(signal.SIGINT)
    try:
        signal.signal(signal.SIGINT, ctrl_c)
        say(f"Instance {leftovers.seen_terminating} is terminating: waiting for Lambda to show it gone, for up to "
            f"{TERMINATING_WAIT_SECONDS // 60} minutes (Ctrl-C stops waiting)...")
        while (now := clock.monotonic()) < deadline:
            if now >= next_line:
                unsure = " (Lambda's last answer couldn't tell)" if any(
                    x.state == "unknown" for x in leftovers.left) else ""
                say(f"Instance {leftovers.seen_terminating} is still terminating, "
                    f"{_minutes(now - started)} so far{unsure}...")
                next_line = now + TERMINATING_PROGRESS_SECONDS / pace
            clock.sleep(min(TERMINATING_POLL_SECONDS / pace, deadline - now))
            if not leftovers.look():
                break
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # settled: a Ctrl-C from here on is too late to matter
        return False
    except KeyboardInterrupt:
        return True
    finally:
        signal.signal(signal.SIGINT, previous)
        td.waited = clock.monotonic() - started


def _judge(td: Teardown, code: int | None, leftovers: _Leftovers, waited: bool, interrupted: bool) -> None:
    """Fill in td from what is left, saying only what Lambda showed."""
    going = [x.label for x in leftovers.left if x.state == "terminating"]
    td.not_going = [x.label for x in leftovers.left if x.state != "terminating"]
    td.still_billing = [x.label + (", status 'terminating'" if x.state == "terminating" else "")
                        for x in leftovers.left]
    td.ok = not leftovers.left and code == 0
    after = f" after {_minutes(td.waited)}" if waited else ""
    if td.ok:
        td.detail = "down exited 0; confirmed nothing is running" + (
            f": instance {leftovers.seen_terminating} was terminating, and went{after}" if waited else "")
        return
    parts = [f"down exited {code}"]
    if td.not_going:
        parts.append(f"may still be billing: {'; '.join(td.not_going)}")
        if waited:
            unsure = next((x.why for x in leftovers.left if x.state == "unknown" and x.why), "")
            parts.append(f"instance {leftovers.seen_terminating} had shown 'terminating', and this was the answer{after}"
                         + (f": {unsure}" if unsure else ""))
    if going:
        parts.append(f"termination was requested and Lambda still shows {'; '.join(going)} as 'terminating'{after}")
    if interrupted:
        parts.append("Ctrl-C ended the wait for it to go")
    td.detail = "; ".join(parts)


def teardown(session: Session, out_dir: Path, redact, echo=click.echo, clock: Clock | None = None) -> Teardown:
    """`down`, then confirm through liveness that nothing is left billing, waiting for an instance that is
    `terminating` to go. Never raises."""
    from cloudgpu.local import configs, liveness

    td = Teardown()
    started = _now()
    output = ""
    try:
        state = configs.load_state(session.config)
        filesystem = configs.load_config(session.config)["filesystem"]
        td.instance_id = state.get("instance_id")
        if td.instance_id:
            read = liveness.read_instance(td.instance_id)
            if read.instance:
                itype = read.instance.get("instance_type") or {}
                td.instance_type = itype.get("name")
                td.price_cents_per_hour = itype.get("price_cents_per_hour")
        argv = ["down", "-C", session.config, "-y", "--skip-sync"]
        if session.delete_filesystem:
            argv.append("--delete-filesystem")
        proc, drain = _start(argv, _live)
        try:
            output, code = _communicate(proc, drain, TEARDOWN_TIMEOUT), proc.returncode
        except subprocess.TimeoutExpired:
            output, code = _stop_group(proc, drain), None
        except BaseException:
            _stop_group(proc, drain)
            raise
        td.output, td.exit_code = output, code
        # Confirm, whatever `down` said.
        leftovers = _Leftovers(td.instance_id, f"instance {td.instance_id}" + (
            f" ({td.instance_type}, ${td.price_cents_per_hour / 100:.2f}/h)" if td.price_cents_per_hour else ""),
            filesystem)
        # A `down` that failed or was stopped is reported straight away.
        wait = leftovers.look() and code == 0
        interrupted = wait and _wait_until_gone(leftovers, td, clock or Clock(),
                                                lambda line: echo("    " + redact(line)))
        _judge(td, code, leftovers, wait, interrupted)
    except Exception as e:  # noqa: BLE001 - teardown must report, never raise
        td.ok = False
        td.detail = f"teardown raised {type(e).__name__}: {e}"
        td.not_going.append(f"whatever config '{session.config}' launched (couldn't check)")
        td.still_billing.append(td.not_going[-1])
    transcript.write(out_dir / "transcripts" / "teardown.txt", redact,
                     command=f"cloudgpu down -C {session.config} -y --skip-sync"
                             + (" --delete-filesystem" if session.delete_filesystem else ""),
                     started=started, ended=_now(), exit_code=None, output=output, note=td.detail)
    return td


def check_teardown_want(session: Session, td: Teardown, values: dict[str, str]) -> Outcome | None:
    """The session's teardown want against `down`'s output: its own pass/fail, or None if it has none.
    {instance_id} is the instance the config's state held just before `down` ran (values)."""
    if session.teardown_want is None:
        return None
    step = Step(id="teardown-want", kind="local", want=session.teardown_want)
    try:
        step = fill_placeholders(step, values)
    except PlaceholderError as e:
        return Outcome("fail", str(e), td.exit_code, transcript="transcripts/teardown.txt")
    if td.exit_code is None:
        return Outcome("fail", f"`down` didn't finish ({td.detail})", None, transcript="transcripts/teardown.txt")
    ok, why = check_want(step, td.exit_code, td.output)
    return Outcome("pass" if ok else "fail", why, td.exit_code, transcript="transcripts/teardown.txt")


# --- the run ---------------------------------------------------------------------------------


def _commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True,
                             text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def default_out_dir(session: Session) -> Path:
    return Path("check-runs") / f"{session.name}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def run(session: Session, out_dir: Path, echo=click.echo, clock: Clock | None = None) -> int:
    """Run every step, then always tear down. Returns the exit code."""
    clock = clock or Clock()
    _now = clock.now  # noqa: N806
    out_dir.mkdir(parents=True, exist_ok=True)
    redact = transcript.Redactor(transcript.secret_values(dict(os.environ), session.vars))
    transport = make_transport(session, out_dir)
    outcomes: dict[str, Outcome] = {s.id: Outcome("not-run", "not reached") for s in session.steps}
    raise_after = os.environ.get(RAISE_AFTER_ENV)
    placeholders: dict[str, str] = {}
    t0 = clock.monotonic()
    interrupted = False
    crashed = ""
    td = Teardown()
    td_want: Outcome | None = None
    global _live
    saved_live = _live
    _live = lambda line: echo(LIVE_PREFIX + redact(line.rstrip("\n")))
    try:
        stopped_by = None
        for n, step in enumerate(session.steps, 1):
            if stopped_by:
                outcomes[step.id] = Outcome("not-run", f"stopped after '{stopped_by}' failed")
                continue
            if step.kind == "manual":
                outcomes[step.id] = Outcome("manual", step.manual or "")
                continue
            echo(f"[{n}/{len(session.steps)}] {step.id} ...")
            started = _now()
            env_vars = dict(session.vars)
            try:
                refresh_placeholders(placeholders, session, transport)
                try:
                    filled = fill_placeholders(step, placeholders)
                except PlaceholderError as e:
                    filled = None
                    outcome, shown, output = Outcome("fail", str(e), None, started=started, ended=_now()), _shown(step), ""
                if filled is not None:
                    outcome, shown, output = run_step(filled, session, transport, env_vars, clock)
            except KeyboardInterrupt:
                outcome, shown, output = Outcome("fail", "interrupted (Ctrl-C)", None, started=started,
                                                 ended=_now()), _shown(step), ""
                tpath = out_dir / "transcripts" / f"{n:02d}-{step.id}.txt"
                transcript.write(tpath, redact, command=shown, started=started, ended=_now(), exit_code=None,
                                 output=output, note=outcome.reason)
                outcome.transcript = str(tpath.relative_to(out_dir))
                outcomes[step.id] = outcome
                raise
            tpath = out_dir / "transcripts" / f"{n:02d}-{step.id}.txt"
            transcript.write(tpath, redact, command=shown, started=outcome.started or started,
                             ended=outcome.ended or _now(), exit_code=outcome.exit_code, output=output,
                             note=outcome.reason)
            outcome.transcript = str(tpath.relative_to(out_dir))
            outcomes[step.id] = outcome
            echo(f"    {outcome.status}" + (f": {outcome.reason}" if outcome.reason else ""))
            if raise_after == step.id:
                raise RuntimeError(f"test: runner raises after step '{step.id}'")
            if outcome.status == "fail" and step.stop_on_fail:
                stopped_by = step.id
    except KeyboardInterrupt:
        interrupted = True
        echo("Interrupted: tearing down before exiting.")
    except Exception as e:  # noqa: BLE001 - recorded, then teardown, then re-raised below
        crashed = f"{type(e).__name__}: {e}"
        echo(f"The runner raised ({crashed}): tearing down before exiting.")
    finally:
        # A second Ctrl-C must not cut the teardown short.
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            echo("Teardown: cloudgpu down ...")
            if session.teardown_want is not None:
                try:  # the instance `down` is about to act on, for the teardown want's {instance_id}
                    refresh_placeholders(placeholders, session, transport)
                except Exception:  # noqa: BLE001 - never in the way of the teardown
                    pass
            td = teardown(session, out_dir, redact, echo, clock)
            td_want = check_teardown_want(session, td, placeholders)
        finally:
            signal.signal(signal.SIGINT, previous)
            _live = saved_live
    for o in outcomes.values():
        if interrupted and o.status == "not-run" and o.reason == "not reached":
            o.reason = "run interrupted"
        elif crashed and o.status == "not-run" and o.reason == "not reached":
            o.reason = f"runner raised: {crashed}"
    minutes = (clock.monotonic() - t0) / 60
    # The wait for a `terminating` instance to go isn't GPU time.
    cost = round((minutes - td.waited / 60) / 60 * td.price_cents_per_hour / 100, 4) if td.price_cents_per_hour else None
    verdict = {
        "session": session.name,
        "session_file": str(session.path),
        "session_sha256": session.sha256,
        "cloudgpu_commit": _commit(),
        "config": session.config,
        "instance_id": td.instance_id,
        "instance_type": td.instance_type,
        "steps": [
            {"id": s.id, "kind": s.kind, "status": outcomes[s.id].status, "reason": outcomes[s.id].reason,
             "exit_code": outcomes[s.id].exit_code, "transcript": outcomes[s.id].transcript}
            for s in session.steps
        ],
        "teardown": {"ok": td.ok, "detail": td.detail, "still_billing": td.still_billing},
        "teardown_want": ({"status": td_want.status, "reason": td_want.reason, "transcript": td_want.transcript}
                          if td_want else None),
        "interrupted": interrupted,
        "runner_error": crashed or None,
        "total_minutes": round(minutes, 2),
        "cost_estimate_usd": cost,
    }
    (out_dir / "verdict.json").write_text(redact(json.dumps(verdict, indent=2)) + "\n")
    _table(verdict, out_dir, echo)
    if not td.ok and td.exit_code == 0 and td.still_billing and not td.not_going:
        # Only `terminating` instances are left: not one left running, and whether Lambda bills for it isn't known.
        click.echo(f"TEARDOWN NOT CONFIRMED: {td.detail}. Check 'cloudgpu lambda instances' until it has gone.", err=True)
        return EXIT_TEARDOWN_FAILED
    if not td.ok:
        # With only `terminating` instances left, the detail says so and nothing is named as billing.
        billing = "" if td.still_billing and not td.not_going else (
            f" May still be billing: {'; '.join(td.not_going) or 'unknown'}.")
        click.echo(
            f"TEARDOWN FAILED: {td.detail}.{billing} Run 'cloudgpu down -C {session.config}' "
            "and check 'cloudgpu lambda instances' now.", err=True)
        return EXIT_TEARDOWN_FAILED
    if interrupted:
        return EXIT_INTERRUPTED
    if crashed:
        return EXIT_FAILED
    passed = all(outcomes[s.id].status == "pass" for s in session.steps if s.kind != "manual")
    passed = passed and (td_want is None or td_want.status == "pass")
    return 0 if passed else EXIT_FAILED


def _table(verdict: dict, out_dir: Path, echo) -> None:
    rows = [(s["id"], s["kind"], s["status"], s["reason"]) for s in verdict["steps"]]
    w = max([len(r[0]) for r in rows] + [len("teardown-want")])
    echo("")
    echo(f"{'step':<{w}}  {'kind':<6}  {'result':<7}  reason")
    for sid, kind, status, reason in rows:
        echo(f"{sid:<{w}}  {kind:<6}  {status:<7}  {reason[:100]}")
    td = verdict["teardown"]
    echo(f"{'teardown':<{w}}  {'':<6}  {'pass' if td['ok'] else 'FAIL':<7}  {td['detail'][:100]}")
    tw = verdict.get("teardown_want")
    if tw:
        echo(f"{'teardown-want':<{w}}  {'':<6}  {tw['status']:<7}  {tw['reason'][:100]}")
    cost = verdict["cost_estimate_usd"]
    echo(f"\n{verdict['total_minutes']:.1f} min" + (f", ~${cost:.2f}" if cost is not None else "")
         + f". Verdict: {out_dir / 'verdict.json'}")


# --- dry run ---------------------------------------------------------------------------------


def dry_run(session: Session, echo=click.echo) -> int:
    """Check every step without running anything. Returns 0 if the session looks runnable."""
    from cloudgpu.cli import cli

    problems: list[str] = []
    for n, outer in enumerate(session.steps, 1):
        where = f"step {n} ({outer.id})"
        step = outer.poll if outer.kind == "poll" and outer.poll else outer
        if step.kind in ("local", "interrupt"):
            argv = step.local or []
            cmd = _find_command(cli, argv)
            if cmd is None or isinstance(cmd, click.Group):
                problems.append(f"{where}: `cloudgpu {' '.join(command_path(argv))}` is not a cloudgpu command")
                continue
            opts = {o for p in cmd.params for o in (*getattr(p, "opts", []), *getattr(p, "secondary_opts", []))}
            for tok in argv[len(command_path(argv)):]:
                if tok.startswith("-") and tok != "-":
                    flag = tok.split("=", 1)[0]
                    if flag.startswith("-") and not flag.startswith("--") and len(flag) > 2:
                        flag = flag[:2]  # -Cbox
                    if flag not in opts:
                        problems.append(f"{where}: `cloudgpu {' '.join(command_path(argv))}` has no option {flag}")
        elif step.kind == "remote":
            proc = subprocess.run(["bash", "-n", "-c", REMOTE_PRELUDE + (step.remote or "")], capture_output=True,
                                  text=True)
            if proc.returncode != 0:
                problems.append(f"{where}: remote script has a syntax error: {proc.stderr.strip()}")
    total = sum((s.wait or 0) if s.kind == "wait" else (s.within or 0) + s.timeout if s.kind == "poll" else s.timeout
                for s in session.steps if s.kind != "manual")
    echo(f"Session '{session.name}' on config '{session.config}' ({len(session.steps)} steps), dry run:")
    for n, step in enumerate(session.steps, 1):
        what = {"local": lambda: "cloudgpu " + shlex.join(step.local or []),
                "remote": lambda: (step.remote or "").strip().splitlines()[0][:80],
                "manual": lambda: f"by hand: {step.manual}",
                "wait": lambda: f"wait {(step.wait or 0) / 60:.0f}m, running nothing",
                "poll": lambda: _shown(step)[:100],
                "interrupt": lambda: _shown(step),
                "probe": lambda: _shown(step)}[step.kind]()
        if step.want.timed_out:
            what += "  (wants to time out)"
        echo(f"  {n:2d}. {step.id:<16} {step.kind:<6} timeout {step.timeout / 60:.0f}m  {what}")
    echo(f"  then teardown: cloudgpu down -C {session.config} -y --skip-sync"
         + (" --delete-filesystem" if session.delete_filesystem else ""))
    if session.teardown_want is not None:
        tw = session.teardown_want
        echo("      teardown wants: " + "; ".join(
            [f"output '{p}'" for p in tw.output] + [f"absent '{p}'" for p in tw.absent]))
    echo(f"Estimated duration: at most {total / 60:.0f} min (sum of step timeouts); "
         f"cost at most {total / 3600:.2f} h x the hourly price of the type `up` picks.")
    for p in problems:
        echo(f"PROBLEM: {p}", err=True)
    echo("Nothing was launched." + (f" {len(problems)} problem(s) found." if problems else " No problems found."))
    return 1 if problems else 0


def main(session_file: str, *, dry: bool, out: str | None) -> int:
    try:
        session = load_session(session_file)
    except SessionError as e:
        click.echo(f"Refused: {e}. Nothing was launched.", err=True)
        return 2
    if dry:
        return dry_run(session)
    out_dir = Path(out) if out else default_out_dir(session)
    return run(session, out_dir)
