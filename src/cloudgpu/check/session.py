"""The session file: TOML, parsed and validated before anything runs.

Local steps are argv lists after `cloudgpu`, never passed through a shell, and must be on the
allowlist. `down` is never a step: the runner owns teardown. `-C`/`--config` may only name the
session's own config; the runner adds it where the command takes one.

`[teardown]` sets `delete_filesystem` and may carry a `want` (`output` and `absent` regexes, which may name
{instance_id}) on the runner's own `down` output: a line whose half only the teardown can show ("`down` finds
and terminates it") gets its own pass/fail line in the verdict, without `down` ever being a step.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

# Subcommand paths a local step may run (M1). Everything else is refused at parse time.
ALLOWED_LOCAL = {
    ("up",), ("status",), ("autoterminate",), ("install",), ("provision",),
    ("capacity", "report"),
    ("lambda", "instances"), ("lambda", "filesystems"), ("lambda", "instance-types"),
}
# Refused with a specific reason (they are also simply not on the allowlist).
NEVER_LOCAL = {
    ("down",): "teardown is owned by the runner; `down` is never a step",
    ("lambda", "terminate"): "never allowed in a session",
    ("lambda", "delete-filesystem"): "never allowed in a session",
    ("lambda", "launch"): "never allowed in a session",
    ("lambda", "create-filesystem"): "never allowed in a session",
    ("setup",): "never allowed in a session",
    ("init",): "never allowed in a session",
}
STEP_KINDS = ("local", "remote", "manual", "wait", "poll", "interrupt", "probe")
PROBE_KEYS = {"port", "path", "status", "local_port"}
WANT_KEYS = {"exit", "output", "absent", "file_absent", "timed_out"}
POLL_KEYS = {"local", "remote", "every", "until", "within"}
DEFAULT_EVERY = 30.0
STEP_KEYS = {"id", "want", "timeout", "stop_on_fail", *STEP_KINDS}
TOP_KEYS = {"name", "config", "profiles", "teardown", "vars", "step"}
TEARDOWN_KEYS = {"delete_filesystem", "want"}
TEARDOWN_WANT_KEYS = {"output", "absent"}  # `down` must exit 0 for the teardown to pass at all
DEFAULT_TIMEOUT = 600.0
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_VAR = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DURATION = re.compile(r"^(\d+(?:\.\d+)?)\s*(s|m|h)?$")


class SessionError(ValueError):
    """The session file is malformed or asks for something not allowed."""


@dataclass
class Want:
    exit: int | str = 0  # a code, or "nonzero"
    output: list[str] = field(default_factory=list)
    absent: list[str] = field(default_factory=list)
    file_absent: list[str] = field(default_factory=list)  # remote paths that must not exist
    timed_out: bool = False  # the step must overrun its timeout and be ended by the runner, promptly


@dataclass
class Step:
    id: str
    kind: str  # local | remote | manual | wait | poll
    local: list[str] | None = None
    remote: str | None = None
    manual: str | None = None
    want: Want = field(default_factory=Want)
    timeout: float = DEFAULT_TIMEOUT
    stop_on_fail: bool = False
    wait: float | None = None  # seconds, for kind "wait"
    poll: Step | None = None  # for kind "poll": the local or remote step repeated, want = poll.until
    every: float = DEFAULT_EVERY
    within: float | None = None
    after: float | None = None  # for kind "interrupt": SIGINT the local command after this many seconds
    probe: dict[str, Any] | None = None  # for kind "probe": port, path, status, local_port


@dataclass
class Session:
    name: str
    config: str
    path: Path
    sha256: str
    steps: list[Step]
    profiles: list[str] = field(default_factory=list)
    delete_filesystem: bool = False
    vars: dict[str, str] = field(default_factory=dict)
    teardown_want: Want | None = None  # checked against the teardown's `down` output: its own verdict line


def parse_duration(value: Any, where: str) -> float:
    """'40m', '30s', '1h', '90' (seconds) or a number of seconds -> seconds."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return float(value)
    m = _DURATION.match(str(value).strip()) if isinstance(value, str) else None
    if not m or float(m.group(1)) <= 0:
        raise SessionError(f"{where}: timeout {value!r} isn't a duration like '30s', '40m' or '1h'")
    return float(m.group(1)) * {"s": 1, "m": 60, "h": 3600, None: 1}[m.group(2)]


def config_flag_value(argv: list[str]) -> list[str]:
    """Every value given to -C/--config in argv."""
    found = []
    for i, tok in enumerate(argv):
        if tok in ("-C", "--config"):
            found.append(argv[i + 1] if i + 1 < len(argv) else "")
        elif tok.startswith("--config="):
            found.append(tok.split("=", 1)[1])
        elif tok.startswith("-C") and len(tok) > 2:
            found.append(tok[2:])
    return found


def command_path(argv: list[str]) -> tuple[str, ...]:
    """The subcommand path of a local step: one word, or two for the groups."""
    if argv and argv[0] in ("lambda", "capacity", "pin", "lock") and len(argv) > 1:
        return (argv[0], argv[1])
    return (argv[0],) if argv else ()


def check_local(argv: list[str], config_name: str, where: str) -> None:
    """Refuse a local step that isn't allowlisted or names another config."""
    if not argv or not all(isinstance(a, str) for a in argv):
        raise SessionError(f"{where}: `local` must be a non-empty list of strings (argv after `cloudgpu`)")
    path = command_path(argv)
    if path in NEVER_LOCAL:
        raise SessionError(f"{where}: `cloudgpu {' '.join(path)}` refused: {NEVER_LOCAL[path]}")
    if path not in ALLOWED_LOCAL:
        allowed = ", ".join(" ".join(p) for p in sorted(ALLOWED_LOCAL))
        raise SessionError(f"{where}: `cloudgpu {' '.join(path)}` is not on the allowlist ({allowed})")
    for value in config_flag_value(argv):
        if value != config_name:
            raise SessionError(
                f"{where}: `-C {value}` refused: a session only runs against its own config '{config_name}'"
            )


def _strings(value: Any, where: str) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise SessionError(f"{where} must be a regex or a list of regexes")
    for pattern in value:
        try:
            re.compile(pattern, re.MULTILINE)
        except re.error as e:
            raise SessionError(f"{where}: bad regex {pattern!r}: {e}") from e
    return value


def _want(raw: Any, where: str) -> Want:
    if raw is None:
        return Want()
    if not isinstance(raw, dict):
        raise SessionError(f"{where}.want must be a table")
    unknown = set(raw) - WANT_KEYS
    if unknown:
        raise SessionError(f"{where}.want: unknown keys {sorted(unknown)} (supported: {', '.join(sorted(WANT_KEYS))})")
    timed_out = raw.get("timed_out", False)
    if not isinstance(timed_out, bool):
        raise SessionError(f"{where}.want.timed_out must be true or false")
    if timed_out and set(raw) != {"timed_out"}:
        raise SessionError(f"{where}.want.timed_out = true stands alone: a step that times out has no exit "
                           f"code or full output to check")
    exit_ = raw.get("exit", 0)
    if not (exit_ == "nonzero" or (isinstance(exit_, int) and not isinstance(exit_, bool))):
        raise SessionError(f"{where}.want.exit must be an exit code or \"nonzero\"")
    files = raw.get("file_absent", [])
    files = [files] if isinstance(files, str) else files
    if not isinstance(files, list) or not all(isinstance(f, str) and f.strip() for f in files):
        raise SessionError(f"{where}.want.file_absent must be a remote path or a list of them")
    return Want(exit=exit_, output=_strings(raw.get("output", []), f"{where}.want.output"),
                absent=_strings(raw.get("absent", []), f"{where}.want.absent"), file_absent=list(files),
                timed_out=timed_out)


def _poll(raw: Any, sid: str, config_name: str, where: str, timeout: float) -> tuple[Step, float, float]:
    """The repeated step of a `poll`, how often, and for how long."""
    if not isinstance(raw, dict):
        raise SessionError(f"{where}: `poll` must be a table with local or remote, every, until and within")
    unknown = set(raw) - POLL_KEYS
    if unknown:
        raise SessionError(f"{where}.poll: unknown keys {sorted(unknown)} (supported: {', '.join(sorted(POLL_KEYS))})")
    kinds = [k for k in ("local", "remote") if k in raw]
    if len(kinds) != 1:
        raise SessionError(f"{where}.poll: needs exactly one of local, remote")
    if "within" not in raw:
        raise SessionError(f"{where}.poll: needs `within` (when to give up)")
    inner = Step(id=sid, kind=kinds[0], want=_want(raw.get("until"), f"{where}.poll.until"), timeout=timeout)
    if inner.want.timed_out:
        raise SessionError(f"{where}.poll.until: timed_out is for a local or remote step, not a poll")
    _fill_kind(inner, raw, config_name, f"{where}.poll")
    every = parse_duration(raw.get("every", DEFAULT_EVERY), f"{where}.poll.every")
    within = parse_duration(raw["within"], f"{where}.poll.within")
    return inner, every, within


def _fill_kind(step: Step, raw: dict, config_name: str, where: str) -> None:
    if step.kind == "local":
        check_local(raw["local"], config_name, where)
        step.local = list(raw["local"])
        if step.want.file_absent:
            raise SessionError(f"{where}: want.file_absent checks remote paths, so it needs a remote step")
    elif step.kind == "remote":
        if not isinstance(raw["remote"], str) or not raw["remote"].strip():
            raise SessionError(f"{where}: `remote` must be a non-empty shell script")
        step.remote = raw["remote"]


def _step(raw: Any, n: int, config_name: str) -> Step:
    where = f"step {n}"
    if not isinstance(raw, dict):
        raise SessionError(f"{where} must be a table")
    sid = raw.get("id")
    if not isinstance(sid, str) or not _ID.match(sid):
        raise SessionError(f"{where}: needs an `id` of letters, digits, '.', '_' or '-'")
    where = f"step {n} ({sid})"
    unknown = set(raw) - STEP_KEYS
    if unknown:
        raise SessionError(f"{where}: unknown keys {sorted(unknown)} (M1 step kinds: {', '.join(STEP_KINDS)})")
    kinds = [k for k in STEP_KINDS if k in raw]
    if len(kinds) != 1:
        raise SessionError(f"{where}: needs exactly one of {', '.join(STEP_KINDS)}")
    kind = kinds[0]
    if kind not in ("local", "remote") and isinstance(raw.get("want"), dict) and raw["want"].get("timed_out"):
        raise SessionError(f"{where}: want.timed_out is for a local or remote step")
    step = Step(id=sid, kind=kind, want=_want(raw.get("want"), where),
                timeout=parse_duration(raw.get("timeout", DEFAULT_TIMEOUT), where),
                stop_on_fail=bool(raw.get("stop_on_fail", False)))
    if kind in ("local", "remote"):
        _fill_kind(step, raw, config_name, where)
    elif kind == "poll":
        if "want" in raw:
            raise SessionError(f"{where}: a poll's want goes in poll.until")
        step.poll, step.every, step.within = _poll(raw["poll"], sid, config_name, where, step.timeout)
    elif kind == "probe":
        raw_p = raw["probe"]
        if not isinstance(raw_p, dict) or set(raw_p) - PROBE_KEYS or "port" not in raw_p:
            raise SessionError(f"{where}: `probe` must be {{ port = 8188, path = \"/\", status = 200 }}")
        for key in ("port", "status", "local_port"):
            if key in raw_p and not (isinstance(raw_p[key], int) and not isinstance(raw_p[key], bool)
                                     and 0 < raw_p[key] < 65536):
                raise SessionError(f"{where}.probe.{key} must be a number")
        path_ = raw_p.get("path", "/")
        if not isinstance(path_, str) or not path_.startswith("/"):
            raise SessionError(f"{where}.probe.path must start with '/'")
        if step.want.file_absent:
            raise SessionError(f"{where}: want.file_absent checks remote paths, so it needs a remote step")
        step.probe = {"port": raw_p["port"], "path": path_, "status": raw_p.get("status", 200),
                      "local_port": raw_p.get("local_port")}
    elif kind == "interrupt":
        raw_i = raw["interrupt"]
        if not isinstance(raw_i, dict) or set(raw_i) != {"local", "after"}:
            raise SessionError(f"{where}: `interrupt` must be {{ local = [...], after = \"20s\" }}")
        check_local(raw_i["local"], config_name, f"{where}.interrupt")
        step.local = list(raw_i["local"])
        step.after = parse_duration(raw_i["after"], f"{where}.interrupt.after")
        if step.want.file_absent:
            raise SessionError(f"{where}: want.file_absent checks remote paths, so it needs a remote step")
    elif kind == "wait":
        step.wait = parse_duration(raw["wait"], f"{where}.wait")
    else:
        if not isinstance(raw["manual"], str):
            raise SessionError(f"{where}: `manual` must be the text of what to check by hand")
        step.manual = raw["manual"]
    return step


def load(path: str | Path) -> Session:
    """Parse and validate a session file. Raises SessionError before anything can run."""
    path = Path(path)
    try:
        data_bytes = path.read_bytes()
    except OSError as e:
        raise SessionError(f"Can't read session file {path}: {e}") from e
    try:
        data = tomllib.loads(data_bytes.decode())
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise SessionError(f"{path} isn't valid TOML: {e}") from e
    unknown = set(data) - TOP_KEYS
    if unknown:
        raise SessionError(f"{path}: unknown top-level keys {sorted(unknown)}")
    name, config_name = data.get("name"), data.get("config")
    if not isinstance(name, str) or not _ID.match(name):
        raise SessionError(f"{path}: needs a `name` of letters, digits, '.', '_' or '-'")
    if not isinstance(config_name, str) or not config_name:
        raise SessionError(f"{path}: needs a `config` (configs/<config>.toml)")
    profiles = data.get("profiles", [])
    if not isinstance(profiles, list) or not all(isinstance(p, str) for p in profiles):
        raise SessionError(f"{path}: `profiles` must be a list of profile names")
    teardown = data.get("teardown", {})
    if not isinstance(teardown, dict) or set(teardown) - TEARDOWN_KEYS:
        raise SessionError(f"{path}: `teardown` may only set delete_filesystem and want")
    teardown_want = _teardown_want(teardown.get("want"), f"{path}: teardown")
    vars_ = data.get("vars", {})
    if not isinstance(vars_, dict) or not all(_VAR.match(k) and isinstance(v, (str, int, float))
                                              for k, v in vars_.items()):
        raise SessionError(f"{path}: `[vars]` must map shell variable names to strings")
    raw_steps = data.get("step", [])
    if not isinstance(raw_steps, list) or not raw_steps:
        raise SessionError(f"{path}: needs at least one [[step]]")
    steps = [_step(raw, n, config_name) for n, raw in enumerate(raw_steps, 1)]
    seen: set[str] = set()
    for s in steps:
        if s.id in seen:
            raise SessionError(f"{path}: step id '{s.id}' is used twice")
        seen.add(s.id)
    return Session(name=name, config=config_name, path=path, sha256=hashlib.sha256(data_bytes).hexdigest(),
                   steps=steps, profiles=profiles, delete_filesystem=bool(teardown.get("delete_filesystem")),
                   vars={k: str(v) for k, v in vars_.items()}, teardown_want=teardown_want)


def _teardown_want(raw: Any, where: str) -> Want | None:
    """The teardown's want: regexes on `down`'s output only (it runs locally, and must exit 0 to pass)."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise SessionError(f"{where}.want must be a table")
    unknown = set(raw) - TEARDOWN_WANT_KEYS
    if unknown:
        raise SessionError(f"{where}.want: unknown keys {sorted(unknown)} (supported: "
                           f"{', '.join(sorted(TEARDOWN_WANT_KEYS))}; `down` must exit 0 for the teardown to pass)")
    want = _want(raw, where)
    if not want.output and not want.absent:
        raise SessionError(f"{where}.want: needs `output` or `absent`")
    return want
