"""Plan item 3-session-v9: sessions/phase3-v9.toml, and the check runner capturing local steps unwrapped.

phase3-v8 stopped at s1-up because rich wrapped `up`'s restore count at 80 columns in the runner's capture
(its stdout is a pipe), and the want's literal spaces can't match a line break. These tests pin the runner
fix (a local step's child gets a very wide COLUMNS), v9's whitespace-tolerant restore-count pattern, and
the new 8.2 `status --json` step. No real API, instance or key: the fake Lambda and its shims only.
"""

from __future__ import annotations

import ast
import dataclasses
import io
import json
import re
import sys
from pathlib import Path

from cloudgpu.check import session as session_mod
from tests.fake_lambda import FakeLambda
from tests.test_check_runner import _LINE_COMMENT, _run_phase3_against_the_fake

SESSIONS = Path(__file__).parent.parent / "sessions"
PHASE3_V8 = SESSIONS / "phase3-v8.toml"
PHASE3_V9 = SESSIONS / "phase3-v9.toml"
V8_RESTORE = "0 restored, 5 with nothing in the bucket"


def _step(path: Path, step_id: str):
    return next(st for st in session_mod.load(path).steps if st.id == step_id)


def _restore_message() -> str:
    """The line `up` relays from the instance after an empty restore, built from datasync.py's own format
    strings (notes, then the unrecorded-restore log line), with 0 restored and 5 with nothing, and log's
    ">>> " prefix."""
    from cloudgpu.remote import datasync

    tree = ast.parse(Path(datasync.__file__).read_text())
    fstrings = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            fstrings.append([v.value if isinstance(v, ast.Constant) else v for v in node.values])

    def text(parts, fill):
        return "".join(p if isinstance(p, str) else fill[ast.unparse(p.value)] for p in parts)

    notes_fmt = next(p for p in fstrings if any(isinstance(x, str) and " with nothing in the bucket" in x for x in p))
    notes = text(notes_fmt, {"len(restored)": "0", "len(empty)": "5"})
    log_fmt = next(p for p in fstrings if p and isinstance(p[0], str) and p[0].startswith("restore copied from")
                   and any(isinstance(x, str) and "the caller records it" in x for x in p))
    remote = "b2:cloudgpu-sync-bucket/v2probe-v9/lambda-nfs-v2sync9"
    message = ">>> " + text(log_fmt, {"remote": remote, "notes": notes})
    assert len(message) > 80 and V8_RESTORE in message, message
    return message


def _wrapped_at_80(message: str) -> str:
    """As cloudgpu's console prints it when rich falls back to 80 columns (stdout a pipe, no COLUMNS)."""
    from rich.console import Console

    buf = io.StringIO()
    Console(file=buf, width=80, force_terminal=False).print(message)
    return buf.getvalue()


# --- the session file ---------------------------------------------------------------------------


def test_phase3_v9_session_parses_and_dry_runs_clean():
    from cloudgpu.check import runner

    s = session_mod.load(PHASE3_V9)
    lines: list[str] = []
    assert runner.dry_run(s, echo=lambda t="", err=False: lines.append(t)) == 0, lines
    assert lines[-1] == "Nothing was launched. No problems found."
    assert s.name == "phase3-v9" and s.config.endswith("/v2-probe-cfg/sync-v9.toml") and s.delete_filesystem is True
    steps = {st.id: st for st in s.steps}
    assert steps["s1-up"].timeout == 90 * 60 and steps["s1-up"].want.exit == 0
    assert steps["s5-restore-from-v4-prefix"].kind == "manual"
    assert steps["s1-overrun-timeout"].want.timed_out is True
    # Below the top comment, nothing of v8's filesystem, prefix or config is left.
    assert not re.search(r"v2sync8|v2probe-v8|sync-v8|phase3-v8", PHASE3_V9.read_text().split("\nname =")[1])
    # The new 8.2 step comes after s1-up's probes, and runs `status --json` against the session's config.
    ids = [st.id for st in s.steps]
    assert ids.index("s1-status-json") > ids.index("s1-probe-ai-toolkit") > ids.index("s1-up")
    assert steps["s1-status-json"].kind == "local" and steps["s1-status-json"].local == ["status", "--json"]
    assert runner.local_argv(steps["s1-status-json"], s)[-2:] == ["-C", s.config]
    # v8 is left as it was.
    v8 = session_mod.load(PHASE3_V8)
    assert v8.config.endswith("/sync-v8.toml") and V8_RESTORE in _step(PHASE3_V8, "s1-up").want.output


def test_phase3_v9_every_step_names_the_line_it_proves():
    lines = PHASE3_V9.read_text().splitlines()
    starts = [n for n, line in enumerate(lines) if line.strip() == "[[step]]"]
    assert len(starts) == len(session_mod.load(PHASE3_V9).steps)
    bare = [lines[n + 1] for n in starts if n == 0 or not _LINE_COMMENT.match(lines[n - 1])]
    assert not bare, f"steps with no line-naming comment directly above: {bare}"
    assert '# 3.12 "down -C <cfg> -y --skip-sync --delete-filesystem"' in lines[:starts[0]]
    status_json = starts[[lines[n + 1] for n in starts].index('id = "s1-status-json"')]
    assert lines[status_json - 1] == '# 8.2 "status -C <config> --json on a real instance"'


# --- the runner captures a local step's output unwrapped ---------------------------------------


def test_runner_captures_a_long_rich_message_from_a_local_step_on_one_line(monkeypatch, tmp_path):
    # Catches: rich wrapping at 80 columns in a local step's capture (the pipe isn't a terminal), which
    # split v8's restore count over two lines so its literal pattern failed on a right `up`.
    from cloudgpu.check import runner

    message = _restore_message()
    monkeypatch.delenv("COLUMNS", raising=False)  # as in the person's run: whatever the runner gives the child
    monkeypatch.delenv("LINES", raising=False)
    # The step's command prints through cloudgpu's own console (display.info, as `up` reports), not click.
    script = "import sys; from cloudgpu.local import display; display.info(sys.argv[1])"
    monkeypatch.setattr(runner, "_cli_argv", lambda args: [sys.executable, "-c", script, message])
    (tmp_path / "s.toml").write_text(
        'name = "wrap"\nconfig = "box"\n\n# none "test"\n[[step]]\nid = "say"\nlocal = ["status"]\n'
        f"want = {{ exit = 0, output = ['{V8_RESTORE}'] }}\ntimeout = \"1m\"\n")
    s = session_mod.load(tmp_path / "s.toml")
    outcome, _, output = runner._once(s.steps[0], s, None, {}, runner.Clock())
    assert message in output.splitlines(), output
    assert outcome.status == "pass", (outcome.reason, output)
    # And v8's own s1-up pattern finds it in that capture.
    assert any(re.search(V8_RESTORE, line) for line in output.splitlines())
    assert re.search(_step(PHASE3_V8, "s1-up").want.output[1], output, re.MULTILINE)


def test_phase3_v9_restore_pattern_matches_on_one_line_and_wrapped_at_80():
    message = _restore_message()
    wrapped = _wrapped_at_80(message)
    assert "\n" in wrapped.rstrip("\n") and V8_RESTORE not in wrapped, wrapped  # it does wrap there
    up = _step(PHASE3_V9, "s1-up")
    pattern = next(p for p in up.want.output if p.startswith("0") and "restored" in p)
    for out in (message + "\n", wrapped):
        assert re.search(pattern, out, re.MULTILINE), (pattern, out)
    # Wherever the break falls (the remote's length moves it; v8's run broke after "5 with "): a line break,
    # as rich leaves it (the space dropped), at each space of the count.
    start = message.index(V8_RESTORE)
    spaces = [start + k for k, ch in enumerate(V8_RESTORE) if ch == " "]
    for at in spaces:
        moved = message[:at] + "\n" + message[at + 1:] + "\n"
        assert re.search(pattern, moved, re.MULTILINE), (pattern, moved)
    # Still the count it should be: not some other number restored or missing.
    for other in ("1 restored, 5 with nothing in the bucket", "0 restored, 4 with nothing in the bucket"):
        assert not re.search(pattern, _wrapped_at_80(message.replace(V8_RESTORE, other)), re.MULTILINE)


# --- 8.2: status --json on a real instance ------------------------------------------------------


def _status_json(tmp_path, apps: dict | None, *, base_url: str | None = None):
    from tests.test_json_output import recorded, run, write_config

    with FakeLambda() as fake:
        inst = fake.add_instance(status="active")
        write_config(tmp_path, "box", recorded(inst))
        result = run(fake, tmp_path, ["status", "-C", "box", "--json"], base_url=base_url,
                     shim_env={"FAKE_SHIM_APPS": json.dumps(apps)} if apps is not None else None)
    return result


def test_phase3_v9_status_json_step_matches_what_status_json_prints_with_two_apps(tmp_path):
    # Catches: 8.2's patterns not matching the document `status --json` really prints (indent, key order,
    # true not True), or matching one that lacks an app or wasn't reached.
    from cloudgpu.check import runner

    step = _step(PHASE3_V9, "s1-status-json")
    both = {"comfyui": {"status": "installed", "port": 8188}, "ai-toolkit": {"status": "installed", "port": 8675}}
    result = _status_json(tmp_path / "both", both)
    json.loads(result.stdout)  # one JSON document on stdout
    assert runner.check_want(step, result.returncode, result.stdout + result.stderr) == (True, ""), result.stdout
    # Either order of the apps.
    swapped = _status_json(tmp_path / "swapped", dict(reversed(list(both.items()))))
    assert runner.check_want(step, swapped.returncode, swapped.stdout + swapped.stderr) == (True, "")
    # One app missing: fails.
    one = _status_json(tmp_path / "one", {"comfyui": both["comfyui"]})
    assert runner.check_want(step, one.returncode, one.stdout + one.stderr)[0] is False
    # An app named only inside another key (not under "apps"): fails.
    doc = json.loads(result.stdout)
    doc.update(apps={}, detection={**doc["detection"], "notes": {"comfyui": 1, "ai-toolkit": 2}})
    assert runner.check_want(step, 0, json.dumps(doc, indent=2))[0] is False
    # Not reached: fails.
    doc = json.loads(result.stdout)
    doc.update(reachable=False)
    assert runner.check_want(step, 0, json.dumps(doc, indent=2))[0] is False


def test_phase3_v9_runs_against_the_fake(tmp_path, monkeypatch):
    # As v8's: the overrun step's 1m is 3s here; the fake's `up` installs no app, so the installer phase
    # stamp and AI Toolkit's requirements line are dropped from s1-up (v8's tests cover them). The fake's
    # instance reports both apps, so the new 8.2 step has something to find.
    def adapt(st):
        if st.id == "s1-overrun-timeout":
            return dataclasses.replace(st, timeout=3.0)
        if st.id == "s1-up":
            drop = [p for p in st.want.output if p.startswith(">>> \\[") or p.startswith("Installing AI Toolkit")]
            assert len(drop) == 2, st.want.output
            return dataclasses.replace(st, want=dataclasses.replace(
                st.want, output=[p for p in st.want.output if p not in drop]))
        return st

    monkeypatch.setenv("FAKE_SHIM_APPS", json.dumps({"comfyui": {"status": "installed", "port": 8188},
                                                     "ai-toolkit": {"status": "installed", "port": 8675}}))
    rc, verdict, calls, wall = _run_phase3_against_the_fake(tmp_path, monkeypatch, "phase3-v9", "v2probe-v9", adapt)
    steps = {st["id"]: st for st in verdict["steps"]}
    assert rc == 0, [(st["id"], st.get("reason")) for st in verdict["steps"] if st["status"] == "fail"]
    assert {st["status"] for st in verdict["steps"]} == {"pass", "manual"}
    assert sum(st["status"] == "pass" for st in verdict["steps"]) == 26  # v8's 25 and s1-status-json
    assert steps["s1-status-json"]["status"] == "pass"
    assert steps["s1-overrun-timeout"]["reason"].startswith("timed out after 3s, as wanted")
    assert steps["s1-after-timeout"]["status"] == "pass" and steps["s7-gone"]["status"] == "pass"
    assert wall < 300, f"the session took {wall:.0f}s: the overrun step ran on"
    assert verdict["teardown"]["ok"] is True, verdict["teardown"]
    assert any(" datasync restore" in c for c in calls) and any("--hours 0.1 " in c for c in calls)
