"""Item 6.1: the billing guard reads activity (GPU, ComfyUI queue, ai-toolkit jobs).

Nothing here runs the real nvidia-smi, ComfyUI or ai-toolkit: nvidia-smi is a fake script on
a temp path, ComfyUI is a local fake HTTP server on a free port, and ai-toolkit's database is
a temp SQLite file. ``check()`` runs with the final sync not installed and ``terminate``
recorded, so the Lambda API is never reached.
"""

from __future__ import annotations

import http.server
import json
import os
import socket
import sqlite3
import stat
import threading
import time
from pathlib import Path

import pytest

from cloudgpu.remote import autoterminate as at

ACTIVE, IDLE, UNKNOWN = "active", "idle", "unknown"


@pytest.fixture(autouse=True)
def ample_timeout(monkeypatch):
    """Long enough for a fake that answers (a new nvidia-smi script, a local server) to start and answer on a busy
    machine: at 0.5s, `pytest -n auto` with other load saw a fake nvidia-smi read as unknown."""
    monkeypatch.setattr(at, "ACTIVITY_TIMEOUT_SECONDS", 10)


@pytest.fixture
def short_timeout(monkeypatch):
    """For the tests that wait the timeout out: short, so they do it quickly."""
    monkeypatch.setattr(at, "ACTIVITY_TIMEOUT_SECONDS", 0.5)


# --- GPU (nvidia-smi) ------------------------------------------------------------------


def fake_smi(tmp_path, monkeypatch, body: str) -> Path:
    """A fake nvidia-smi that records its argv and then runs ``body`` (sh)."""
    script = tmp_path / "bin" / "nvidia-smi"
    script.parent.mkdir(exist_ok=True)
    args = tmp_path / "smi-args"
    script.write_text(f'#!/bin/sh\necho "$@" > {args}\n{body}\n')
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(at, "NVIDIA_SMI", str(script))
    return args


def test_the_gpu_threshold_is_a_sensible_module_constant():
    # Catches: a threshold of 0 (any blip keeps the instance up) or one so high real work is idle.
    assert isinstance(at.GPU_BUSY_ABOVE_PERCENT, int)
    assert 1 <= at.GPU_BUSY_ABOVE_PERCENT <= 30


def test_gpu_above_the_threshold_is_active(tmp_path, monkeypatch):
    # Catches: utilisation ignored, or nvidia-smi asked for something other than utilisation.
    args = fake_smi(tmp_path, monkeypatch, "echo 87")
    reading = at.read_gpu()
    assert reading.state == ACTIVE
    assert "87%" in reading.reason
    assert args.read_text().split() == ["--query-gpu=utilization.gpu",
                                        "--format=csv,noheader,nounits"]


def test_gpu_below_and_at_the_threshold_is_idle(tmp_path, monkeypatch):
    # Catches: a comparison the wrong way round, or "at" counted as "above".
    fake_smi(tmp_path, monkeypatch, "echo 0")
    assert at.read_gpu().state == IDLE
    fake_smi(tmp_path, monkeypatch, f"echo {at.GPU_BUSY_ABOVE_PERCENT}")
    assert at.read_gpu().state == IDLE
    fake_smi(tmp_path, monkeypatch, f"echo {at.GPU_BUSY_ABOVE_PERCENT + 1}")
    assert at.read_gpu().state == ACTIVE


def test_any_busy_gpu_of_several_is_active(tmp_path, monkeypatch):
    # Catches: only the first GPU's line read on a multi-GPU instance.
    fake_smi(tmp_path, monkeypatch, "echo 0; echo 2; echo 95")
    assert at.read_gpu().state == ACTIVE
    fake_smi(tmp_path, monkeypatch, "echo 0; echo 2; echo 1")
    assert at.read_gpu().state == IDLE


def test_missing_nvidia_smi_is_unknown(tmp_path, monkeypatch):
    # Catches: a missing tool read as 0% (idle), which 6.2 would act on.
    monkeypatch.setattr(at, "NVIDIA_SMI", str(tmp_path / "no-such-nvidia-smi"))
    reading = at.read_gpu()
    assert reading.state == UNKNOWN and "nvidia-smi" in reading.reason


@pytest.mark.parametrize("body", [
    "echo 'NVIDIA-SMI has failed' >&2; exit 9",   # driver not loaded
    "echo '[N/A]'",                               # unreadable value
    "true",                                       # no output at all
])
def test_a_failing_or_unparseable_nvidia_smi_is_unknown(tmp_path, monkeypatch, body):
    # Catches: a failed or garbled read treated as idle (or crashing the guard).
    fake_smi(tmp_path, monkeypatch, body)
    assert at.read_gpu().state == UNKNOWN


def test_a_hung_nvidia_smi_is_unknown_within_the_timeout(tmp_path, monkeypatch, short_timeout):
    # Catches: nvidia-smi run without a timeout, holding the guard up.
    fake_smi(tmp_path, monkeypatch, "exec sleep 30")
    start = time.monotonic()
    reading = at.read_gpu()
    assert reading.state == UNKNOWN
    assert time.monotonic() - start < 5


# --- ComfyUI /queue --------------------------------------------------------------------


class FakeComfy:
    """A local HTTP server answering GET /queue like ComfyUI does."""

    def __init__(self):
        self.status = 200
        self.body: bytes = b'{"queue_running": [], "queue_pending": []}'
        self.delay = 0.0
        self.paths: list[str] = []
        self.release = threading.Event()
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                fake.paths.append(self.path)
                if fake.delay:
                    fake.release.wait(fake.delay)
                self.send_response(fake.status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(fake.body)

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/queue"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def queue(self, running: int, pending: int):
        item = lambda n: [n, f"prompt-{n}", {}, {}, []]  # noqa: E731
        self.body = json.dumps({"queue_running": [item(i) for i in range(running)],
                                "queue_pending": [item(i) for i in range(pending)]}).encode()

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def comfy(monkeypatch):
    fake = FakeComfy()
    monkeypatch.setattr(at, "COMFYUI_QUEUE_URL", fake.url)
    yield fake
    fake.close()


def test_the_queue_url_is_comfyuis_loopback_port():
    # Catches: the guard asking the wrong port or a public interface.
    assert at.COMFYUI_QUEUE_URL == "http://127.0.0.1:8188/queue"


def test_a_running_prompt_is_active(comfy):
    # Catches: queue_running ignored.
    comfy.queue(running=1, pending=0)
    reading = at.read_comfyui()
    assert reading.state == ACTIVE and "1 running" in reading.reason
    assert comfy.paths == ["/queue"]


def test_a_pending_prompt_is_active(comfy):
    # Catches: only queue_running counted, so a queue between prompts reads idle.
    comfy.queue(running=0, pending=3)
    reading = at.read_comfyui()
    assert reading.state == ACTIVE and "3 pending" in reading.reason


def test_an_empty_queue_is_idle(comfy):
    # Catches: any answer at all counted as activity.
    comfy.queue(running=0, pending=0)
    assert at.read_comfyui().state == IDLE


def test_comfyui_not_running_is_idle(monkeypatch):
    # Catches: connection refused (app stopped or not installed) read as unknown.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setattr(at, "COMFYUI_QUEUE_URL", f"http://127.0.0.1:{port}/queue")
    reading = at.read_comfyui()
    assert reading.state == IDLE and "not running" in reading.reason


def test_a_comfyui_that_does_not_answer_in_time_is_unknown(comfy, short_timeout):
    # Catches: no timeout on the request, or a timeout read as idle.
    comfy.delay = 10
    start = time.monotonic()
    reading = at.read_comfyui()
    assert reading.state == UNKNOWN
    assert time.monotonic() - start < 5


@pytest.mark.parametrize("status,body", [
    (500, b'{"error": "boom"}'),
    (200, b"<html>not json</html>"),
    (200, b'{"something": "else"}'),
    (200, b'{"queue_running": 3, "queue_pending": []}'),
])
def test_an_unexpected_comfyui_answer_is_unknown(comfy, status, body):
    # Catches: an error page or a changed API read as an empty queue.
    comfy.status, comfy.body = status, body
    assert at.read_comfyui().state == UNKNOWN


def test_a_proxy_in_the_environment_is_not_used_for_loopback(comfy, monkeypatch):
    # Catches: urllib sending the loopback request through http_proxy.
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9/")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9/")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    comfy.queue(running=1, pending=0)
    assert at.read_comfyui().state == ACTIVE


# --- ai-toolkit jobs (its SQLite database, read-only) ----------------------------------


JOB_TABLE = """CREATE TABLE "Job" (
    "id" TEXT NOT NULL PRIMARY KEY, "name" TEXT NOT NULL, "gpu_ids" TEXT NOT NULL,
    "job_config" TEXT NOT NULL, "created_at" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" DATETIME NOT NULL, "status" TEXT NOT NULL DEFAULT 'stopped',
    "stop" BOOLEAN NOT NULL DEFAULT false, "step" INTEGER NOT NULL DEFAULT 0,
    "info" TEXT NOT NULL DEFAULT '', "speed_string" TEXT NOT NULL DEFAULT '')"""


def make_db(persistent: Path, jobs: list[tuple[str, str]], schema: str = JOB_TABLE) -> Path:
    app = persistent / "apps" / "ai-toolkit"
    app.mkdir(parents=True, exist_ok=True)
    db = app / "aitk_db.db"
    con = sqlite3.connect(db)
    con.execute(schema)
    for name, status in jobs:
        con.execute('INSERT INTO "Job" (id, name, gpu_ids, job_config, updated_at, status) '
                    "VALUES (?, ?, '0', '{}', CURRENT_TIMESTAMP, ?)", (name, name, status))
    con.commit()
    con.close()
    return db


def test_the_db_path_is_under_the_app_dir(tmp_path):
    # Catches: looking for the db somewhere the installer never puts ai-toolkit.
    assert at.aitoolkit_db_path(str(tmp_path)) == str(tmp_path / "apps" / "ai-toolkit" / "aitk_db.db")


def test_a_running_job_is_active(tmp_path):
    # Catches: job status not read, or the wrong status value matched.
    make_db(tmp_path, [("old", "completed"), ("lora-v2", "running"), ("x", "stopped")])
    reading = at.read_aitoolkit(str(tmp_path))
    assert reading.state == ACTIVE and "lora-v2" in reading.reason


@pytest.mark.parametrize("jobs", [[], [("a", "completed"), ("b", "stopped"), ("c", "error")]])
def test_no_running_job_is_idle(tmp_path, jobs):
    # Catches: any job row (finished or failed) counted as activity.
    make_db(tmp_path, jobs)
    assert at.read_aitoolkit(str(tmp_path)).state == IDLE


def test_ai_toolkit_not_installed_is_idle(tmp_path):
    # Catches: an absent app (or a never-started one with no db yet) read as unknown.
    assert at.read_aitoolkit(str(tmp_path)).state == IDLE
    (tmp_path / "apps" / "ai-toolkit").mkdir(parents=True)
    assert at.read_aitoolkit(str(tmp_path)).state == IDLE
    assert not (tmp_path / "apps" / "ai-toolkit" / "aitk_db.db").exists()  # not created


@pytest.mark.parametrize("schema", [
    'CREATE TABLE "Other" (id TEXT)',                          # no Job table
    'CREATE TABLE "Job" (id TEXT, name TEXT, state TEXT)',     # no status column
])
def test_an_unexpected_schema_is_unknown(tmp_path, schema):
    # Catches: an upstream schema change read as "no jobs" (idle).
    make_db(tmp_path, [], schema=schema)
    assert at.read_aitoolkit(str(tmp_path)).state == UNKNOWN


def test_a_file_that_is_not_a_database_is_unknown(tmp_path):
    # Catches: a corrupt db crashing the guard or read as idle.
    app = tmp_path / "apps" / "ai-toolkit"
    app.mkdir(parents=True)
    (app / "aitk_db.db").write_bytes(b"this is not sqlite" * 100)
    assert at.read_aitoolkit(str(tmp_path)).state == UNKNOWN


def test_a_locked_db_is_unknown_within_the_timeout(tmp_path, short_timeout):
    # Catches: a locked db read as idle, or the guard waiting on the lock without a limit.
    db = make_db(tmp_path, [("lora", "running")])
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        start = time.monotonic()
        reading = at.read_aitoolkit(str(tmp_path))
        assert reading.state == UNKNOWN
        assert time.monotonic() - start < 5
    finally:
        holder.execute("ROLLBACK")
        holder.close()


def test_the_read_never_writes_or_keeps_a_lock(tmp_path):
    # Catches: a read-write open (root creating journal files, changing the db) or a
    # connection left open that would block ai-toolkit's next write.
    db = make_db(tmp_path, [("lora", "running")])
    before = (db.read_bytes(), db.stat().st_mtime_ns, sorted(os.listdir(db.parent)))
    assert at.read_aitoolkit(str(tmp_path)).state == ACTIVE
    assert (db.read_bytes(), db.stat().st_mtime_ns, sorted(os.listdir(db.parent))) == before
    writer = sqlite3.connect(db, timeout=0, isolation_level=None)
    writer.execute("BEGIN EXCLUSIVE")  # raises "database is locked" if the guard held on
    writer.execute("ROLLBACK")
    writer.close()


def test_a_read_only_db_file_is_still_read(tmp_path):
    # Catches: an open that needs write access (the read must work on a 0444 file).
    db = make_db(tmp_path, [("lora", "running")])
    db.chmod(0o444)
    try:
        assert at.read_aitoolkit(str(tmp_path)).state == ACTIVE
    finally:
        db.chmod(0o644)


def test_no_persistent_dir_in_the_config_is_unknown():
    # Catches: a config armed before persistent_dir was recorded read as "no ai-toolkit".
    assert at.read_aitoolkit(None).state == UNKNOWN


# --- combining -------------------------------------------------------------------------


def R(state, reason="r"):
    return at.Reading(state, reason)


@pytest.mark.parametrize("states,expected", [
    ((IDLE, IDLE, IDLE), IDLE),
    ((ACTIVE, IDLE, IDLE), ACTIVE),
    ((IDLE, IDLE, ACTIVE), ACTIVE),
    ((ACTIVE, UNKNOWN, IDLE), ACTIVE),      # active wins over unknown
    ((UNKNOWN, IDLE, IDLE), UNKNOWN),       # unknown wins over idle
    ((IDLE, UNKNOWN, UNKNOWN), UNKNOWN),
    ((UNKNOWN, UNKNOWN, UNKNOWN), UNKNOWN),
    ((ACTIVE, ACTIVE, ACTIVE), ACTIVE),
])
def test_the_combination_rules(states, expected):
    # Catches: unknown counted as idle (or as active), or one active source not enough.
    readings = dict(zip(("gpu", "comfyui", "ai-toolkit"), (R(s) for s in states)))
    assert at.combine(readings).state == expected


def test_the_reason_names_the_deciding_sources_only():
    # Catches: a reason that hides which source kept the instance up (or blames the wrong one).
    readings = {"gpu": R(ACTIVE, "utilisation 90%"), "comfyui": R(UNKNOWN, "timed out"),
                "ai-toolkit": R(ACTIVE, "job lora running")}
    reason = at.combine(readings).reason
    assert "gpu" in reason and "90%" in reason and "ai-toolkit" in reason and "lora" in reason
    assert "comfyui" not in reason
    unknown = at.combine({"gpu": R(IDLE, "0%"), "comfyui": R(UNKNOWN, "timed out"),
                          "ai-toolkit": R(IDLE, "none")}).reason
    assert "comfyui" in unknown and "gpu" not in unknown
    idle = at.combine({"gpu": R(IDLE, "0%"), "comfyui": R(IDLE, "empty"),
                       "ai-toolkit": R(IDLE, "none")}).reason
    assert all(name in idle for name in ("gpu", "comfyui", "ai-toolkit"))


def test_read_activity_reads_all_three_sources(tmp_path, monkeypatch):
    # Catches: a source left out of the reading, or ai-toolkit looked for outside the conf's dir.
    seen = {}
    monkeypatch.setattr(at, "read_gpu", lambda: R(IDLE, "0%"))
    monkeypatch.setattr(at, "read_comfyui", lambda: R(IDLE, "empty"))
    monkeypatch.setattr(at, "read_aitoolkit",
                        lambda d: seen.setdefault("dir", d) and R(ACTIVE, "job x running"))
    reading = at.read_activity({"persistent_dir": str(tmp_path)})
    assert seen["dir"] == str(tmp_path)
    assert reading.state == ACTIVE and "ai-toolkit" in reading.reason


def test_a_source_that_hangs_or_raises_is_unknown_and_bounded(monkeypatch, short_timeout):
    # Catches: one stuck or crashing source holding up (or breaking) the whole reading.
    release = threading.Event()
    monkeypatch.setattr(at, "read_gpu", lambda: release.wait(30) and R(IDLE))
    monkeypatch.setattr(at, "read_comfyui", lambda: 1 / 0)
    monkeypatch.setattr(at, "read_aitoolkit", lambda d: R(IDLE, "none"))
    try:
        start = time.monotonic()
        reading = at.read_activity({"persistent_dir": "/nowhere"})
        assert time.monotonic() - start < 10
    finally:
        release.set()
    assert reading.state == UNKNOWN
    assert "gpu" in reading.reason and "comfyui" in reading.reason


# --- check(): one log line, termination unchanged --------------------------------------


@pytest.fixture
def armed(tmp_path, monkeypatch):
    """An armed guard with no sync installed and a recorded terminate."""
    etc = tmp_path / "etc"
    etc.mkdir()
    for name, file in (("CONF_PATH", "autoterminate.json"),
                       ("FINAL_RECORD_PATH", "autoterminate-final.json"),
                       ("SYNC_SPEC_PATH", "datasync.json"), ("SYNC_SERVICE_PATH", "svc"),
                       ("SYNC_TIMER_PATH", "tmr"), ("SYNC_LAST_SUCCESS", "last-success")):
        monkeypatch.setattr(at, name, str(etc / file))
    persistent = tmp_path / "fs"
    (persistent / "cloudgpu").mkdir(parents=True)
    killed: list[str] = []
    monkeypatch.setattr(at, "terminate", lambda conf: killed.append(conf["instance_id"]))

    def arm(deadline):
        (etc / "autoterminate.json").write_text(json.dumps(
            {"instance_id": "i-abc", "deadline_epoch": deadline, "api_key": "k",
             "persistent_dir": str(persistent)}))
    return arm, killed, persistent


def fake_sources(monkeypatch, state):
    for name in ("read_gpu", "read_comfyui"):
        monkeypatch.setattr(at, name, lambda s=state: R(s, f"faked {s}"))
    monkeypatch.setattr(at, "read_aitoolkit", lambda d, s=state: R(s, f"faked {s}"))


@pytest.mark.parametrize("state", [ACTIVE, UNKNOWN, IDLE])
@pytest.mark.parametrize("past", [True, False])
def test_check_terminates_exactly_as_before_whatever_the_activity(armed, monkeypatch, state, past):
    # Catches: 6.1 changing when the guard terminates (that is 6.2's job).
    arm, killed, _ = armed
    fake_sources(monkeypatch, state)
    arm(time.time() - 60 if past else time.time() + 3600)
    assert at.check() == 0
    assert killed == (["i-abc"] if past else [])


def test_a_reading_that_blows_up_does_not_change_termination(armed, monkeypatch, capsys):
    # Catches: an exception in the new code stopping a due termination.
    arm, killed, _ = armed

    def boom(conf):
        raise RuntimeError("reader bug")
    monkeypatch.setattr(at, "read_activity", boom)
    arm(time.time() - 60)
    assert at.check() == 0
    assert killed == ["i-abc"]
    lines = [l for l in capsys.readouterr().err.splitlines() if "activity" in l]
    assert len(lines) == 1 and "unknown" in lines[0]


@pytest.mark.parametrize("past", [True, False])
def test_check_logs_the_reading_as_exactly_one_line(armed, monkeypatch, capsys, past):
    # Catches: no activity line, or one line per source cluttering the journal.
    arm, _, persistent = armed
    monkeypatch.setattr(at, "read_gpu", lambda: R(IDLE, "utilisation 0%"))
    monkeypatch.setattr(at, "read_comfyui", lambda: R(IDLE, "queue empty"))
    make_db(persistent, [("lora-v2", "running")])
    arm(time.time() - 60 if past else time.time() + 3600)
    at.check()
    lines = [l for l in capsys.readouterr().err.splitlines() if l.startswith(">>> activity")]
    assert len(lines) == 1
    assert lines[0].startswith(">>> activity: active")
    assert "ai-toolkit" in lines[0] and "lora-v2" in lines[0]
