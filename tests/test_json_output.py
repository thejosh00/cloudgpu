"""`--json` on the read-only commands an agent asks (plan item 8.2): `ls`, `status`, `lambda instances`
and `lambda filesystems` print one JSON document on stdout and nothing else there.

No real API, instance or key. Each command runs as the real CLI in a subprocess against the fake
Lambda, with ssh and rsync shimmed (tests/fake_lambda), and stdout kept apart from stderr so a
warning that leaked onto stdout would break `json.loads`. The sync fields of `status` are checked
in process, with the remote `status` answer faked (as tests/test_status_unreachable_3_8.py does).
"""

from __future__ import annotations

import cloudgpu.local.lock_cmds
import cloudgpu.local.sync
import cloudgpu.local.provisioning
import cloudgpu.local.status_view
import cloudgpu.local.sync_steps
import cloudgpu.local.targets
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from click.testing import CliRunner

from tests.fake_lambda import API_BASE_ENV, SHIM_PATH, FakeLambda

KEY = "dummy-key-not-real-82c4e7"
UNREACHABLE = "http://127.0.0.1:9/api/v1"
HOST = "ubuntu@192.0.2.1"


def write_config(workdir: Path, name: str, state: dict | str | None = None) -> None:
    configs = workdir / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    (configs / f"{name}.toml").write_text(f'filesystem = "box-fs"\ngpu = ["a10"]\nssh_key = "fake-key"\n')
    if state is not None:
        (configs / f"{name}.state.json").write_text(state if isinstance(state, str) else json.dumps(state))


def recorded(instance_id: str, *, hours_ago: float = 0, **extra) -> dict:
    return {
        "instance_id": instance_id, "ip": "192.0.2.1", "host": HOST,
        "persistent_dir": "/lambda/nfs/box-fs", "filesystem": "box-fs",
        "instance_type": "gpu_1x_a10", "region": "us-fake-1", "price_cents_per_hour": 75,
        "launched_at": int(time.time() - hours_ago * 3600), **extra,
    }


def run(fake: FakeLambda, workdir: Path, args: list[str], *, base_url: str | None = None,
        shim_env: dict | None = None) -> subprocess.CompletedProcess:
    """The real `cloudgpu <args>` against the fake, stdout and stderr kept apart."""
    (workdir / "home").mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": f"{SHIM_PATH}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(workdir / "home"),
        "COLUMNS": "80",
        API_BASE_ENV: base_url or fake.base_url,
        "http_proxy": "http://127.0.0.1:9",
        "https_proxy": "http://127.0.0.1:9",
        "FAKE_SHIM_LOG": str(workdir / "shim-calls.jsonl"),
        "FAKE_SHIM_FILESYSTEM": "box-fs",
        "LAMBDA_API_KEY": KEY,
        "CLOUDGPU_TEST_LAMBDA_PACE": "30",
        **(shim_env or {}),
    }
    return subprocess.run([sys.executable, "-c", "from cloudgpu.cli import cli; cli()", *args],
                          cwd=workdir, env=env, capture_output=True, text=True, timeout=60)


def document(result: subprocess.CompletedProcess) -> dict | list:
    """stdout, which must be exactly one JSON document."""
    assert "Traceback" not in result.stderr, result.stderr
    try:
        return json.loads(result.stdout)
    except ValueError as e:
        raise AssertionError(f"stdout is not one JSON document ({e}):\n{result.stdout}\n--- stderr:\n{result.stderr}")


def iso_seconds(value: str) -> float:
    when = datetime.fromisoformat(value.replace("Z", "+00:00"))
    assert when.tzinfo is not None and when.utcoffset().total_seconds() == 0, value
    return when.timestamp()


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# --- ls --------------------------------------------------------------------------------------------


def test_ls_json_rows_are_numbers_not_formatted_strings(tmp_path):
    """Catches: `ls --json` missing, or giving "$0.75/hr" / "2h 00m" / "~$1.50" strings instead of
    cents, seconds and dollars, or a local-time deadline instead of a UTC ISO time."""
    deadline = int(time.time() + 3 * 3600)
    with FakeLambda() as fake:
        inst = fake.add_instance(status="active")
        write_config(tmp_path, "box", recorded(inst, hours_ago=2, auto_terminate_at=deadline))
        write_config(tmp_path, "idle")
        result = run(fake, tmp_path, ["ls", "--json"])

    assert result.returncode == 0, result.stdout + result.stderr
    doc = document(result)
    assert doc["lambda_reachable"] is True and doc["lambda_error"] is None, doc
    rows = {r["config"]: r for r in doc["rows"]}
    box = rows["box"]
    assert box["id"] == inst and box["status"] == "active", box
    assert box["type"] == "gpu_1x_a10" and box["region"] == "us-fake-1", box
    assert box["price_cents_per_hour"] == 75 and is_number(box["price_cents_per_hour"]), box
    assert is_number(box["uptime_seconds"]) and abs(box["uptime_seconds"] - 7200) < 60, box
    assert is_number(box["cost_estimate_dollars"]) and abs(box["cost_estimate_dollars"] - 1.5) < 0.02, box
    assert iso_seconds(box["auto_terminate_at"]) == deadline, box
    assert box["overdue"] is False, box
    idle = rows["idle"]
    assert idle["id"] is None and idle["status"] is None and idle["price_cents_per_hour"] is None, idle
    assert idle["uptime_seconds"] is None and idle["auto_terminate_at"] is None, idle
    assert doc["total_cents_per_hour"] == 75 and is_number(doc["total_cents_per_hour"]), doc
    assert doc["problems"] == [] and doc["overdue"] == [], doc


def test_ls_json_lists_the_unrecorded_instance_and_counts_it(tmp_path):
    """Catches: the forgotten machine (no config records it) left out of the document or its total."""
    with FakeLambda() as fake:
        mine = fake.add_instance(status="active")
        stray = fake.add_instance(name="forgotten", status="active")
        write_config(tmp_path, "box", recorded(mine, hours_ago=1))
        result = run(fake, tmp_path, ["ls", "--json"])

    assert result.returncode == 0, result.stderr
    doc = document(result)
    strays = [r for r in doc["rows"] if r["config"] is None]
    assert [r["id"] for r in strays] == [stray], doc
    assert strays[0]["status"] == "active" and strays[0]["price_cents_per_hour"] == 75, strays
    assert doc["total_cents_per_hour"] == 150, doc


def test_ls_json_overdue_and_a_bad_state_file_are_listed(tmp_path):
    """Catches: the overdue and problem lists left out of the document (or printed onto stdout)."""
    with FakeLambda() as fake:
        inst = fake.add_instance(status="active")
        write_config(tmp_path, "box", recorded(inst, hours_ago=6, auto_terminate_at=int(time.time() - 2 * 3600)))
        write_config(tmp_path, "broken", "{not json")
        result = run(fake, tmp_path, ["ls", "--json"])

    doc = document(result)  # the problem is said on stderr, never on stdout
    rows = {r["config"]: r for r in doc["rows"]}
    assert rows["box"]["overdue"] is True, rows["box"]
    assert len(doc["overdue"]) == 1 and inst in doc["overdue"][0], doc
    assert rows["broken"]["state_error"] and rows["broken"]["id"] is None, rows["broken"]
    assert len(doc["problems"]) == 1 and "broken" in doc["problems"][0], doc
    assert "broken" in result.stderr and "OVERDUE" in result.stderr, result.stderr


def test_ls_json_with_lambda_unreachable_still_gives_the_document_and_exits_1(tmp_path):
    """Catches: `ls --json` printing nothing (or exiting 0) when Lambda can't be asked."""
    with FakeLambda() as fake:
        write_config(tmp_path, "box", recorded("fake-instance-7", hours_ago=1))
        result = run(fake, tmp_path, ["ls", "--json"], base_url=UNREACHABLE)

    assert result.returncode == 1, result.stdout + result.stderr
    doc = document(result)
    assert doc["lambda_reachable"] is False and doc["lambda_error"], doc
    assert doc["total_cents_per_hour"] is None, doc
    box = {r["config"]: r for r in doc["rows"]}["box"]
    assert box["id"] == "fake-instance-7" and box["status"] == "unknown", box
    assert "Lambda couldn't be asked" in result.stderr, result.stderr
    assert KEY not in result.stdout + result.stderr


# --- status ----------------------------------------------------------------------------------------


def test_status_json_has_the_remote_answer_and_the_local_side(tmp_path):
    """Catches: `status --json` missing, dropping what the instance reported, or the local fields;
    and the unloadable-profile warning landing on stdout, which breaks the document."""
    apps = {"comfyui": {"status": "installed", "port": 8188}}
    with FakeLambda() as fake:
        inst = fake.add_instance(status="active")
        deadline = int(time.time() + 3600)
        write_config(tmp_path, "box", recorded(inst, auto_terminate_at=deadline,
                                               provisioned_profiles=["gone-by-name"]))
        result = run(fake, tmp_path, ["status", "-C", "box", "--json"],
                     shim_env={"FAKE_SHIM_APPS": json.dumps(apps)})

    assert result.returncode == 0, result.stdout + result.stderr
    doc = document(result)
    assert doc["config"] == "box" and doc["host"] == HOST, doc
    assert doc["persistent_dir"] == "/lambda/nfs/box-fs", doc
    assert doc["reachable"] is True, doc
    assert doc["detection"]["persistent_dir"] == "/lambda/nfs/box-fs", doc
    assert doc["apps"] == apps, doc
    assert doc["sync"] is None, doc
    assert doc["overdue"] is False, doc
    assert iso_seconds(doc["auto_terminate_at"]) == deadline, doc
    assert doc["unloadable_profiles"] == ["gone-by-name"], doc
    assert "can't be loaded" in result.stderr, result.stderr


def test_status_json_on_an_overdue_instance_gives_the_document_and_exits_1(tmp_path):
    """Catches: the overdue exit lost under --json, or the document not printed when it exits 1."""
    deadline = int(time.time() - 2 * 3600)
    with FakeLambda() as fake:
        inst = fake.add_instance(status="active")
        write_config(tmp_path, "box", recorded(inst, hours_ago=5, auto_terminate_at=deadline))
        result = run(fake, tmp_path, ["status", "-C", "box", "--json"])

    assert result.returncode == 1, result.stdout + result.stderr
    doc = document(result)
    assert doc["overdue"] is True, doc
    assert iso_seconds(doc["auto_terminate_at"]) == deadline, doc
    assert doc["apps"] == {} and doc["reachable"] is True, doc
    assert "OVERDUE" in result.stderr, result.stderr


def test_status_json_unreachable_still_gives_the_document_and_exits_1(tmp_path):
    """Catches: an unreachable host under --json giving no document, or a different exit."""
    with FakeLambda() as fake:
        inst = fake.add_instance(status="active")
        write_config(tmp_path, "box", recorded(inst))
        result = run(fake, tmp_path, ["status", "-C", "box", "--json"],
                     shim_env={"FAKE_SHIM_FAIL_ON": "mkdir", "FAKE_SHIM_FAIL_EXIT": "255"})

    assert result.returncode == 1, result.stdout + result.stderr
    doc = document(result)
    assert doc["reachable"] is False and doc["config"] == "box", doc
    assert doc["detection"] is None and doc["apps"] is None, doc
    assert "Couldn't reach" in result.stderr, result.stderr


def test_status_json_includes_the_sync_the_instance_reports(tmp_path, monkeypatch):
    """Catches: the instance's sync answer dropped from the document."""
    from cloudgpu import cli

    sync_info = {"remote": "b2:bkt/x", "interval_minutes": 5, "timer_active": True,
                 "last_success": "2026-01-01T00:00:00Z", "age_seconds": 120}
    write_config(tmp_path, "c", {"host": HOST, "persistent_dir": "/lambda/nfs/p"})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cloudgpu.local.sync, "sync_remote", lambda host, pdir: None)
    for _mod in (cloudgpu.local.lock_cmds, cloudgpu.local.provisioning, cloudgpu.local.status_view, cloudgpu.local.sync_steps, cloudgpu.local.targets):
        monkeypatch.setattr(_mod, "_remote_run", lambda *a, **k: json.dumps(
        {"detection": {"persistent_dir": "/lambda/nfs/p"}, "apps": {}, "sync": sync_info}))
    r = CliRunner().invoke(cli.cli, ["status", "-C", "c", "--json"])
    assert r.exit_code == 0, r.output
    doc = json.loads(r.stdout)
    assert doc["sync"] == sync_info, doc
    assert doc["auto_terminate_at"] is None and doc["overdue"] is False, doc


# --- lambda instances / filesystems ----------------------------------------------------------------


def test_lambda_instances_json_is_lambdas_own_list(tmp_path):
    """Catches: `lambda instances --json` missing, or giving the table's cut columns, not Lambda's list."""
    with FakeLambda() as fake:
        inst = fake.add_instance(status="active")
        result = run(fake, tmp_path, ["lambda", "instances", "--json"])

    assert result.returncode == 0, result.stderr
    doc = document(result)
    assert isinstance(doc, list) and len(doc) == 1, doc
    assert doc[0]["id"] == inst and doc[0]["status"] == "active" and doc[0]["ip"] == "192.0.2.1", doc
    assert doc[0]["instance_type"] == {"name": "gpu_1x_a10", "price_cents_per_hour": 75}, doc
    assert doc[0]["region"]["name"] == "us-fake-1", doc


def test_lambda_filesystems_json_is_lambdas_own_list(tmp_path):
    """Catches: `lambda filesystems --json` missing, or reformatted instead of Lambda's list."""
    with FakeLambda() as fake:
        result = run(fake, tmp_path, ["lambda", "filesystems", "--json"])

    assert result.returncode == 0, result.stderr
    assert document(result) == [{"id": "fs-box-fs", "name": "box-fs", "region": {"name": "us-fake-1"}}]


def test_lambda_instances_json_on_an_api_error_prints_nothing_on_stdout_and_exits_1(tmp_path):
    """Catches: an API error under --json printed onto stdout, or exiting 0."""
    with FakeLambda(list_reads_then="http_500") as fake:
        result = run(fake, tmp_path, ["lambda", "instances", "--json"])

    assert result.returncode == 1, result.stdout + result.stderr
    assert result.stdout == "", result.stdout
    assert result.stderr.strip(), result.stderr
