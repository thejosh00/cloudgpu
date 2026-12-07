"""`cloudgpu pin show` / `pin upgrade <app>` and `status` pinned vs installed (4.2 part 2).

No network, no Lambda, no ssh: upstreams are bare repos in tmp dirs, the pins file is a tmp
copy, and `status` reads a canned remote answer (its ssh and rsync are monkeypatched).
"""

from __future__ import annotations

import cloudgpu.local.host_cmds
import cloudgpu.local.lock_cmds
import cloudgpu.local.forwarding
import cloudgpu.local.lambda_api
import cloudgpu.local.provisioning
import cloudgpu.local.status_view
import cloudgpu.local.sync_steps
import cloudgpu.local.targets
import json
import re
import shutil
import subprocess

import pytest
from click.testing import CliRunner
from rich.console import Console

from cloudgpu import cli
from cloudgpu.local import display, sync
from cloudgpu.remote import pins as remote_pins

try:  # absent before 4.2 part 2: each test then fails on its own rather than all at collection
    from cloudgpu.local import pins
except ImportError:
    pins = None

GIT_ID = ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]


def _git(*args, cwd=None) -> str:
    return subprocess.run(["git", *GIT_ID, *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def upstream(tmp_path):
    """A bare repo with one commit, and a helper that adds a commit and returns its sha."""
    bare = tmp_path / "upstream.git"
    work = tmp_path / "work"
    _git("init", "--bare", "-b", "main", str(bare))
    _git("init", "-b", "main", str(work))
    _git("remote", "add", "origin", str(bare), cwd=work)

    def commit(msg: str) -> str:
        (work / "f.txt").write_text(msg)
        _git("add", "f.txt", cwd=work)
        _git("commit", "-m", msg, cwd=work)
        _git("push", "-q", "origin", "main", cwd=work)
        return _git("rev-parse", "HEAD", cwd=work)

    first = commit("first")
    return bare, commit, first


@pytest.fixture
def pins_file(tmp_path, monkeypatch, upstream):
    """A copy of the real pins.json whose comfyui repo is the local bare repo (file://)."""
    bare, _, first = upstream
    path = tmp_path / "pins.json"
    shutil.copy(remote_pins.PINS_FILE, path)
    data = json.loads(path.read_text())
    data["comfyui"] = {"repo": f"file://{bare}", "commit": first}
    path.write_text(json.dumps(data, indent=2) + "\n")
    monkeypatch.setattr(pins, "PINS_FILE", str(path))
    monkeypatch.delenv(pins.UPSTREAM_ENV, raising=False)
    return path


def _changed_lines(before: str, after: str) -> list[tuple[str, str]]:
    a, b = before.splitlines(), after.splitlines()
    assert len(a) == len(b)
    return [(x, y) for x, y in zip(a, b) if x != y]


def test_pin_show_prints_each_apps_repo_and_commit(pins_file):
    """Catches: `pin show` missing, or leaving out an app, its repo or its full commit."""
    result = CliRunner().invoke(cli.cli, ["pin", "show"])
    assert result.exit_code == 0, result.output
    data = json.loads(pins_file.read_text())
    lines = result.output.splitlines()
    for app, entry in data.items():
        assert any(app in l and entry["repo"] in l and entry["commit"] in l for l in lines), result.output


def test_pin_upgrade_moves_the_pin_to_upstreams_head_and_changes_nothing_else(pins_file, upstream):
    """Catches: upgrade not resolving the pinned repo's head, rewriting other entries or the
    file's formatting, or not printing old -> new. (Criterion e.)"""
    _, commit, first = upstream
    new = commit("second")
    before = pins_file.read_text()

    result = CliRunner().invoke(cli.cli, ["pin", "upgrade", "comfyui"])

    assert result.exit_code == 0, result.output
    assert f"{first} -> {new}" in result.output
    after = pins_file.read_text()
    assert _changed_lines(before, after) == [(f'    "commit": "{first}"', f'    "commit": "{new}"')]
    assert list(json.loads(after)) == list(json.loads(before))
    assert remote_pins.load_pins(str(pins_file))["comfyui"].commit == new


def test_pin_upgrade_unknown_app_fails_clearly_and_writes_nothing(pins_file):
    """Catches: an unknown app exiting 0, a traceback instead of a message, or a write."""
    before = pins_file.read_text()
    result = CliRunner().invoke(cli.cli, ["pin", "upgrade", "nosuchapp"])
    assert result.exit_code != 0
    assert "nosuchapp" in result.output and "comfyui" in result.output
    assert not isinstance(result.exception, (KeyError, AttributeError))
    assert pins_file.read_text() == before


def test_pin_upgrade_unreachable_upstream_fails_and_writes_nothing(pins_file, tmp_path):
    """Catches: a failed ls-remote read as a head (or crashing), or the pin being changed."""
    data = json.loads(pins_file.read_text())
    data["comfyui"]["repo"] = f"file://{tmp_path}/missing.git"
    pins_file.write_text(json.dumps(data, indent=2) + "\n")
    before = pins_file.read_text()
    result = CliRunner().invoke(cli.cli, ["pin", "upgrade", "comfyui"])
    assert result.exit_code == 1, result.output
    assert "ls-remote" in result.output
    assert pins_file.read_text() == before


def test_pin_upgrade_upstream_override_points_at_a_local_repo(pins_file, tmp_path, monkeypatch):
    """Catches: the test-only override being ignored (an upgrade must reach the local repo
    named, not the pinned github URL), or it accepting a network URL."""
    other = tmp_path / "other"
    _git("init", "-b", "main", str(other))
    (other / "x").write_text("x")
    _git("add", "x", cwd=other)
    _git("commit", "-m", "x", cwd=other)
    head = _git("rev-parse", "HEAD", cwd=other)
    monkeypatch.setenv(pins.UPSTREAM_ENV, str(other))
    result = CliRunner().invoke(cli.cli, ["pin", "upgrade", "ai-toolkit"])
    assert result.exit_code == 0, result.output
    assert remote_pins.load_pins(str(pins_file))["ai-toolkit"].commit == head

    monkeypatch.setenv(pins.UPSTREAM_ENV, "https://example.invalid/x.git")
    result = CliRunner().invoke(cli.cli, ["pin", "upgrade", "ai-toolkit"])
    assert result.exit_code == 1 and "Refusing" in result.output


def test_pin_upgrade_uses_git_ls_remote_only(pins_file, upstream, monkeypatch):
    """Catches: upgrade reaching for anything but `git ls-remote` (a clone, a fetch, the API)."""
    _, commit, _ = upstream
    commit("second")
    calls = []
    real = subprocess.run

    def spy(cmd, *a, **kw):
        calls.append(list(cmd))
        return real(cmd, *a, **kw)

    monkeypatch.setattr(pins.subprocess, "run", spy)
    monkeypatch.setattr(cloudgpu.local.lambda_api, "_request", lambda *a, **k: pytest.fail("Lambda API used"))
    result = CliRunner().invoke(cli.cli, ["pin", "upgrade", "comfyui"])
    assert result.exit_code == 0, result.output
    assert calls and all(c[:2] == [pins.GIT, "ls-remote"] for c in calls), calls


# status

def _status(monkeypatch, apps: dict) -> str:
    """`cloudgpu status HOST` over a canned remote answer, rendered with a wide console."""
    for _mod in (cloudgpu.local.forwarding, cloudgpu.local.host_cmds, cloudgpu.local.lock_cmds, cloudgpu.local.status_view):
        monkeypatch.setattr(_mod, "_resolve_target", lambda h, c: ("ubuntu@1.2.3.4", "/lambda/nfs/x"))
    monkeypatch.setattr(sync, "sync_remote", lambda *a, **k: None)
    for _mod in (cloudgpu.local.lock_cmds, cloudgpu.local.provisioning, cloudgpu.local.status_view, cloudgpu.local.sync_steps, cloudgpu.local.targets):
        monkeypatch.setattr(_mod, "_remote_run",
                        lambda *a, **k: json.dumps({"detection": {}, "apps": apps}))
    monkeypatch.setattr(display, "console", Console(width=200, force_terminal=False))
    result = CliRunner().invoke(cli.cli, ["status", "ubuntu@1.2.3.4"])
    assert result.exit_code == 0, result.output
    return result.output


def _row(out: str, name: str) -> str:
    """``name``'s row of the "Pinned commits" table (the apps table also has a row per app)."""
    assert "Pinned commits" in out, out
    table = out[out.index("Pinned commits"):]
    [line] = [l for l in table.splitlines() if re.search(rf"[│|]\s*{re.escape(name)}\s*[│|]", l)]
    return line


def test_status_shows_pinned_vs_installed_and_marks_a_mismatch(pins_file, monkeypatch):
    """Catches: status not showing each app part's pinned and installed commit, or a commit
    off its pin not being marked."""
    p = remote_pins.load_pins(str(pins_file))
    stale = "0" * 40
    out = _status(monkeypatch, {
        "comfyui": {"status": "installed", "commit": p["comfyui"].commit, "manager_commit": stale},
        "ai-toolkit": {"status": "installed", "commit": p["ai-toolkit"].commit},
    })
    comfy = _row(out, "comfyui")
    assert p["comfyui"].commit[:12] in comfy and "match" in comfy and "MISMATCH" not in comfy
    manager = _row(out, "comfyui-manager")
    assert p["comfyui-manager"].commit[:12] in manager and stale[:12] in manager
    assert "MISMATCH" in manager
    assert "match" in _row(out, "ai-toolkit") and "MISMATCH" not in _row(out, "ai-toolkit")
    assert "is up" not in out


def test_status_says_when_an_installed_commit_was_not_recorded(pins_file, monkeypatch):
    """Catches: a record from before pins (no commit field) shown as matching, or crashing."""
    out = _status(monkeypatch, {"ai-toolkit": {"status": "installed"},
                                "comfyui": {"status": "installed", "commit": None,
                                            "manager_commit": None}})
    assert "not recorded" in _row(out, "ai-toolkit")
    assert "not installed" in _row(out, "comfyui-manager")
    assert "MISMATCH" not in out
