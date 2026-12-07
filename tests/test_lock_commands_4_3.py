"""`cloudgpu lock show` / `lock pull <config> <app>` (plan item 4.3 part 2, criterion e).

No network, no Lambda, no ssh: the repo's locks dir and pins.json are temp copies, and the
instance is a temp filesystem. `lock pull`'s ssh is replaced in-process: `_remote_run` runs the
real remote tool (`python3 -m remote ... lock-read`) in this process against the temp
filesystem with the architecture mocked; rsync (sync_remote) is a no-op; ssh_run, subprocess
and the Lambda API fail the test if anything reaches them.
"""

from __future__ import annotations

import cloudgpu.local.host_cmds
import cloudgpu.local.lock_cmds
import cloudgpu.local.forwarding
import cloudgpu.local.lambda_api
import subprocess as _subprocess_mod
import cloudgpu.local.provisioning
import cloudgpu.local.status_view
import cloudgpu.local.sync_steps
import cloudgpu.local.targets
import contextlib
import io
import json
import os
import shlex
import shutil
import sys
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from cloudgpu import cli
from rich.console import Console

from cloudgpu.local import display, pins, ssh, sync
from cloudgpu.remote import locks as remote_locks
from cloudgpu.remote import pins as remote_pins

try:  # absent before 4.3 part 2: each test then fails on its own rather than all at collection
    from cloudgpu.local import locks
except ImportError:
    locks = None

HOST = "ubuntu@10.0.0.9"
MACHINES = {"arm64": "aarch64", "x64": "x86_64"}
LOCK_APPS = {"comfyui": ("comfyui", "comfyui-manager"), "ai-toolkit": ("ai-toolkit",)}
OLD = "1" * 40


def lock_text(pins_: dict[str, str], arch: str, lines: list[str]) -> str:
    head = " ".join(f"{k}={v}" for k, v in sorted(pins_.items()))
    return f"# cloudgpu-lock pins: {head}\n# arch: {arch}\n" + "".join(l + "\n" for l in lines)


def snapshot(*roots) -> dict[str, bytes]:
    """Every file under ``roots`` (path -> bytes), temp files included."""
    files = {}
    for root in roots:
        root = str(root)
        if os.path.isfile(root):
            files[root] = open(root, "rb").read()
            continue
        for d, _, names in os.walk(root):
            for n in names:
                p = os.path.join(d, n)
                files[p] = open(p, "rb").read()
    return files


class Box:
    """A temp repo (locks dir + pins.json) and a temp instance filesystem."""

    def __init__(self, tmp_path, monkeypatch):
        self.repo_locks = tmp_path / "repo" / "locks"
        self.repo_locks.mkdir(parents=True)
        monkeypatch.setattr(remote_locks, "REPO_LOCKS_DIR", str(self.repo_locks))
        self.pins_file = tmp_path / "repo" / "pins.json"
        shutil.copy(remote_pins.PINS_FILE, self.pins_file)
        monkeypatch.setattr(pins, "PINS_FILE", str(self.pins_file))
        self.fs = tmp_path / "fs"
        self.fs.mkdir()
        self.arch = "arm64"
        self.reads: list[str] = []
        self.synced = 0

        for _mod in (cloudgpu.local.forwarding, cloudgpu.local.host_cmds, cloudgpu.local.lock_cmds, cloudgpu.local.status_view):
            monkeypatch.setattr(_mod, "_resolve_target", self._resolve)
        monkeypatch.setattr(sync, "sync_remote", self._sync)
        for _mod in (cloudgpu.local.lock_cmds, cloudgpu.local.provisioning, cloudgpu.local.status_view, cloudgpu.local.sync_steps, cloudgpu.local.targets):
            monkeypatch.setattr(_mod, "_remote_run", self._remote_run)
        monkeypatch.setattr(ssh, "ssh_run", lambda *a, **k: pytest.fail(f"ssh_run reached: {a}"))
        monkeypatch.setattr(_subprocess_mod, "run", lambda *a, **k: pytest.fail(f"subprocess reached: {a}"))
        monkeypatch.setattr(cloudgpu.local.lambda_api, "_request", lambda *a, **k: pytest.fail("Lambda API used"))
        monkeypatch.setattr(display, "error_console", Console(stderr=True, width=300, force_terminal=False))
        self.config = None

    def _resolve(self, host, config_name):
        self.config = config_name
        return HOST, str(self.fs)

    def _sync(self, host, persistent_dir):
        self.synced += 1

    def _remote_run(self, host, persistent_dir, command, extra_args=None):
        """The real remote tool, run in-process as `python3 -m remote` would run it."""
        from cloudgpu.remote import __main__ as remote_main
        argv = ["remote", "--persistent-dir", persistent_dir, command, *(extra_args or [])]
        self.reads.append(shlex.join(argv[3:]))
        out = io.StringIO()
        with patch.object(sys, "argv", argv), patch("platform.machine", return_value=MACHINES[self.arch]), \
                contextlib.redirect_stdout(out):
            remote_main.main()
        return out.getvalue()

    def current(self, app: str) -> dict[str, str]:
        data = json.loads(self.pins_file.read_text())
        return {name: data[name]["commit"] for name in LOCK_APPS[app]}

    def stale(self, app: str) -> dict[str, str]:
        return {name: OLD for name in LOCK_APPS[app]}

    def record(self, arch: str, app: str, text: str) -> str:
        path = self.fs / "cloudgpu" / "locks" / arch / f"{app}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return str(path)

    def repo_lock(self, arch: str, app: str):
        return self.repo_locks / arch / f"{app}.txt"

    def put_repo(self, arch: str, app: str, text: str) -> None:
        p = self.repo_lock(arch, app)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def tree(self) -> dict[str, bytes]:
        return snapshot(self.repo_locks.parent, self.fs)


@pytest.fixture
def box(tmp_path, monkeypatch):
    return Box(tmp_path, monkeypatch)


def run(*args):
    return CliRunner().invoke(cli.cli, ["lock", *args])


# --- lock show ---------------------------------------------------------------------------------

def test_lock_show_says_per_arch_and_app_whether_each_lock_is_current_stale_or_missing(box):
    """Catches: `lock show` missing, an arch/app left out, a stale lock shown as current (or the
    reverse), or the pins it was made for not shown."""
    box.put_repo("arm64", "comfyui", lock_text(box.current("comfyui"), "arm64", ["numpy==1.26.4", "torch==2.5.1"]))
    box.put_repo("x64", "ai-toolkit", lock_text(box.stale("ai-toolkit"), "x64", ["numpy==1.26.4"]))

    result = run("show")

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()

    def line(arch, app):
        found = [l for l in lines if l.startswith(f"{arch}  {app}  ")]
        assert len(found) == 1, result.output
        return found[0]

    current = line("arm64", "comfyui")
    assert "current" in current and "2 packages" in current
    assert box.current("comfyui")["comfyui-manager"] in current
    stale = line("x64", "ai-toolkit")
    assert "STALE" in stale and f"ai-toolkit={OLD}" in stale
    assert box.current("ai-toolkit")["ai-toolkit"] in stale and "never installed" in stale
    assert "no lock" in line("arm64", "ai-toolkit") and "no lock" in line("x64", "comfyui")


def test_lock_show_reads_only_the_repo(box):
    """Catches: `show` reaching an instance (ssh/rsync) or the Lambda API: it reads the repo only."""
    box.put_repo("arm64", "comfyui", lock_text(box.current("comfyui"), "arm64", ["numpy==1.26.4"]))
    result = run("show")
    assert result.exit_code == 0, result.output
    assert box.synced == 0 and box.reads == []


# --- lock pull: the one file it changes (criterion e) -----------------------------------------

def test_lock_pull_copies_the_recorded_lock_into_the_repo_lock_path_and_changes_nothing_else(box):
    """Catches: pull writing anywhere but locks/<arch>/<app>.txt (another lock, another arch,
    pins.json, the instance's recorded lock), leaving a temp file, or changing the lock's text.
    (Criterion e.)"""
    other = lock_text(box.current("ai-toolkit"), "arm64", ["numpy==1.26.4"])
    box.put_repo("arm64", "ai-toolkit", other)
    box.put_repo("x64", "comfyui", lock_text(box.current("comfyui"), "x64", ["numpy==1.26.4"]))
    recorded = lock_text(box.current("comfyui"), "arm64", ["torch==2.5.1+cu124", "numpy==2.1.0"])
    box.record("arm64", "comfyui", recorded)
    box.record("x64", "comfyui", lock_text(box.current("comfyui"), "x64", ["numpy==9.9"]))
    before = box.tree()

    result = run("pull", "gh", "comfyui")

    assert result.exit_code == 0, result.output
    after = box.tree()
    target = str(box.repo_lock("arm64", "comfyui"))
    assert set(after) - set(before) == {target}
    assert set(before) - set(after) == set()
    assert [p for p in before if before[p] != after[p]] == []
    assert after[target].decode() == recorded
    assert oct(os.stat(target).st_mode & 0o777) == oct(0o644)
    assert box.config == "gh" and box.reads == ["lock-read --app comfyui"]
    assert "new lock" in result.output and "git diff" in result.output


def test_lock_pull_moves_a_stale_repo_lock_forward_and_says_what_changed(box):
    """Catches: pull refusing to replace an existing (stale) repo lock, or not saying the old and
    new pins and which packages changed, were added or removed."""
    box.put_repo("x64", "ai-toolkit", lock_text(box.stale("ai-toolkit"), "x64",
                                                ["numpy==1.26.4", "oldpkg==1.0", "torch==2.5.1"]))
    recorded = lock_text(box.current("ai-toolkit"), "x64", ["numpy==2.1.0", "newpkg==3.0", "torch==2.5.1"])
    box.arch = "x64"
    box.record("x64", "ai-toolkit", recorded)
    before = box.tree()

    result = run("pull", "a100", "ai-toolkit")

    assert result.exit_code == 0, result.output
    target = str(box.repo_lock("x64", "ai-toolkit"))
    after = box.tree()
    assert [p for p in set(before) | set(after) if before.get(p) != after.get(p)] == [target]
    assert after[target].decode() == recorded
    out = result.output
    assert f"ai-toolkit={OLD} -> ai-toolkit={box.current('ai-toolkit')['ai-toolkit']}" in out
    assert "numpy==1.26.4 -> numpy==2.1.0" in out
    assert "+ newpkg==3.0" in out and "- oldpkg==1.0" in out
    assert not any("torch" in l for l in out.splitlines())  # unchanged packages aren't listed


def test_lock_pull_reads_the_lock_for_the_instances_own_architecture(box):
    """Catches: pull reading (or writing) another architecture's lock than the instance's."""
    box.arch = "x64"
    box.record("arm64", "comfyui", lock_text(box.current("comfyui"), "arm64", ["numpy==1.0"]))
    x64 = lock_text(box.current("comfyui"), "x64", ["numpy==2.0"])
    box.record("x64", "comfyui", x64)

    result = run("pull", "a100", "comfyui")

    assert result.exit_code == 0, result.output
    assert box.repo_lock("x64", "comfyui").read_text() == x64
    assert not box.repo_lock("arm64", "comfyui").exists()


def test_lock_pull_of_an_identical_lock_writes_nothing(box):
    """Catches: pull rewriting a repo lock that already matches (a no-op must stay a no-op)."""
    text = lock_text(box.current("comfyui"), "arm64", ["numpy==2.1.0"])
    box.put_repo("arm64", "comfyui", text)
    box.record("arm64", "comfyui", text)
    target = box.repo_lock("arm64", "comfyui")
    os.utime(target, (1_000_000, 1_000_000))

    result = run("pull", "gh", "comfyui")

    assert result.exit_code == 0, result.output
    assert "nothing written" in result.output
    assert os.stat(target).st_mtime == 1_000_000


# --- lock pull: refusals -----------------------------------------------------------------------

def test_lock_pull_refuses_a_recorded_lock_made_for_other_pins(box):
    """Catches: pull copying a lock made for other pins than pins.json into the repo, where the
    installer would never use it (and a reviewer would think the lock moved forward)."""
    box.record("arm64", "comfyui", lock_text(box.stale("comfyui"), "arm64", ["numpy==2.1.0"]))
    box.put_repo("arm64", "comfyui", lock_text(box.stale("comfyui"), "arm64", ["numpy==1.0"]))
    before = box.tree()

    result = run("pull", "gh", "comfyui")

    assert result.exit_code == 1, result.output
    assert "was made for" in result.output and "pins are now" in result.output
    assert box.current("comfyui")["comfyui"] in result.output
    assert box.tree() == before


@pytest.mark.parametrize("bad", ["no-header", "other-arch", "no-packages"])
def test_lock_pull_refuses_a_recorded_lock_the_installer_could_not_use(box, bad):
    """Catches: pull accepting a lock with no pins header, one whose `# arch:` isn't the
    instance's, or one that lists no packages."""
    pins_ = box.current("comfyui")
    text = {
        "no-header": "# arch: arm64\nnumpy==2.1.0\n",
        "other-arch": lock_text(pins_, "x64", ["numpy==2.1.0"]),
        "no-packages": lock_text(pins_, "arm64", []),
    }[bad]
    box.record("arm64", "comfyui", text)
    before = box.tree()

    result = run("pull", "gh", "comfyui")

    assert result.exit_code == 1, result.output
    assert "not pulling it" in result.output
    assert box.tree() == before


def test_lock_pull_with_no_recorded_lock_fails_clearly_and_writes_nothing(box):
    """Catches: a missing recorded lock exiting 0, crashing, or writing an empty repo lock."""
    before = box.tree()
    result = run("pull", "gh", "ai-toolkit")
    assert result.exit_code == 1, result.output
    assert "No lock is recorded for ai-toolkit on arm64" in result.output
    assert not isinstance(result.exception, (KeyError, TypeError, FileNotFoundError))
    assert box.tree() == before


def test_lock_pull_refuses_an_unknown_app_before_touching_the_instance(box):
    """Catches: an unknown app reaching the instance, exiting 0, or a traceback."""
    result = run("pull", "gh", "nosuchapp")
    assert result.exit_code == 1, result.output
    assert "nosuchapp" in result.output and "comfyui" in result.output and "ai-toolkit" in result.output
    assert box.synced == 0 and box.reads == [] and box.config is None


def test_lock_pull_refuses_when_the_config_has_no_running_instance_and_starts_none(tmp_path, monkeypatch):
    """Catches: pull launching (or looking up) an instance, or not saying the config has none."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(display, "error_console", Console(stderr=True, width=300, force_terminal=False))
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "gh.toml").write_text('ssh_key = "k"\ngpu = ["gh200"]\n')
    monkeypatch.setattr(sync, "sync_remote", lambda *a, **k: pytest.fail("synced"))
    for _mod in (cloudgpu.local.lock_cmds, cloudgpu.local.provisioning, cloudgpu.local.status_view, cloudgpu.local.sync_steps, cloudgpu.local.targets):
        monkeypatch.setattr(_mod, "_remote_run", lambda *a, **k: pytest.fail("remote tool run"))
    monkeypatch.setattr(cloudgpu.local.lambda_api, "_request", lambda *a, **k: pytest.fail("Lambda API used"))
    monkeypatch.setattr(_subprocess_mod, "run", lambda *a, **k: pytest.fail(f"subprocess reached: {a}"))

    result = run("pull", "gh", "comfyui")

    assert result.exit_code != 0
    assert "no running instance" in result.output
    assert not (tmp_path / "configs" / "gh.state.json").exists()


# --- the remote side -----------------------------------------------------------------------------

def test_remote_lock_read_reports_arch_and_recorded_lock_and_null_when_none(box):
    """Catches: the remote command reading another arch's path, or failing when none is recorded."""
    text = lock_text(box.current("comfyui"), "arm64", ["numpy==2.1.0"])
    path = box.record("arm64", "comfyui", text)
    answer = json.loads(box._remote_run(HOST, str(box.fs), "lock-read", ["--app", "comfyui"]))
    assert answer == {"arch": "arm64", "path": path, "text": text}
    box.arch = "x64"
    answer = json.loads(box._remote_run(HOST, str(box.fs), "lock-read", ["--app", "comfyui"]))
    assert answer["arch"] == "x64" and answer["text"] is None and "/x64/" in answer["path"]
