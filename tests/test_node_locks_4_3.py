"""Plan item 4.3 (part 3): custom nodes' requirements install under the ComfyUI package lock.

comfylib's ``custom_node`` installs a node's requirements into this architecture's ComfyUI venv.
With a lock in effect for this architecture (the same choice a fresh venv makes: the repo lock if
it was made for the current pins, else the recorded one if it was), that lock is a pip ``-c``
constraint, so a node's requirements can't move a package the lock pins. A stale lock (other pins)
or one for the other architecture is never a constraint: the install goes as before and says so.

The instance is a temp dir laid out as on a real filesystem: <fs>/cloudgpu/remote is a copy of
src/cloudgpu/remote (comfylib finds it beside CLOUDGPU_RUN_AS_APP, as `cloudgpu up` sets it), its
locks/ dir holds the repo locks, <fs>/cloudgpu/locks the recorded ones. sudo is the fake from
test_provision_as_app; the node's upstream is a local repo (file://); pip is a planted script
that records who ran it, its argv, and a copy and the mode of the constraint file it was given.

Since 4.4 the ComfyUI venv is sealed (read-only to cloudgpu-app): the node's requirements are
resolved by cloudgpu-app's pip (``--dry-run --report``, with the lock as ``-c``), and the frozen
``name==version`` list it reports is installed by the installer's own pip with ``--no-deps``. So
the constraint shapes the resolution, which is what decides every version installed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

import cloudgpu.remote
from cloudgpu.remote.arch import current_arch
from cloudgpu.templates.comfyui import comfylib
from tests.conftest import seal_test_venv
from tests.test_provision_as_app import APP_USER, Sandbox, executable, git

ARCH = current_arch()
OTHER_ARCH = "x64" if ARCH == "arm64" else "arm64"
LOCKED = ["torch==2.5.1+cu124", "torchvision==0.20.1+cu124", "torchaudio==2.5.1+cu124",
          "numpy==1.26.4", "pillow==10.4.0"]

# The venv's pip: records who ran it and its argv, keeps what it was given with -c (the resolve)
# and with -r when not a dry run (the frozen list the installer installs). A dry run prints the
# installation report cloudgpu-app's resolve reads; pip-fails makes the resolve conflict.
REPORT = json.dumps({"version": "1", "install": [
    {"metadata": {"name": "numpy", "version": "1.26.4"},
     "download_info": {"url": "https://files.pythonhosted.org/numpy-1.26.4.whl"}}]})
FAKE_PIP = """#!/bin/bash
S={sandbox}
echo "pip ran as ${{FAKE_SUDO_TARGET:-the caller, directly}}" >> "$S/calls.log"
echo "pip argv: $*" >> "$S/calls.log"
prev=
dry=
for a in "$@"; do [ "$a" = "--dry-run" ] && dry=1; done
for a in "$@"; do
  if [ "$prev" = "-c" ]; then
    cat "$a" > "$S/constraints.seen" 2>/dev/null || echo UNREADABLE > "$S/constraints.seen"
    ls -l "$a" | cut -c1-10 > "$S/constraints.mode"
  fi
  if [ "$prev" = "-r" ] && [ -z "$dry" ]; then
    cat "$a" > "$S/frozen.seen"
  fi
  prev="$a"
done
[ -e "$S/pip-fails" ] && {{ echo "ERROR: Cannot install because these package versions have conflicting dependencies." >&2; exit 1; }}
[ -n "$dry" ] && echo '{report}'
exit 0
"""


def lock_text(pins: dict[str, str], arch: str, lines: list[str]) -> str:
    head = " ".join(f"{k}={v}" for k, v in sorted(pins.items()))
    return f"# cloudgpu-lock pins: {head}\n# arch: {arch}\n" + "".join(l + "\n" for l in lines)


class Instance:
    """A filesystem with the remote tool synced, a ComfyUI venv and a custom node upstream."""

    def __init__(self, tmp_path: Path, monkeypatch, sandbox: Sandbox, *, with_locks=True):
        self.sandbox = sandbox
        self.cloudgpu = tmp_path / "fs" / "cloudgpu"
        self.remote = self.cloudgpu / "remote"
        shutil.copytree(Path(cloudgpu.remote.__file__).parent, self.remote,
                        ignore=shutil.ignore_patterns("__pycache__"))
        for stray in (self.remote / "locks").glob("*/*.txt"):  # no committed locks unless a test writes one
            stray.unlink()
        if not with_locks:  # a remote tool from before package locks
            (self.remote / "locks.py").unlink()
            shutil.rmtree(self.remote / "locks")
        pins = json.loads((self.remote / "pins.json").read_text())
        self.pins = {app: pins[app]["commit"] for app in ("comfyui", "comfyui-manager")}

        self.origin = tmp_path / "origin" / "node"
        self.origin.mkdir(parents=True)
        git("init", "-q", "-b", "main", cwd=self.origin)
        (self.origin / "requirements.txt").write_text("numpy\nsomepackage\n")
        git("add", ".", cwd=self.origin)
        git("commit", "-qm", "first", cwd=self.origin)
        self.rev = subprocess.run(["git", "-C", str(self.origin), "rev-parse", "HEAD"], check=True,
                                  capture_output=True, text=True).stdout.strip()
        self.url = f"file://{self.origin}"

        apps, venvs = tmp_path / "fs" / "apps", tmp_path / "fs" / "venvs"
        self.dest = apps / "comfyui" / "custom_nodes" / "node"
        self.req = self.dest / "requirements.txt"
        executable(venvs / ARCH / "comfyui" / "bin" / "pip",
                   FAKE_PIP.format(sandbox=sandbox.root, report=REPORT))
        seal_test_venv(venvs / ARCH / "comfyui")  # as 4.4 leaves it: the installer's, sealed
        monkeypatch.delenv("COMFYUI_DIR", raising=False)
        monkeypatch.setenv("CLOUDGPU_PERSISTENT_DIR", str(tmp_path / "fs"))
        monkeypatch.setenv("CLOUDGPU_APPS_DIR", str(apps))
        monkeypatch.setenv("CLOUDGPU_VENVS_DIR", str(venvs))
        monkeypatch.setenv("CLOUDGPU_RUN_AS_APP", str(self.remote / "run_as_app.py"))
        monkeypatch.setenv("PATH", sandbox.path)

    def repo_lock(self, arch=ARCH, pins=None, lines=LOCKED) -> Path:
        return self._write(self.remote / "locks" / arch / "comfyui.txt", arch, pins, lines)

    def recorded_lock(self, arch=ARCH, pins=None, lines=LOCKED) -> Path:
        return self._write(self.cloudgpu / "locks" / arch / "comfyui.txt", arch, pins, lines)

    def _write(self, path: Path, arch, pins, lines) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(lock_text(self.pins if pins is None else pins, arch, lines))
        return path

    def stale_pins(self) -> dict[str, str]:
        return {**self.pins, "comfyui": "0" * 40}

    def install(self):
        return comfylib.custom_node(self.url, rev=self.rev)

    @property
    def pip_argv(self) -> list[str]:
        """The argv of the one resolve, by cloudgpu-app's pip, of the node's requirements."""
        runs = [argv for who, argv in self.sandbox.pip_runs() if who == APP_USER]
        assert len(runs) == 1, self.sandbox.log
        return runs[0].split()

    def assert_installed_frozen(self):
        """The installer installed exactly what the resolve reported, frozen, and never read the
        node's requirements file itself (sandbox.assert_pip_resolved_as_app_and_installed_frozen)."""
        self.sandbox.assert_pip_resolved_as_app_and_installed_frozen(self.req)
        assert (self.sandbox.root / "frozen.seen").read_text().splitlines() == ["numpy==1.26.4"]

    @property
    def constraints_seen(self) -> list[str]:
        return (self.sandbox.root / "constraints.seen").read_text().splitlines()


@pytest.fixture
def sandbox(tmp_path):
    root = tmp_path / "sandbox"
    root.mkdir()
    return Sandbox(root)


@pytest.fixture
def box(tmp_path, monkeypatch, sandbox):
    return Instance(tmp_path, monkeypatch, sandbox)


def constraint_file(argv: list[str]) -> str:
    assert "-c" in argv, argv
    return argv[argv.index("-c") + 1]


# --- a lock in effect constrains the node's requirements -------------------------------------


class TestLockInEffect:
    def test_repo_lock_for_this_arch_and_pins_is_the_constraint(self, box, sandbox, capsys):
        lock = box.repo_lock()
        box.install()
        argv = box.pip_argv
        assert argv[:7] == ["install", "--dry-run", "--quiet", "--report", "-", "-r", str(box.req)]
        constraint_file(argv)
        assert box.constraints_seen == LOCKED   # exactly the lock's pins, header left out
        box.assert_installed_frozen()  # resolved as cloudgpu-app, frozen list as the installer
        assert str(lock) in capsys.readouterr().out

    def test_recorded_lock_is_the_constraint_when_the_repo_has_none(self, box, capsys):
        lock = box.recorded_lock(lines=["numpy==1.26.3", "torch==2.5.0+cu124"])
        box.install()
        constraint_file(box.pip_argv)
        assert box.constraints_seen == ["numpy==1.26.3", "torch==2.5.0+cu124"]
        assert str(lock) in capsys.readouterr().out

    def test_repo_lock_wins_over_the_recorded_one(self, box):
        box.repo_lock(lines=["numpy==1.26.4"])
        box.recorded_lock(lines=["numpy==1.26.3"])
        box.install()
        assert box.constraints_seen == ["numpy==1.26.4"]

    def test_stale_repo_lock_falls_back_to_a_current_recorded_one(self, box):
        box.repo_lock(pins=box.stale_pins(), lines=["numpy==1.0.0"])
        box.recorded_lock(lines=["numpy==1.26.3"])
        box.install()
        assert box.constraints_seen == ["numpy==1.26.3"]

    def test_constraint_file_is_readable_by_the_app_user_and_gone_afterwards(self, box, sandbox):
        box.repo_lock()
        box.install()
        path = constraint_file(box.pip_argv)
        assert box.constraints_seen != ["UNREADABLE"]
        # Written by the provisioning user: cloudgpu-app (pip) can read it, never write it.
        assert (sandbox.root / "constraints.mode").read_text().strip() == "-rw-r--r--"
        assert not Path(path).exists()

    def test_lines_a_constraint_file_cant_hold_are_left_out(self, box, capsys):
        box.repo_lock(lines=[
            "numpy==1.26.4",
            "mylib @ file:///home/ubuntu/wheels/mylib-0.1-py3-none-any.whl",
            "-e git+https://github.com/x/y@abc#egg=y",
            "--extra-index-url https://download.pytorch.org/whl/cu124",
            "torch==2.5.1+cu124",
            "old_style===1.0",
            "# a comment",
            "",
        ])
        box.install()
        assert box.constraints_seen == ["numpy==1.26.4", "torch==2.5.1+cu124", "old_style===1.0"]

    def test_a_node_whose_requirements_conflict_with_the_lock_fails_naming_it(
            self, box, sandbox, capfd):
        lock = box.repo_lock()
        sandbox.flag("pip-fails")
        with pytest.raises(SystemExit) as e:
            box.install()
        assert e.value.code != 0
        err = capfd.readouterr().err
        assert "requirements for custom node node" in err and str(lock) in err
        assert not Path(constraint_file(box.pip_argv)).exists()


# --- no lock in effect: install as before, and say so ----------------------------------------


class TestNoLockInEffect:
    def test_no_lock_installs_as_before_and_says_unconstrained(self, box, sandbox, capsys):
        box.install()
        assert box.pip_argv == ["install", "--dry-run", "--quiet", "--report", "-", "-r", str(box.req)]
        box.assert_installed_frozen()
        assert "unconstrained" in capsys.readouterr().out

    def test_other_arch_lock_is_never_a_constraint(self, box, capsys):
        box.repo_lock(arch=OTHER_ARCH)
        box.recorded_lock(arch=OTHER_ARCH)
        box.install()
        assert box.pip_argv == ["install", "--dry-run", "--quiet", "--report", "-", "-r", str(box.req)]
        assert "unconstrained" in capsys.readouterr().out

    def test_stale_lock_is_never_a_constraint_and_says_so(self, box, capsys):
        lock = box.repo_lock(pins=box.stale_pins())
        box.install()
        assert box.pip_argv == ["install", "--dry-run", "--quiet", "--report", "-", "-r", str(box.req)]
        out = capsys.readouterr().out
        assert str(lock) in out and "0" * 40 in out and "unconstrained" in out

    def test_stale_recorded_lock_is_never_a_constraint(self, box, capsys):
        box.recorded_lock(pins=box.stale_pins())
        box.install()
        assert box.pip_argv == ["install", "--dry-run", "--quiet", "--report", "-", "-r", str(box.req)]
        assert "unconstrained" in capsys.readouterr().out

    def test_remote_tool_from_before_locks_fails_clearly_and_runs_no_pip(
            self, tmp_path, monkeypatch, sandbox, capfd):
        """Catches (4.4): a remote tool from before package locks has no frozen installs, so the
        node's requirements can't go into the sealed venv safely; the provision must stop saying
        so, never fall back to handing the requirements file to a pip."""
        box = Instance(tmp_path, monkeypatch, sandbox, with_locks=False)
        with pytest.raises(SystemExit) as e:
            box.install()
        assert e.value.code != 0
        err = capfd.readouterr().err
        assert "requirements for custom node node" in err and "cloudgpu up" in err
        sandbox.assert_never_ran("pip")
