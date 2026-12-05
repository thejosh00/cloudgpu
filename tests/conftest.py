"""Shared test fixtures."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest


@pytest.fixture
def tmp_persistent_dir(tmp_path):
    """Create a temporary persistent directory structure."""
    persistent = tmp_path / "nfs" / "my-filesystem"
    persistent.mkdir(parents=True)
    return str(persistent)


@pytest.fixture
def tmp_config_dir(tmp_path, monkeypatch):
    """Override config directory to a temp location."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setattr("cloudgpu.local.config.CONFIG_DIR", config_dir)
    monkeypatch.setattr("cloudgpu.local.config.CONFIG_FILE", config_dir / "config.json")
    return config_dir


@pytest.fixture(autouse=True)
def _short_launch_look_window(monkeypatch):
    """In-process tests: look for what a doubtful launch made over a tiny window, not a minute."""
    from cloudgpu.local import orchestration

    monkeypatch.setattr(orchestration, "LAUNCH_LOOK_WINDOW_SECONDS", 0.05)
    monkeypatch.setattr(orchestration, "LAUNCH_LOOK_EVERY_SECONDS", 0.01)


@pytest.fixture(autouse=True)
def _instance_marker(tmp_path_factory, monkeypatch):
    """Every test runs "on an instance" whose marker is a temp file, never the real path.

    Tests that check the refusal point the guard at a missing temp path themselves.
    """
    try:
        from cloudgpu.remote import instance
    except ImportError:  # base code without the guard (red runs)
        return
    marker = tmp_path_factory.mktemp("instance") / "instance"
    marker.write_text("")
    monkeypatch.setattr(instance, "MARKER", str(marker))


_REAL_ONLY = {"sudo", "su", "runuser", "systemctl", "systemd-run", "rclone"}
_SYSTEM_DIRS = ("/usr/", "/bin/", "/sbin/", "/opt/", "/Library/", "/System/")


@pytest.fixture(autouse=True)
def _refuse_real_privileged_commands(monkeypatch):
    """A test that reaches the real sudo/systemctl/rclone fails instead of running it.

    Fakes put on a temp PATH (or stubbed runners) are fine; only a program resolved
    to a system directory is refused, before it starts.
    """
    import shutil
    import subprocess

    real_init = subprocess.Popen.__init__

    def guarded_init(self, args, *a, **kw):
        argv = [args] if isinstance(args, (str, bytes, os.PathLike)) else list(args)
        first = os.fsdecode(argv[0]) if argv else ""
        if kw.get("shell") and isinstance(args, str):
            first = args.split()[0] if args.split() else ""
        name = os.path.basename(first)
        if name in _REAL_ONLY:
            env = kw.get("env")
            path = (env or os.environ).get("PATH", os.defpath) if env is not None else os.environ.get("PATH", os.defpath)
            resolved = first if os.sep in first else shutil.which(first, path=path)
            if resolved and os.path.realpath(resolved).startswith(_SYSTEM_DIRS):
                raise RuntimeError(f"test tried to run the real {name}: {argv!r}")
        return real_init(self, args, *a, **kw)

    monkeypatch.setattr(subprocess.Popen, "__init__", guarded_init)


def seal_test_venv(venv):
    """Leave a fixture venv as 4.4 leaves a real one: sealed, installer-owned, not group-writable.

    An unsealed venv is treated as a legacy shared venv and wiped (via sudo) before any install,
    so a test that builds its own venv and expects it to be kept must seal it first.
    """
    import os
    from pathlib import Path
    from cloudgpu.remote.utils import SEALED_MARKER
    os.makedirs(venv, exist_ok=True)
    for root, _dirs, _files in os.walk(venv):
        os.chmod(root, 0o755)
    Path(venv, SEALED_MARKER).write_text("")
    os.chmod(os.path.join(venv, SEALED_MARKER), 0o644)
    write_test_pip_guard(venv)


def write_test_pip_guard(venv):
    """Put the pip guard and its .pth (4.4 part 3) in each site-packages of a fixture venv, 0644,
    as seal_venv does; a venv without them isn't sealed."""
    import glob
    import os
    from pathlib import Path
    from cloudgpu.remote.utils import PIP_GUARD_MODULE, PIP_GUARD_PTH
    for site in glob.glob(os.path.join(str(venv), "lib", "python*", "site-packages")):
        for name, text in ((PIP_GUARD_MODULE, "# test pip guard\n"),
                           (PIP_GUARD_PTH, "import _cloudgpu_pip_guard\n")):
            Path(site, name).write_text(text)
            os.chmod(os.path.join(site, name), 0o644)


@pytest.fixture
def seal_venv_fixture():
    """The seal_test_venv helper, for tests that take it as a fixture."""
    return seal_test_venv
