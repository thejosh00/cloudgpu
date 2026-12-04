"""No pip step runs cloudgpu-app's files as ubuntu during install or a venv rebuild (plan item
0.1-fix, reworked by 4.4).

The venv's `bin/pip` is a script run by the venv's Python, which loads every `.pth` file in
site-packages. 0.1-fix ran every pip step as cloudgpu-app in a venv shared with it; 4.4 seals the
venv instead (installer-owned, read-only to cloudgpu-app), so pip runs as the installer, only ever
in a sealed venv, and cloudgpu-app's pip only *resolves* an app's requirements (`--dry-run
--report`), which the installer then installs frozen, `--no-deps`.

The two ways a command can run are faked in-process and recorded: `utils.run` (as the caller,
ubuntu on an instance) and `app_step` / `run_stoppable` (as cloudgpu-app). Nothing real runs:
no sudo, pip, git or venv creation, and any command that isn't faked fails the test.
"""

from __future__ import annotations

import importlib
import os
import pwd
import shutil
import subprocess
from contextlib import ExitStack
from unittest.mock import patch

import pytest

from cloudgpu.remote.apps.aitoolkit import AIToolkitInstaller
from cloudgpu.remote import frozen
from cloudgpu.remote.apps.comfyui import ComfyUIInstaller
from cloudgpu.remote.run_as_app import APP_USER, CouldNotRun
from cloudgpu.remote.state import State
from cloudgpu.remote.utils import SEALED_MARKER, UnsafePipInput
from tests.conftest import seal_test_venv

# Every module that looks up a runner by name.
MODULES = ["cloudgpu.remote.utils", "cloudgpu.remote.service",
           "cloudgpu.remote.apps.comfyui", "cloudgpu.remote.apps.aitoolkit"]
INDEX = "https://download.pytorch.org/whl/cu124"
CALLER, APP = "caller", APP_USER
# What cloudgpu-app's dry-run resolve reports: one package from an index.
REPORT = ('{"version": "1", "install": [{"metadata": {"name": "pyyaml", "version": "6.0"}, '
          '"download_info": {"url": "https://files.pythonhosted.org/pyyaml-6.0.whl"}}]}')


def _no_real_commands(*args, **kwargs):
    raise AssertionError(f"a real command was about to run: {args[0] if args else kwargs}")


def make_venv(venv_dir: str) -> None:
    """What `python3 -m venv` leaves, as far as the installers look: bin/pip and bin/python3."""
    os.makedirs(os.path.join(venv_dir, "bin"), exist_ok=True)
    for name in ("pip", "python3"):
        with open(os.path.join(venv_dir, "bin", name), "w") as f:
            f.write("# never run\n")


class Host:
    """The faked host. ``commands`` is every command in order, as (who ran it, argv)."""

    def __init__(self, installer, torch_answers: list[bool], refuse: str | None = None):
        self.installer = installer
        self.venv = installer.venv_dir
        self.answers = list(torch_answers)
        self.refuse = refuse  # an argument: the venv step naming it can't run as cloudgpu-app
        self.seals = True  # False: seal_venv's commands do nothing, as if the seal never happened
        self.commands: list[tuple[str, list[str]]] = []

    # -- as the caller (utils.run) --
    def run(self, cmd, **kwargs):
        self.commands.append((CALLER, list(cmd)))
        if cmd[:3] == ["python3", "-m", "venv"]:
            make_venv(cmd[3])
        elif cmd[:3] == ["sudo", "rm", "-rf"]:
            shutil.rmtree(cmd[3], ignore_errors=True)
        elif self.seals and cmd[:2] == ["sudo", "install"] \
                and cmd[-1] == os.path.join(self.venv, SEALED_MARKER):
            seal_test_venv(self.venv)  # seal_venv's last step: the marker
        return subprocess.CompletedProcess(cmd, 0, "", "")

    # -- as cloudgpu-app (run_as_app.app_step) --
    def app_step(self, cmd, **kwargs):
        if self.refuse and self._in_venv(cmd[0]) and self.refuse in cmd:
            raise CouldNotRun(f"couldn't run as '{APP_USER}': sudo: a password is required")
        self.commands.append((APP, list(cmd)))
        return subprocess.CompletedProcess(cmd, 0, REPORT if "--report" in cmd else "", "")

    def resolve_as_app(self, venv_dir, requirements, **kwargs):
        """The real frozen.resolve_as_app, with its step (bound at import) this fake app_step."""
        return REAL_RESOLVE(venv_dir, requirements, step=self.app_step, **kwargs)

    # -- as cloudgpu-app (the venv checks' `sudo -u cloudgpu-app -- <venv python> -c ...`) --
    def run_stoppable(self, argv, **kwargs):
        assert argv[:6] == ["sudo", "-n", "-H", "-u", APP_USER, "--"], argv
        self.commands.append((APP, list(argv[6:])))
        if "import torch" in argv[-1]:
            ok = self.answers.pop(0) if self.answers else True
        else:
            ok = True
        return subprocess.CompletedProcess(argv, 0 if ok else 1, "cloudgpu-venv-check-started\n", "")

    def _in_venv(self, arg: str) -> bool:
        return arg.startswith(self.venv + os.sep)

    def venv_commands(self) -> list[tuple[str, list[str]]]:
        """Every command whose program is a file in the venv (bin/pip, bin/python3, ...)."""
        return [(who, cmd) for who, cmd in self.commands if self._in_venv(cmd[0])]

    def pip_steps(self) -> list[str]:
        """Each `<venv>/bin/pip install ...` as "who: its arguments"."""
        pip = os.path.join(self.venv, "bin", "pip")
        return [f"{who}: {' '.join(cmd[2:])}" for who, cmd in self.commands if cmd[0] == pip]

    def app_writes_to_venv(self) -> list[list[str]]:
        """Venv programs cloudgpu-app ran other than the torch checks (python3 -c), a dry-run
        resolve and the lock's `pip freeze` (4.3; reads only): anything else could change the
        sealed venv."""
        python = os.path.join(self.venv, "bin", "python3")
        pip = os.path.join(self.venv, "bin", "pip")
        return [cmd for who, cmd in self.venv_commands() if who == APP
                and not (cmd[0] == python and cmd[1] == "-c")
                and not (cmd[0] == pip and "--dry-run" in cmd)
                and not (cmd[0] == pip and cmd[1] == "freeze")]

    def apps_requirements_given_to_caller(self) -> list[list[str]]:
        """The caller's venv pip commands naming a file under apps/ (an app's or node's
        requirements, cloudgpu-app-writable)."""
        apps = os.path.dirname(self.installer.app_dir)
        pip = os.path.join(self.venv, "bin", "pip")
        return [cmd for who, cmd in self.commands
                if who == CALLER and cmd[0] == pip and any(a.startswith(apps + os.sep) for a in cmd)]

    def stubs(self, stack: ExitStack) -> None:
        fakes = {"run": self.run, "app_step": self.app_step, "run_stoppable": self.run_stoppable,
                 "resolve_as_app": self.resolve_as_app,
                 "torch_index_url": lambda: INDEX,
                 # Starts a real service and waits for it to settle; not this item's concern.
                 "install_service": lambda spec: None,
                 # 4.2: the pin checkout is git in app_dir, not the venv; these app dirs are no repos.
                 "checkout_pin_as_app": lambda repo, pin: pin.commit}
        for module_name in MODULES:
            module = importlib.import_module(module_name)
            for name, fake in fakes.items():
                if hasattr(module, name):
                    stack.enter_context(patch.object(module, name, side_effect=fake))
        real_getpwnam = pwd.getpwnam
        stack.enter_context(patch.object(
            pwd, "getpwnam",
            lambda name: real_getpwnam(pwd.getpwuid(os.getuid()).pw_name if name == APP_USER else name)))
        # Node and the UI build have nothing to do with the venv, and download for real.
        for name in ("_ensure_node", "_build_ui"):
            if hasattr(self.installer, name):
                stack.enter_context(patch.object(type(self.installer), name, lambda self: None))
        stack.enter_context(patch.object(subprocess, "run", _no_real_commands))
        stack.enter_context(patch.object(subprocess, "Popen", _no_real_commands))


REAL_RESOLVE = frozen.resolve_as_app


def app_on_disk(tmp_path, cls, *, venv: bool):
    """An app on the filesystem from an earlier instance, with requirements files."""
    state = State(str(tmp_path / "nfs"))
    state._ensure_dirs()
    installer = cls(state)
    os.makedirs(installer.app_dir)
    with open(os.path.join(installer.app_dir, "requirements.txt"), "w") as f:
        f.write("pyyaml\n")
    if cls is ComfyUIInstaller:
        manager = os.path.join(installer.app_dir, "custom_nodes", "ComfyUI-Manager")
        os.makedirs(manager)
        with open(os.path.join(manager, "requirements.txt"), "w") as f:
            f.write("gitpython\n")
    else:
        os.makedirs(installer.ui_dir)
    if venv:
        make_venv(installer.venv_dir)
        seal_test_venv(installer.venv_dir)  # built by 4.4 (sealed); its torch may still be broken
    return installer


# path name -> (is there a venv to start with, the torch check's answers, the method to call).
# Each path's first torch check inside ensure_torch fails, so the CUDA torch install runs too.
PATHS = {
    "install": (False, [False, True], "install"),
    "rebuild-missing-venv": (False, [False, True], "recover"),
    "rebuild-broken-torch": (True, [False, False, True], "recover"),
}
APPS = {"comfyui": ComfyUIInstaller, "ai-toolkit": AIToolkitInstaller}
TORCH = f"--force-reinstall torch torchvision torchaudio --index-url {INDEX}"
VISION = "--no-deps torchvision torchaudio"
CODEC = f"--no-deps torchcodec --index-url {INDEX}"


def drive(tmp_path, app: str, path: str, *, refuse: str | None = None, seals: bool = True) -> Host:
    venv, answers, method = PATHS[path]
    installer = app_on_disk(tmp_path, APPS[app], venv=venv)
    host = Host(installer, answers, refuse)
    host.seals = seals
    with ExitStack() as stack:
        host.stubs(stack)
        host.exception = None
        try:
            getattr(installer, method)()
        except Exception as e:  # kept for the tests that expect one
            host.exception = e
    return host


every_path = pytest.mark.parametrize("path", list(PATHS))
every_app = pytest.mark.parametrize("app", list(APPS))


class TestEveryVenvCommandRunsAsApp:
    @every_app
    @every_path
    def test_no_venv_program_runs_as_the_caller(self, tmp_path, app, path):
        """Catches (4.4): a pip step run by cloudgpu-app that installs into the venv (it may only
        resolve, --dry-run), an app's requirements file handed to the installer's pip (only a
        frozen list may be), or a step (torchvision/torchaudio, CUDA torch, `--upgrade pip`,
        torchcodec) skipped."""
        host = drive(tmp_path, app, path)
        assert host.exception is None, host.exception
        assert host.app_writes_to_venv() == [], host.app_writes_to_venv()
        assert host.apps_requirements_given_to_caller() == [], host.apps_requirements_given_to_caller()
        steps = host.pip_steps()
        expected = [f"{CALLER}: --upgrade pip", f"{CALLER}: {TORCH}", f"{CALLER}: {VISION}"]
        if app == "ai-toolkit":
            expected.append(f"{CALLER}: {CODEC}")
        for step in expected:
            assert step in steps, f"missing '{step}' in:\n" + "\n".join(steps)
        resolves = [s for s in steps if s.startswith(f"{APP}: ") and "--dry-run" in s]
        installs = [s for s in steps if s.startswith(f"{CALLER}: --no-deps -r ")]
        assert resolves and len(installs) == len(resolves), steps
        assert all("cloudgpu-frozen." in s for s in installs), installs
        # The torch checks still run the venv's Python as cloudgpu-app, never as the caller.
        ran = host.venv_commands()
        assert any(who == APP and cmd[0].endswith("bin/python3") for who, cmd in ran), ran
        assert not any(who == CALLER and cmd[0].endswith("bin/python3") for who, cmd in ran), ran

    @every_app
    @every_path
    def test_the_venv_is_shared_before_each_pip_step(self, tmp_path, app, path):
        """Catches (4.4): pip run as the installer in a venv that isn't sealed yet (the `--upgrade
        pip` straight after `python3 -m venv`), or the venv ever shared with cloudgpu-app's group,
        which would let it plant a `.pth` the installer's pip then runs."""
        host = drive(tmp_path, app, path)
        assert host.exception is None, host.exception
        pip = os.path.join(host.venv, "bin", "pip")
        marker = os.path.join(host.venv, SEALED_MARKER)
        sealed, pips = os.path.lexists(marker) and path == "rebuild-broken-torch", 0
        for who, cmd in host.commands:
            assert not (cmd[:2] == ["sudo", "chgrp"] and host.venv in cmd), cmd
            if cmd[:3] == ["python3", "-m", "venv"]:
                sealed = False  # new files, not sealed yet
            elif cmd[:2] == ["sudo", "install"] and cmd[-1] == marker:
                sealed = True
            elif cmd[0] == pip and who == CALLER:
                pips += 1
                assert sealed, f"pip ran before the venv was sealed: {' '.join(cmd)}"
        assert pips >= 3


class TestNoFallbackToTheCaller:
    @every_app
    def test_install_fails_when_a_pip_step_cannot_run_as_app(self, tmp_path, app):
        """Catches: requirements that cloudgpu-app's pip can't resolve (it can't run as
        cloudgpu-app) being read by the installer's pip instead, or the install carrying on as
        if it were fine."""
        host = drive(tmp_path, app, "install", refuse="--dry-run")
        assert isinstance(host.exception, CouldNotRun), host.exception
        assert not any(s.startswith(f"{CALLER}: --no-deps -r ") for s in host.pip_steps())
        assert host.apps_requirements_given_to_caller() == []
        assert (host.installer.state.get_app(host.installer.name) or {}).get("status") != "installed"

    @every_app
    def test_pip_never_runs_in_a_venv_that_isnt_sealed(self, tmp_path, app):
        """Catches: the installer's pip run in a venv whose seal didn't happen (so cloudgpu-app
        might have written to it), instead of the install failing before pip starts."""
        host = drive(tmp_path, app, "install", seals=False)
        assert isinstance(host.exception, UnsafePipInput), host.exception
        assert [c for who, c in host.venv_commands() if who == CALLER] == []
        assert (host.installer.state.get_app(host.installer.name) or {}).get("status") != "installed"

    def test_torchcodec_that_fails_as_app_is_still_only_a_warning(self, tmp_path, capsys):
        """Catches: the UnsafePipInput/CouldNotRun rule swallowing torchcodec's own failure, so an
        ordinary missing wheel (aarch64) aborts an ai-toolkit install that image training doesn't
        need."""
        installer = app_on_disk(tmp_path, AIToolkitInstaller, venv=True)
        host = Host(installer, [])
        real = host.run

        def codec_fails(cmd, **kwargs):
            result = real(cmd, **kwargs)
            if "torchcodec" in cmd:
                raise subprocess.CalledProcessError(1, cmd)
            return result

        host.run = codec_fails
        with ExitStack() as stack:
            host.stubs(stack)
            installer._install_torchcodec()
        assert f"{CALLER}: {CODEC}" in host.pip_steps()
        assert "torchcodec install failed" in capsys.readouterr().err
