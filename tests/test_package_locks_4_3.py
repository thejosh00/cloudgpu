"""Plan item 4.3 (part 1): per-architecture package locks, installed by a fresh venv or a rebuild.

The filesystem is a temp dir and the repo's locks dir is a temp dir too; the architecture is
mocked (platform.machine). Every pip step is stubbed and recorded with the user it would run
as (plan item 4.4): app_step (the installer's own, service's, and frozen.resolve_as_app's) runs
as cloudgpu-app, which only resolves (``--dry-run --report``) and freezes; utils.run, through
utils.pip_install, runs as the installer, which installs into the sealed venv only a lock or a
frozen ``name==version`` list. The venv is sealed by the installer's own (stubbed) sudo steps.
Nothing runs pip, sudo, git or the network.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import pytest

from cloudgpu.remote import frozen, locks
from cloudgpu.remote.apps.aitoolkit import AIToolkitInstaller
from cloudgpu.remote.apps.comfyui import ComfyUIInstaller
from cloudgpu.remote.pins import get_pin
from cloudgpu.remote.state import State
from cloudgpu.remote.utils import SEALED_MARKER
from tests.conftest import seal_test_venv

INDEX = "https://download.pytorch.org/whl/cu124"
MACHINES = {"arm64": "aarch64", "x64": "x86_64"}
APPS = {
    "comfyui": (ComfyUIInstaller, "cloudgpu.remote.apps.comfyui", ("comfyui", "comfyui-manager")),
    "ai-toolkit": (AIToolkitInstaller, "cloudgpu.remote.apps.aitoolkit", ("ai-toolkit",)),
}
LOCKED = ["torch==2.5.1+cu124", "torchvision==0.20.1+cu124", "torchaudio==2.5.1+cu124",
          "numpy==1.26.4", "pillow==10.4.0"]
FREEZE = "torch==2.9.0+cu124\ntorchvision==0.24.0+cu124\ntorchaudio==2.9.0+cu124\nnumpy==2.1.0\n"
# What cloudgpu-app's dry run says an app's requirements.txt would install (newer than any lock).
REPORT = json.dumps({"version": "1", "install": [
    {"metadata": {"name": "numpy", "version": "2.1.0"},
     "download_info": {"url": "https://files.pythonhosted.org/numpy-2.1.0.whl"}}]})


def current_pins(app: str) -> dict[str, str]:
    return {name: get_pin(name).commit for name in APPS[app][2]}


def lock_text(pins: dict[str, str], arch: str, lines: list[str]) -> str:
    head = " ".join(f"{k}={v}" for k, v in sorted(pins.items()))
    return f"# cloudgpu-lock pins: {head}\n# arch: {arch}\n" + "".join(l + "\n" for l in lines)


class Box:
    """Both installers on a temp filesystem with every host step stubbed; ``steps`` is every
    command run as cloudgpu-app, ``installer`` every command run as the installer (ubuntu)
    through utils.run, and ``frozen`` the name==version lines of each frozen list installed."""

    def __init__(self, tmp_path, monkeypatch):
        self.persistent = str(tmp_path / "fs")
        os.makedirs(self.persistent)
        self.state = State(self.persistent)
        self.repo_locks = str(tmp_path / "repo-locks")
        monkeypatch.setattr(locks, "REPO_LOCKS_DIR", self.repo_locks)
        self.steps: list[list[str]] = []
        self.installer: list[list[str]] = []
        self.order: list[list[str]] = []  # both, in the order they ran
        self.frozen: list[list[str]] = []
        self.fail_lock_install = False
        self.cuda = True

    def app_dir(self, app):
        return os.path.join(self.persistent, "apps", app)

    def venv(self, app, arch="arm64"):
        return os.path.join(self.persistent, "venvs", arch, app)

    def repo_lock(self, arch, app, pins, lines):
        path = os.path.join(self.repo_locks, arch, f"{app}.txt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(lock_text(pins, arch, lines))
        return path

    def recorded(self, arch, app):
        return os.path.join(self.state.cloudgpu_dir, "locks", arch, f"{app}.txt")

    def make_app_dir(self, path):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "requirements.txt"), "w") as f:
            f.write("torch>=2.9\nnumpy>=2\n")  # would resolve newer than any lock here

    def step(self, cmd, **kw):
        self.steps.append(list(cmd))
        self.order.append(list(cmd))
        if cmd[:2] == ["git", "clone"]:
            self.make_app_dir(cmd[3])
        out = FREEZE if "freeze" in cmd else REPORT if "--dry-run" in cmd else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    def installer_run(self, cmd, *a, **kw):
        """utils.run: pip_install's pip, as the installer, into the sealed venv."""
        self.installer.append(list(cmd))
        self.order.append(list(cmd))
        if "-r" in cmd:
            req = cmd[cmd.index("-r") + 1]
            if os.path.basename(req).startswith("cloudgpu-frozen."):
                with open(req) as f:
                    self.frozen.append(f.read().splitlines())
            if self.fail_lock_install:
                raise subprocess.CalledProcessError(1, cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def app_pips(self):
        return [c for c in self.steps if c and c[0].endswith("/bin/pip")]

    def installer_pips(self):
        return [c for c in self.installer if c and c[0].endswith("/bin/pip")]

    def pip_cmds(self):
        """Every pip command, as cloudgpu-app or as the installer, in the order they ran."""
        return [c for c in self.order if c and c[0].endswith("/bin/pip")]

    def clear(self):
        for log in (self.steps, self.installer, self.order, self.frozen):
            log.clear()

    def run(self, app, method, arch="arm64", **kwargs):
        cls, module, _ = APPS[app]
        with ExitStack() as s:
            s.enter_context(patch("platform.machine", return_value=MACHINES[arch]))
            for name in ("prepare_venv_checks", "prepare_app_dir", "trust_repo_as_app",
                         "checkout_pin_as_app", "install_service"):
                s.enter_context(patch(f"{module}.{name}"))
            s.enter_context(patch(f"{module}.git_version_as_app", return_value="abc1234"))
            s.enter_context(patch(f"{module}.check_torch_cuda", side_effect=lambda v: self.cuda))
            s.enter_context(patch(f"{module}.torch_index_url", return_value=INDEX))
            for where in ("cloudgpu.remote.utils", "cloudgpu.remote.service"):
                s.enter_context(patch(f"{where}.torch_index_url", return_value=INDEX))
            s.enter_context(patch(f"{module}.clone_repo",
                                  side_effect=lambda repo, dest, run: self.make_app_dir(dest)))

            def run_cmd(cmd, *a, **kw):
                if cmd[:3] == ["python3", "-m", "venv"]:
                    os.makedirs(os.path.join(cmd[3], "bin"), exist_ok=True)
                if cmd[:2] == ["sudo", "install"] and cmd[-1].endswith(SEALED_MARKER):
                    seal_test_venv(os.path.dirname(cmd[-1]))  # service.seal_venv's last step
                return MagicMock(returncode=0, stdout="")

            s.enter_context(patch(f"{module}.run", side_effect=run_cmd))
            s.enter_context(patch("cloudgpu.remote.utils.run", side_effect=self.installer_run))
            for where in (module, "cloudgpu.remote.utils", "cloudgpu.remote.service"):
                s.enter_context(patch(f"{where}.app_step", side_effect=self.step))
            real_resolve = frozen.resolve_as_app
            s.enter_context(patch(
                "cloudgpu.remote.service.resolve_as_app",
                side_effect=lambda *a, **k: real_resolve(*a, **{**k, "step": self.step})))
            if app == "ai-toolkit":
                s.enter_context(patch(f"{module}.run_venv_check", return_value=True))
                for name in ("_ensure_node", "_build_ui", "_wipe_node_modules"):
                    s.enter_context(patch.object(cls, name))
                s.enter_context(patch.object(cls, "_ui_built", return_value=True))
            inst = cls(self.state)
            getattr(inst, method)(**kwargs)
            return inst


@pytest.fixture
def box(tmp_path, monkeypatch):
    return Box(tmp_path, monkeypatch)


def locked_install_cmd(box, app, lock, arch="arm64"):
    return [os.path.join(box.venv(app, arch), "bin", "pip"), "install",
            "--no-deps", "-r", lock, "--extra-index-url", INDEX]


def r_installs(box):
    """The requirements installs: each app requirements.txt resolved as cloudgpu-app (dry run),
    and each frozen list from one installed by the installer."""
    return ([c for c in box.app_pips() if c[1:3] == ["install", "--dry-run"] and "-r" in c]
            + [c for c in box.installer_pips() if "-r" in c
               and os.path.basename(c[c.index("-r") + 1]).startswith("cloudgpu-frozen.")])


# (a) a lock for this architecture and the current pins is what a fresh venv gets

@pytest.mark.parametrize("app", list(APPS))
def test_a_fresh_install_installs_exactly_the_lock_with_the_torch_trio(box, app):
    lines = LOCKED + (["torchcodec==0.1.0+cu124"] if app == "ai-toolkit" else [])
    lock = box.repo_lock("arm64", app, current_pins(app), lines)

    box.run(app, "install")

    pips = box.pip_cmds()
    assert locked_install_cmd(box, app, lock) in pips
    # The lock replaces the torch install and the -r installs, which would resolve newer.
    assert r_installs(box) == []
    assert not any("torchvision" in c and "--no-deps" in c and "-r" not in c for c in pips)
    assert not any("torchcodec" in c for c in pips)  # it's in the lock
    assert not any("freeze" in c for c in pips)
    assert not os.path.exists(box.recorded("arm64", app))
    with open(lock) as f:
        body = f.read()
    for pkg in ("torch==", "torchvision==", "torchaudio=="):
        assert pkg in body


@pytest.mark.parametrize("app", list(APPS))
def test_a_a_rebuild_installs_the_lock_too(box, app):
    lock = box.repo_lock("arm64", app, current_pins(app), LOCKED + ["torchcodec==0.1"])
    box.make_app_dir(box.app_dir(app))
    kwargs = {"wipe": False, "timeout": 600} if app == "comfyui" else {"wipe": False}
    with patch("cloudgpu.remote.apps.comfyui.wipe_venv"), \
            patch("cloudgpu.remote.apps.aitoolkit.wipe_venv"):
        box.run(app, "_rebuild_venv", **kwargs)
    assert locked_install_cmd(box, app, lock) in box.pip_cmds()
    assert r_installs(box) == []


def test_a_ai_toolkit_lock_without_torchcodec_still_installs_it_from_the_torch_index(box):
    lock = box.repo_lock("arm64", "ai-toolkit", current_pins("ai-toolkit"), LOCKED)
    box.run("ai-toolkit", "install")
    pips = box.pip_cmds()
    assert locked_install_cmd(box, "ai-toolkit", lock) in pips
    assert [box.venv("ai-toolkit") + "/bin/pip", "install", "--no-deps", "torchcodec",
            "--index-url", INDEX] in pips


def test_a_the_recorded_lock_is_used_when_the_repo_has_none(box):
    pins = current_pins("comfyui")
    path = box.recorded("arm64", "comfyui")
    os.makedirs(os.path.dirname(path))
    with open(path, "w") as f:
        f.write(lock_text(pins, "arm64", LOCKED))
    box.run("comfyui", "install")
    assert locked_install_cmd(box, "comfyui", path) in box.pip_cmds()
    assert r_installs(box) == []


# (b) no lock: installs as today, then records one from pip freeze

@pytest.mark.parametrize("app", list(APPS))
def test_b_without_a_lock_it_installs_as_today_then_records_one(box, app):
    box.run(app, "install")

    venv_pip = os.path.join(box.venv(app), "bin", "pip")
    pips = box.pip_cmds()
    assert [venv_pip, "install", "--no-deps", "torchvision", "torchaudio"] in pips  # ensure_torch
    assert r_installs(box), "the requirements are installed as today"
    freezes = [c for c in pips if "freeze" in c]
    assert freezes == [[venv_pip, "freeze", "--exclude-editable"]]
    assert pips.index(freezes[0]) == len(pips) - 1 or app == "ai-toolkit"  # after every install

    path = box.recorded("arm64", app)
    with open(path) as f:
        text = f.read()
    assert text == lock_text(current_pins(app), "arm64", FREEZE.splitlines())
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o644
    assert stat.S_IMODE(os.stat(os.path.dirname(path)).st_mode) == 0o755
    assert not os.path.exists(box.recorded("x64", app))
    assert [n for n in os.listdir(os.path.dirname(path))] == [f"{app}.txt"]  # no temp left


def test_b_the_next_fresh_venv_on_that_architecture_installs_the_recorded_lock(box):
    box.run("comfyui", "install")
    box.clear()
    with patch("cloudgpu.remote.apps.comfyui.wipe_venv"):
        box.run("comfyui", "_rebuild_venv", wipe=True, timeout=600)
    assert locked_install_cmd(box, "comfyui", box.recorded("arm64", "comfyui")) in box.pip_cmds()
    assert r_installs(box) == []


# (c) a lock for the other architecture is never used

@pytest.mark.parametrize("app", list(APPS))
def test_c_a_lock_for_the_other_architecture_is_never_read(box, app):
    other = box.repo_lock("x64", app, current_pins(app), LOCKED)
    seen = []
    real = locks.lock_pins
    with patch.object(locks, "lock_pins", side_effect=lambda p: seen.append(p) or real(p)):
        box.run(app, "install", arch="arm64")
    assert other not in seen
    assert not any(other in c for c in box.pip_cmds())
    assert r_installs(box)
    assert os.path.exists(box.recorded("arm64", app))
    assert not os.path.exists(box.recorded("x64", app))


# (d) a lock for other pins is never installed: warned, unlocked install, new lock recorded

@pytest.mark.parametrize("app", list(APPS))
def test_d_a_stale_lock_is_not_installed_and_a_new_one_is_recorded(box, app, capsys):
    stale = {k: "0" * 40 for k in current_pins(app)}
    lock = box.repo_lock("arm64", app, stale, LOCKED)

    box.run(app, "install")

    assert not any(lock in c for c in box.pip_cmds())
    assert r_installs(box)
    err = capsys.readouterr().err
    assert lock in err and f"{APPS[app][2][0]}={'0' * 40}" in err
    assert f"pins are now" in err and "cloudgpu lock pull" in err
    with open(box.recorded("arm64", app)) as f:
        assert f.read() == lock_text(current_pins(app), "arm64", FREEZE.splitlines())
    with open(lock) as f:  # the repo lock is left alone
        assert f.read() == lock_text(stale, "arm64", LOCKED)


def test_d_a_stale_recorded_lock_is_replaced_by_the_new_one(box):
    path = box.recorded("arm64", "ai-toolkit")
    os.makedirs(os.path.dirname(path))
    with open(path, "w") as f:
        f.write(lock_text({"ai-toolkit": "1" * 40}, "arm64", LOCKED))
    box.run("ai-toolkit", "install")
    assert not any(path in c for c in box.pip_cmds())
    with open(path) as f:
        assert f.read() == lock_text(current_pins("ai-toolkit"), "arm64", FREEZE.splitlines())


# (f) pip as cloudgpu-app only resolves and freezes; pip as the installer only installs a lock or
# a frozen list into the sealed venv; a failed locked install fails with the lock's path

@pytest.mark.parametrize("app", list(APPS))
@pytest.mark.parametrize("with_lock", [True, False])
def test_f_every_pip_step_runs_as_app_or_as_the_installer_from_safe_input(box, app, with_lock):
    """Catches (4.4): pip run straight from subprocess (bypassing both app_step and
    utils.pip_install's seal and input checks), an app's requirements.txt handed to the
    installer's pip, or cloudgpu-app's pip installing into the venv."""
    if with_lock:
        box.repo_lock("arm64", app, current_pins(app), LOCKED)
    pips = []
    with patch("subprocess.run", side_effect=lambda cmd, *a, **k: pips.append(cmd)
               or subprocess.CompletedProcess(cmd, 1, "", "")):
        box.run(app, "install")
    assert box.pip_cmds()
    assert not [c for c in pips if c and str(c[0]).endswith("pip")]  # none outside the two
    for cmd in box.app_pips():  # cloudgpu-app: a dry run or a freeze, never an install
        assert "--dry-run" in cmd or cmd[1] == "freeze", cmd
    assert box.installer_pips()
    for cmd in box.installer_pips():  # the installer: installs, nothing from apps/
        assert cmd[1] == "install", cmd
        assert not any(box.app_dir(app) in arg or "requirements.txt" in arg for arg in cmd), cmd
    if not with_lock:
        # each requirements file's dry-run report, frozen (comfyui: its own and the manager's)
        assert box.frozen and all(f == ["numpy==2.1.0"] for f in box.frozen), box.frozen


@pytest.mark.parametrize("app", list(APPS))
def test_f_a_failed_locked_install_raises_naming_the_lock(box, app):
    lock = box.repo_lock("arm64", app, current_pins(app), LOCKED)
    box.fail_lock_install = True
    with pytest.raises(RuntimeError, match=lock.replace("+", r"\+")):
        box.run(app, "install")
    assert not os.path.exists(box.recorded("arm64", app))


def test_f_a_lock_whose_torch_has_no_cuda_fails_the_install(box):
    lock = box.repo_lock("arm64", "comfyui", current_pins("comfyui"), LOCKED)
    box.cuda = False
    with pytest.raises(RuntimeError, match="CUDA") as e:
        box.run("comfyui", "install")
    assert lock in str(e.value)


# (g) an existing (sealed) venv (quick up) is never reinstalled from a lock; a flat venv from
# before 4.1 is unsealed, so it is rebuilt (4.4), and the rebuild gets the lock

@pytest.mark.parametrize("app", list(APPS))
@pytest.mark.parametrize("method", ["install", "recover"])
def test_g_an_existing_venv_installs_nothing_from_a_lock_and_records_nothing(box, app, method):
    lock = box.repo_lock("arm64", app, current_pins(app), LOCKED)
    box.make_app_dir(box.app_dir(app))
    os.makedirs(os.path.join(box.venv(app), "bin"))
    seal_test_venv(box.venv(app))  # one 4.4 built and sealed
    record = {"status": "installed", "app_dir": box.app_dir(app), "venv_dir": box.venv(app)}
    if app == "ai-toolkit":
        record["node_arch"] = "arm64"
    box.state.set_app(app, record)

    with patch("cloudgpu.remote.apps.comfyui.wipe_venv") as wipe_c, \
            patch("cloudgpu.remote.apps.aitoolkit.wipe_venv") as wipe_a:
        box.run(app, method)

    assert not wipe_c.called and not wipe_a.called
    assert not any(lock in c for c in box.pip_cmds())
    assert not any("freeze" in c for c in box.pip_cmds())
    assert not os.path.exists(box.recorded("arm64", app))


def test_g_a_flat_venv_migrated_into_its_arch_slot_is_rebuilt_from_the_lock(box):
    """4.1's migration moves an existing venv into its arch slot. Before 4.4 that venv was shared
    with cloudgpu-app, so it isn't sealed: it is wiped and rebuilt (not kept and not sealed in
    place), and the rebuilt venv, being fresh, gets the lock. Catches: a moved legacy venv kept
    as is, or the rebuild resolving the requirements anew when a lock is in effect."""
    from tests.test_per_arch_venvs_4_1 import make_venv
    app = "comfyui"
    lock = box.repo_lock("arm64", app, current_pins(app), LOCKED)
    box.make_app_dir(box.app_dir(app))
    flat = os.path.join(box.persistent, "venvs", app)
    make_venv(flat, "arm64")
    box.state.set_app(app, {"status": "installed", "app_dir": box.app_dir(app), "venv_dir": flat})

    import shutil
    with patch("cloudgpu.remote.apps.comfyui.wipe_venv", side_effect=lambda venv, **_: shutil.rmtree(venv)) as wipe:
        box.run(app, "recover")

    assert os.path.islink(flat)  # moved (4.1), the old path left as a link
    assert box.state.get_app(app).get("reprovision")  # what profiles put in it is gone
    wipe.assert_called_once_with(box.venv(app), unit=app)  # the migrated venv, in its arch slot
    assert os.path.isfile(os.path.join(box.venv(app), SEALED_MARKER))
    assert locked_install_cmd(box, app, lock) in box.pip_cmds()
    assert r_installs(box) == []
    assert not any("freeze" in c for c in box.pip_cmds())
