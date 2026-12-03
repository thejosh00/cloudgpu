"""Plan item 4.3 (part 1): per-architecture package locks, installed by a fresh venv or a rebuild.

The filesystem is a temp dir and the repo's locks dir is a temp dir too; the architecture is
mocked (platform.machine). Every pip step is stubbed at app_step (the installer's own, utils'
and service's), so each pip command is recorded with the user it would run as: app_step runs
as cloudgpu-app. Nothing runs pip, sudo, git or the network.
"""

from __future__ import annotations

import os
import stat
import subprocess
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import pytest

from cloudgpu.remote import locks
from cloudgpu.remote.apps.aitoolkit import AIToolkitInstaller
from cloudgpu.remote.apps.comfyui import ComfyUIInstaller
from cloudgpu.remote.pins import get_pin
from cloudgpu.remote.state import State

INDEX = "https://download.pytorch.org/whl/cu124"
MACHINES = {"arm64": "aarch64", "x64": "x86_64"}
APPS = {
    "comfyui": (ComfyUIInstaller, "cloudgpu.remote.apps.comfyui", ("comfyui", "comfyui-manager")),
    "ai-toolkit": (AIToolkitInstaller, "cloudgpu.remote.apps.aitoolkit", ("ai-toolkit",)),
}
LOCKED = ["torch==2.5.1+cu124", "torchvision==0.20.1+cu124", "torchaudio==2.5.1+cu124",
          "numpy==1.26.4", "pillow==10.4.0"]
FREEZE = "torch==2.9.0+cu124\ntorchvision==0.24.0+cu124\ntorchaudio==2.9.0+cu124\nnumpy==2.1.0\n"


def current_pins(app: str) -> dict[str, str]:
    return {name: get_pin(name).commit for name in APPS[app][2]}


def lock_text(pins: dict[str, str], arch: str, lines: list[str]) -> str:
    head = " ".join(f"{k}={v}" for k, v in sorted(pins.items()))
    return f"# cloudgpu-lock pins: {head}\n# arch: {arch}\n" + "".join(l + "\n" for l in lines)


class Box:
    """Both installers on a temp filesystem with every host step stubbed; ``steps`` is every
    command run as cloudgpu-app, ``reqs`` every ``-r`` requirements file installed."""

    def __init__(self, tmp_path, monkeypatch):
        self.persistent = str(tmp_path / "fs")
        os.makedirs(self.persistent)
        self.state = State(self.persistent)
        self.repo_locks = str(tmp_path / "repo-locks")
        monkeypatch.setattr(locks, "REPO_LOCKS_DIR", self.repo_locks)
        self.steps: list[list[str]] = []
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
        if cmd[:2] == ["git", "clone"]:
            self.make_app_dir(cmd[3])
        if "install" in cmd and "-r" in cmd and self.fail_lock_install:
            raise subprocess.CalledProcessError(1, cmd)
        out = FREEZE if "freeze" in cmd else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    def pip_cmds(self):
        return [c for c in self.steps if c and c[0].endswith("/bin/pip")]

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
            s.enter_context(patch("cloudgpu.remote.utils.torch_index_url", return_value=INDEX))
            s.enter_context(patch(f"{module}.clone_repo",
                                  side_effect=lambda repo, dest, run: self.make_app_dir(dest)))

            def run_cmd(cmd, *a, **kw):
                if cmd[:3] == ["python3", "-m", "venv"]:
                    os.makedirs(os.path.join(cmd[3], "bin"), exist_ok=True)
                return MagicMock(returncode=0, stdout="")

            s.enter_context(patch(f"{module}.run", side_effect=run_cmd))
            for where in (module, "cloudgpu.remote.utils", "cloudgpu.remote.service"):
                s.enter_context(patch(f"{where}.app_step", side_effect=self.step))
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
    return [c for c in box.pip_cmds() if c[1:3] == ["install", "-r"]]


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
    box.steps.clear()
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


# (f) every pip step runs as cloudgpu-app; a failed locked install fails with the lock's path

@pytest.mark.parametrize("app", list(APPS))
@pytest.mark.parametrize("with_lock", [True, False])
def test_f_every_pip_step_runs_through_app_step(box, app, with_lock):
    if with_lock:
        box.repo_lock("arm64", app, current_pins(app), LOCKED)
    pips = []
    with patch("subprocess.run", side_effect=lambda cmd, *a, **k: pips.append(cmd)):
        box.run(app, "install")
    assert box.pip_cmds()
    assert not [c for c in pips if c and str(c[0]).endswith("pip")]  # none outside app_step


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


# (g) an existing venv (quick up, per-arch migration) is never reinstalled from a lock

@pytest.mark.parametrize("app", list(APPS))
@pytest.mark.parametrize("method", ["install", "recover"])
def test_g_an_existing_venv_installs_nothing_from_a_lock_and_records_nothing(box, app, method):
    lock = box.repo_lock("arm64", app, current_pins(app), LOCKED)
    box.make_app_dir(box.app_dir(app))
    os.makedirs(os.path.join(box.venv(app), "bin"))
    with open(os.path.join(box.venv(app), ".cloudgpu-app-shared"), "w"):
        pass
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


def test_g_a_flat_venv_migrated_into_its_arch_slot_is_not_reinstalled_from_a_lock(box):
    """4.1's migration moves an existing venv; moving it must not trigger a locked install."""
    from tests.test_per_arch_venvs_4_1 import make_venv
    app = "comfyui"
    lock = box.repo_lock("arm64", app, current_pins(app), LOCKED)
    box.make_app_dir(box.app_dir(app))
    flat = os.path.join(box.persistent, "venvs", app)
    make_venv(flat, "arm64")
    box.state.set_app(app, {"status": "installed", "app_dir": box.app_dir(app), "venv_dir": flat})

    box.run(app, "recover")

    assert os.path.isdir(box.venv(app))
    assert not any(lock in c for c in box.pip_cmds())
    assert not any("freeze" in c for c in box.pip_cmds())
