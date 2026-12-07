"""Plan item 4.1: each architecture keeps its own venvs (venvs/<arch>/<app>), and a flat venv
from before is moved in place under the architecture that built it, told from its own binaries.

The filesystem is a temp dir; the instance's architecture is mocked (platform.machine), and
the venv's binaries are fixture files with an aarch64 or x86-64 ELF header.

4.4: a flat venv is from before venvs were sealed, so once moved into its slot it is discarded
and rebuilt (sealed) on the architecture that uses it; a sealed venv is kept as before.
"""

from __future__ import annotations

import os
import shutil
import struct
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import pytest

from cloudgpu.remote.apps.aitoolkit import AIToolkitInstaller
from cloudgpu.remote.apps.comfyui import ComfyUIInstaller
from cloudgpu.remote.state import State
from cloudgpu.remote.utils import SEALED_MARKER, is_sealed
from tests.conftest import seal_test_venv

MACHINES = {"arm64": "aarch64", "x64": "x86_64"}
ELF_MACHINE = {"arm64": 183, "x64": 62}


def elf_bytes(arch: str) -> bytes:
    """A little-endian ELF64 header, enough for e_machine to be read."""
    ident = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9)
    return ident + struct.pack("<HH", 3, ELF_MACHINE[arch]) + bytes(44)


def make_venv(path: str, arch: str | None, *, shared: bool = True) -> None:
    """A venv whose compiled extension module was built for ``arch`` (None: no binaries).
    ``shared``: as an earlier version left it, shared with cloudgpu-app (marked)."""
    site = os.path.join(path, "lib", "python3.10", "site-packages", "torch")
    os.makedirs(site)
    os.makedirs(os.path.join(path, "bin"))
    os.symlink("/usr/bin/python3", os.path.join(path, "bin", "python"))  # the instance's own
    with open(os.path.join(path, "bin", "pip"), "w") as f:
        f.write(f"#!{path}/bin/python3\n")  # as venv writes it: by absolute path
    if arch is not None:
        with open(os.path.join(site, "_C.cpython-310.so"), "wb") as f:
            f.write(elf_bytes(arch))
    if shared:
        with open(os.path.join(path, ".cloudgpu-app-shared"), "w"):
            pass


APPS = {
    "comfyui": (ComfyUIInstaller, "cloudgpu.remote.apps.comfyui"),
    "ai-toolkit": (AIToolkitInstaller, "cloudgpu.remote.apps.aitoolkit"),
}


class Host:
    """Both installers on a temp filesystem, with every host-changing step mocked. Records the
    venvs created and the torch installs, which is what a rebuild costs."""

    def __init__(self, persistent: str):
        self.persistent = persistent
        self.state = State(persistent)
        self.created: list[str] = []
        self.torch: list[str] = []
        self.service_specs: list[dict] = []
        self.wiped: list[str] = []

    def installer(self, app: str):
        return APPS[app][0](self.state)

    def flat(self, app: str) -> str:
        return os.path.join(self.persistent, "venvs", app)

    def slot(self, arch: str, app: str) -> str:
        return os.path.join(self.persistent, "venvs", arch, app)

    def app_dir(self, app: str) -> str:
        return os.path.join(self.persistent, "apps", app)

    def make_app_dir(self, app: str) -> None:
        os.makedirs(self.app_dir(app), exist_ok=True)
        with open(os.path.join(self.app_dir(app), "main.py"), "w") as f:
            f.write("# main\n")

    def mocks(self, stack: ExitStack, app: str, arch: str) -> None:
        cls, module = APPS[app]
        stack.enter_context(patch("platform.machine",
                                  return_value=MACHINES[arch]))
        for name in ("prepare_venv_checks", "prepare_app_dir", "trust_repo_as_app",
                     "checkout_pin_as_app"):
            stack.enter_context(patch(f"{module}.{name}"))
        stack.enter_context(patch(f"{module}.git_version_as_app", return_value="abc1234"))
        stack.enter_context(patch(f"{module}.check_torch_cuda", return_value=True))
        stack.enter_context(patch(f"{module}.install_service",
                                  side_effect=lambda spec: self.service_specs.append(spec)))
        stack.enter_context(patch(f"{module}.clone_repo",
                                  side_effect=lambda repo, dest, run: self.make_app_dir(app)))

        def venv_run(cmd, *a, **kw):
            if cmd[:3] == ["python3", "-m", "venv"]:
                self.created.append(cmd[3])
                make_venv(cmd[3], arch, shared=False)
            elif cmd[:2] == ["sudo", "install"] and cmd[-1].endswith(SEALED_MARKER):
                seal_test_venv(os.path.dirname(cmd[-1]))  # seal_venv's last step: the marker
            return MagicMock(returncode=0, stdout="")

        def wipe(venv, **_):
            self.wiped.append(venv)
            shutil.rmtree(venv)

        stack.enter_context(patch(f"{module}.run", side_effect=venv_run))
        stack.enter_context(patch(f"{module}.wipe_venv", side_effect=wipe))
        stack.enter_context(patch(f"{module}.pip_install"))  # create_venv's pip upgrade
        stack.enter_context(patch.object(cls, "_ensure_torch",
                                         lambda inst: self.torch.append(inst.venv_dir)))
        stack.enter_context(patch.object(cls, "_install_requirements"))
        stack.enter_context(patch(f"{module}.record_lock"))  # 4.3: pip freeze as cloudgpu-app
        if app == "comfyui":
            stack.enter_context(patch(f"{module}.app_step"))
        else:
            for name in ("_ensure_node", "_build_ui", "_wipe_node_modules"):
                stack.enter_context(patch.object(cls, name))
            stack.enter_context(patch.object(cls, "_ui_built", return_value=True))

    def run(self, app: str, arch: str, method: str):
        with ExitStack() as stack:
            self.mocks(stack, app, arch)
            inst = self.installer(app)
            getattr(inst, method)()
            return inst

    def recorded_installed(self, app: str, arch: str) -> None:
        """A flat venv (built on ``arch``) and an installed app, as before 4.1."""
        self.make_app_dir(app)
        make_venv(self.flat(app), arch)
        record = {"status": "installed", "app_dir": self.app_dir(app),
                  "venv_dir": self.flat(app)}
        if app == "ai-toolkit":
            record["node_arch"] = arch
            os.makedirs(os.path.join(self.app_dir(app), "ui", "node_modules"), exist_ok=True)
        self.state.set_app(app, record)


@pytest.fixture
def host(tmp_persistent_dir):
    return Host(tmp_persistent_dir)


@pytest.mark.parametrize("app", list(APPS))
def test_a_fresh_install_on_arm64_builds_under_venvs_arm64_only(host, app):
    host.run(app, "arm64", "install")

    assert host.created == [host.slot("arm64", app)]
    assert os.path.isdir(host.slot("arm64", app))
    assert is_sealed(host.slot("arm64", app))  # 4.4
    assert not os.path.lexists(host.flat(app))
    assert host.state.get_app(app)["venv_dir"] == host.slot("arm64", app)


@pytest.mark.parametrize("app", list(APPS))
def test_b_flat_arm64_venv_moves_in_place_on_arm64_then_is_rebuilt_sealed(host, app):
    """Catches: the flat venv not moved to this architecture's slot (no link left at the old
    path); and (4.4) the moved venv, shared with cloudgpu-app by the version that built it, kept
    rather than rebuilt sealed, or rebuilt with no re-provision mark."""
    host.recorded_installed(app, "arm64")

    host.run(app, "arm64", "recover")

    # Moved, and the old path left as a link to the slot (4.1).
    assert os.readlink(host.flat(app)) == os.path.join("arm64", app)
    # 4.4: the moved venv was shared, so it is wiped where it landed and built anew, sealed.
    assert host.wiped == [host.slot("arm64", app)]
    assert host.created == [host.slot("arm64", app)]
    assert host.torch == [host.slot("arm64", app)]
    assert is_sealed(host.slot("arm64", app))
    assert not os.path.exists(os.path.join(host.slot("arm64", app), ".cloudgpu-app-shared"))
    record = host.state.get_app(app)
    assert record["reprovision"] is True
    assert record["venv_dir"] == host.slot("arm64", app)


@pytest.mark.parametrize("app", list(APPS))
def test_c_flat_arm64_venv_on_x64_goes_to_arm64_slot_and_x64_gets_a_new_one(host, app):
    host.recorded_installed(app, "arm64")
    inode = os.stat(host.flat(app)).st_ino

    host.run(app, "x64", "recover")

    assert os.path.islink(host.flat(app))
    assert os.stat(host.slot("arm64", app)).st_ino == inode  # moved, not used here: left as is
    assert host.wiped == []
    assert host.created == [host.slot("x64", app)]
    assert host.torch == [host.slot("x64", app)]
    record = host.state.get_app(app)
    assert record["reprovision"] is True
    assert record["venv_dir"] == host.slot("x64", app)


@pytest.mark.parametrize("app", list(APPS))
def test_d_back_on_arm64_with_both_venvs_rebuilds_nothing(host, app):
    """Catches: switching back to an architecture whose sealed venv is there rebuilding it.
    (4.4: the moved flat venv is rebuilt once, sealed, the first time arm64 uses it.)"""
    host.recorded_installed(app, "arm64")
    host.run(app, "arm64", "recover")
    host.run(app, "x64", "recover")
    assert is_sealed(host.slot("arm64", app)) and is_sealed(host.slot("x64", app))
    host.wiped.clear()
    host.created.clear()
    host.torch.clear()
    host.state.clear_reprovision(app)

    host.run(app, "arm64", "recover")

    assert host.created == [] and host.torch == [] and host.wiped == []
    assert not host.state.get_app(app).get("reprovision")
    assert os.path.isdir(host.slot("x64", app))  # the other architecture's is left
    assert host.state.get_app(app)["venv_dir"] == host.slot("arm64", app)


@pytest.mark.parametrize("app", list(APPS))
def test_e_a_move_killed_before_the_record_is_saved_is_finished_by_the_next_recover(host, app):
    host.recorded_installed(app, "arm64")
    cls = APPS[app][0]
    with patch.object(cls, "_create_launch_script", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            host.run(app, "arm64", "recover")
    assert os.path.isdir(host.slot("arm64", app))
    assert host.state.get_app(app)["venv_dir"] == host.flat(app)  # not saved yet
    assert is_sealed(host.slot("arm64", app))  # 4.4: rebuilt sealed before the kill
    host.created.clear()
    host.torch.clear()

    host.run(app, "arm64", "recover")

    assert host.created == [] and host.torch == []
    assert host.state.get_app(app)["venv_dir"] == host.slot("arm64", app)
    assert os.path.islink(host.flat(app))


@pytest.mark.parametrize("app", list(APPS))
def test_e_a_move_killed_before_the_link_is_made_is_finished_by_the_next_recover(host, app):
    host.recorded_installed(app, "arm64")
    with patch("cloudgpu.remote.arch._link_moved", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            host.run(app, "arm64", "recover")
    assert not os.path.lexists(host.flat(app)) and os.path.isdir(host.slot("arm64", app))

    assert host.created == []

    host.run(app, "arm64", "recover")

    assert os.readlink(host.flat(app)) == os.path.join("arm64", app)
    # 4.4: then the moved (shared) venv is rebuilt sealed in its slot, once.
    assert host.created == [host.slot("arm64", app)]
    assert is_sealed(host.slot("arm64", app))
    assert host.state.get_app(app)["venv_dir"] == host.slot("arm64", app)


@pytest.mark.parametrize("arch", ["arm64", "x64"])
def test_f_unit_symlink_pip_path_and_record_name_this_architectures_venv(host, arch,
                                                                        monkeypatch):
    for app in APPS:
        host.recorded_installed(app, "arm64")
        host.run(app, arch, "recover")
        venv = host.slot(arch, app)
        spec = host.service_specs[-1]
        # 4.4: the unit runs this architecture's venv but can't write it (sealed).
        assert venv not in spec["rw_paths"] and is_sealed(venv)
        assert host.state.get_app(app)["venv_dir"] == venv
        cls, module = APPS[app]
        with (patch("platform.machine", return_value=MACHINES[arch]),
              patch(f"{module}.torch_cuda_status", return_value=True),
              patch(f"{module}.service_active", return_value="active"),
              patch(f"{module}.git_version_as_app", return_value="abc1234")):
            assert host.installer(app).get_status()["venv_dir"] == venv
    launcher = os.path.join(host.persistent, "cloudgpu", "bin", "comfyui")
    with open(launcher) as f:
        assert os.path.join(host.slot(arch, "comfyui"), "bin", "python") in f.read()
    link = os.path.join(host.app_dir("ai-toolkit"), "venv")
    assert os.readlink(link) == host.slot(arch, "ai-toolkit")

    # comfylib installs custom-node requirements into this architecture's ComfyUI venv
    # (4.4: by the remote tool's frozen install, service.install_requirements_as_app).
    import types
    from cloudgpu.templates.comfyui import comfylib

    monkeypatch.setenv("CLOUDGPU_VENVS_DIR", os.path.join(host.persistent, "venvs"))
    comfy = os.path.join(host.persistent, "comfy")
    dest = os.path.join(comfy, "custom_nodes", "node")
    os.makedirs(dest)
    with open(os.path.join(dest, "requirements.txt"), "w") as f:
        f.write("x\n")
    calls = []
    monkeypatch.setattr(comfylib, "comfy_dir", lambda: comfylib.Path(comfy))
    monkeypatch.setattr(comfylib, "_run_as_app", lambda step, cmd: calls.append(cmd))
    monkeypatch.setattr("platform.machine", lambda: MACHINES[arch])
    # A flat ComfyUI pip too, so the old path would be taken if it were still named.
    for path in (os.path.join(host.persistent, "venvs", "comfyui", "bin"),):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "pip"), "w") as f:
            f.write("#!/bin/sh\n")
    remote = os.path.join(host.persistent, "cloudgpu", "remote")
    os.makedirs(remote, exist_ok=True)
    with open(os.path.join(remote, "locks.py"), "w"):
        pass
    monkeypatch.setenv("CLOUDGPU_RUN_AS_APP", os.path.join(remote, "run_as_app.py"))
    monkeypatch.setattr(comfylib, "_lock_constraints", lambda a: (None, None))
    installs = []
    fake_service = types.SimpleNamespace(
        install_requirements_as_app=lambda venv, req, **kw: installs.append(venv))
    monkeypatch.setattr(comfylib, "_load_remote", lambda remote, name: fake_service)
    comfylib.custom_node("https://example.invalid/node.git")
    assert installs == [host.slot(arch, "comfyui")]
    assert not [c for c in calls if c[0].endswith("/pip")], calls  # no pip as cloudgpu-app


@pytest.mark.parametrize("app", list(APPS))
def test_g_an_undeterminable_flat_venv_is_reported_and_left(host, app, capsys):
    host.recorded_installed(app, "arm64")
    os.remove(os.path.join(host.flat(app), "lib", "python3.10", "site-packages", "torch",
                           "_C.cpython-310.so"))

    host.run(app, "arm64", "recover")

    assert os.path.isdir(host.flat(app))  # left where it was
    assert os.path.isfile(os.path.join(host.flat(app), ".cloudgpu-app-shared"))  # not moved
    assert host.created == [host.slot("arm64", app)]  # this architecture's built anew
    out = capsys.readouterr()
    assert "Can't tell which architecture built" in out.out + out.err
    assert host.flat(app) in out.out + out.err
