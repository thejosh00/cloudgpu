"""Plan item 4.4 (part 2): app venvs are sealed, ubuntu-owned and not writable by cloudgpu-app.

(a) seal: fresh venv, rebuild, the 4.1 migration and a venv an earlier version left shared
    read/write; the sealed marker can't be forged by cloudgpu-app (it must be the installer's own,
    in a venv only the installer can write, with modes checked), and an unsealed venv is rebuilt.
(b) every pip install into a venv runs as ubuntu (utils.run, never app_step) with only
    installer-owned inputs; an apps/ requirements file handed to it raises.
(c) venv checks and pip freeze for recording a lock still run as cloudgpu-app.
(d) requirements with no lock, and a custom node's, go resolve-as-app -> frozen -> ubuntu --no-deps.

No sudo, pip or network: run/app_step are stubbed in-process; modes are real, in a temp dir.
"""

from __future__ import annotations

import os
import shutil
import stat
import types
from pathlib import Path

import pytest

from cloudgpu.remote import locks, service, utils
from cloudgpu.remote.run_as_app import APP_USER
from tests.conftest import write_test_pip_guard


def sealed_venv(root: Path) -> Path:
    venv = root / "venvs" / "x64" / "comfyui"
    (venv / "bin").mkdir(parents=True)
    (venv / "lib" / "python3.10" / "site-packages").mkdir(parents=True)
    (venv / "bin" / "pip").write_text("#!/bin/false\n")
    (venv / utils.SEALED_MARKER).write_text("")
    for p in (venv, venv / "bin", venv / "lib", venv / "lib" / "python3.10",
              venv / "lib" / "python3.10" / "site-packages"):
        os.chmod(p, 0o755)
    os.chmod(venv / utils.SEALED_MARKER, 0o644)
    write_test_pip_guard(venv)  # part 3: no guard, no seal
    return venv


@pytest.fixture
def calls(monkeypatch):
    ran: list[list[str]] = []
    as_app: list[list[str]] = []

    def fake_run(cmd, **kw):
        ran.append(list(cmd))
        if list(cmd[:3]) == ["sudo", "rm", "-rf"]:  # as root's rm would
            shutil.rmtree(cmd[3], ignore_errors=True)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    def fake_app_step(cmd, **kw):
        as_app.append(list(cmd))
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    for mod in (service, utils):
        monkeypatch.setattr(mod, "run", fake_run)
        monkeypatch.setattr(mod, "app_step", fake_app_step, raising=False)
    monkeypatch.setattr(service, "ensure_app_user", lambda: None)
    return types.SimpleNamespace(run=ran, app=as_app)


# --- (a) seal --------------------------------------------------------------------------------

def test_seal_makes_venv_installer_owned_and_not_group_writable(tmp_path, calls):
    venv = tmp_path / "v"
    venv.mkdir()
    service.seal_venv(str(venv))
    flat = [" ".join(c) for c in calls.run]
    assert any("chown -hR" in c and str(venv) in c for c in flat), flat
    assert any("chmod -R" in c and "go-w" in c for c in flat), flat
    assert any("g-s" in c for c in flat), flat
    assert any(c.startswith("sudo install") and utils.SEALED_MARKER in c for c in flat), flat
    assert not any(APP_USER in c for cmd in calls.run for c in cmd
                   if not c.endswith(service.SHARED_MARKER)), "never given to cloudgpu-app"
    assert not any("g+rwX" in c or "g+s" in c for c in flat), flat


def test_sealed_venv_is_sealed(tmp_path):
    assert utils.is_sealed(str(sealed_venv(tmp_path)))


@pytest.mark.parametrize("break_it", [
    "marker_missing", "marker_group_writable", "venv_group_writable", "site_group_writable",
    "marker_symlink", "legacy_shared_marker", "venv_setgid",
])
def test_unsealed_variants(tmp_path, break_it):
    venv = sealed_venv(tmp_path)
    marker = venv / utils.SEALED_MARKER
    site = venv / "lib" / "python3.10" / "site-packages"
    if break_it == "marker_missing":
        marker.unlink()
    elif break_it == "marker_group_writable":
        os.chmod(marker, 0o664)
    elif break_it == "venv_group_writable":
        os.chmod(venv, 0o775)
    elif break_it == "site_group_writable":
        os.chmod(site, 0o2775)
    elif break_it == "marker_symlink":
        marker.unlink()
        (tmp_path / "elsewhere").write_text("")
        marker.symlink_to(tmp_path / "elsewhere")
    elif break_it == "legacy_shared_marker":
        (venv / service.SHARED_MARKER).write_text("")
    elif break_it == "venv_setgid":
        os.chmod(venv, 0o2755)
    assert not utils.is_sealed(str(venv))


def test_marker_owned_by_someone_else_is_not_a_seal(tmp_path, monkeypatch):
    """cloudgpu-app planting the marker (its uid, not the installer's) doesn't count."""
    venv = sealed_venv(tmp_path)
    monkeypatch.setattr(utils, "installer_uid", lambda: os.getuid() + 1)
    assert not utils.is_sealed(str(venv))


def test_prepare_venv_checks_no_longer_shares_the_venv(tmp_path, calls):
    venv = sealed_venv(tmp_path)
    service.prepare_venv_checks(str(venv))
    flat = [" ".join(c) for c in calls.run]
    assert not any("chgrp" in c or "g+rwX" in c for c in flat), flat


def test_legacy_shared_venv_is_wiped_for_rebuild_not_chmoded(tmp_path, calls):
    venv = tmp_path / "venvs" / "x64" / "comfyui"
    (venv / "lib").mkdir(parents=True)
    (venv / service.SHARED_MARKER).write_text("")
    os.chmod(venv, 0o2775)
    assert service.discard_unsealed_venv(str(venv), unit="comfyui") is True
    flat = [" ".join(c) for c in calls.run]
    assert any(c == f"sudo rm -rf {venv}" for c in flat), flat
    assert not any("chmod" in c for c in flat), flat


def test_sealed_venv_is_kept_quick_up(tmp_path, calls):
    venv = sealed_venv(tmp_path)
    assert service.discard_unsealed_venv(str(venv), unit="comfyui") is False
    assert calls.run == []


def test_missing_venv_is_not_discarded(tmp_path, calls):
    assert service.discard_unsealed_venv(str(tmp_path / "nope"), unit="comfyui") is False
    assert calls.run == []


def test_create_venv_seals_then_upgrades_pip_as_ubuntu(tmp_path, calls, monkeypatch):
    venv = tmp_path / "venvs" / "x64" / "comfyui"
    order: list[str] = []
    monkeypatch.setattr(service, "seal_venv", lambda v, **k: order.append("seal"))
    monkeypatch.setattr(service, "pip_install",
                        lambda v, *a, **k: order.append("pip " + " ".join(a)))
    service.create_venv(str(venv))
    assert calls.run[0][:3] == ["python3", "-m", "venv"]
    assert order == ["seal", "pip --upgrade pip"]
    assert calls.app == []


def test_service_specs_do_not_make_the_venv_writable(tmp_path):
    from cloudgpu.remote.apps.aitoolkit import AIToolkitInstaller
    from cloudgpu.remote.apps.comfyui import ComfyUIInstaller
    from cloudgpu.remote.state import State
    state = State(str(tmp_path))
    for cls in (ComfyUIInstaller, AIToolkitInstaller):
        inst = cls(state)
        assert inst.venv_dir not in service.rw_paths(inst.service_spec())


@pytest.mark.parametrize("app_module", ["cloudgpu.remote.apps.comfyui",
                                        "cloudgpu.remote.apps.aitoolkit"])
def test_installers_discard_unsealed_venvs(app_module):
    """install and recover go through discard_unsealed_venv (legacy and 4.1-migrated venvs)."""
    import importlib
    import inspect
    mod = importlib.import_module(app_module)
    source = inspect.getsource(mod)
    assert "discard_unsealed_venv" in source
    assert "create_venv" in source


# --- (b) pip as ubuntu, only installer-owned inputs ----------------------------------------------

def test_pip_install_runs_as_ubuntu(tmp_path, calls):
    venv = sealed_venv(tmp_path)
    utils.pip_install(str(venv), "--no-deps", "torchvision", "torchaudio")
    assert calls.app == []
    assert calls.run == [[str(venv / "bin" / "pip"), "install", "--no-deps", "torchvision",
                          "torchaudio"]]


def test_pip_install_refuses_an_unsealed_venv(tmp_path, calls):
    venv = sealed_venv(tmp_path)
    os.chmod(venv, 0o775)
    with pytest.raises(utils.UnsafePipInput):
        utils.pip_install(str(venv), "torch")
    assert calls.run == []


def test_pip_install_accepts_an_installer_owned_lock(tmp_path, calls):
    venv = sealed_venv(tmp_path)
    lock = tmp_path / "cloudgpu" / "locks" / "x64" / "comfyui.txt"
    lock.parent.mkdir(parents=True)
    lock.write_text("numpy==1.26.4\n")
    os.chmod(lock, 0o644)
    utils.pip_install(str(venv), *locks.lock_install_args(str(lock), None))
    assert calls.run and calls.run[0][-1] == str(lock)


def test_apps_requirements_file_to_the_ubuntu_installer_fails(tmp_path, calls):
    venv = sealed_venv(tmp_path)
    req = tmp_path / "apps" / "comfyui" / "requirements.txt"
    req.parent.mkdir(parents=True)
    req.write_text("numpy\n")
    os.chmod(req, 0o644)
    with pytest.raises(utils.UnsafePipInput, match="apps"):
        utils.pip_install(str(venv), "-r", str(req))
    with pytest.raises(utils.UnsafePipInput):
        utils.pip_install(str(venv), f"--requirement={req}")
    with pytest.raises(utils.UnsafePipInput):
        utils.pip_install(str(venv), "-c", str(req))
    assert calls.run == []


@pytest.mark.parametrize("args", [
    ["-e", "/tmp/pkg"], ["--editable", "/tmp/pkg"], ["git+https://example.invalid/x.git"],
    ["./somedir"], ["file:///tmp/x.whl"],
])
def test_pip_install_refuses_paths_and_direct_references(tmp_path, calls, args):
    venv = sealed_venv(tmp_path)
    with pytest.raises(utils.UnsafePipInput):
        utils.pip_install(str(venv), *args)
    assert calls.run == []


def test_pip_install_refuses_a_group_writable_requirements_file(tmp_path, calls):
    venv = sealed_venv(tmp_path)
    req = tmp_path / "frozen.txt"
    req.write_text("numpy==1.0\n")
    os.chmod(req, 0o664)
    with pytest.raises(utils.UnsafePipInput):
        utils.pip_install(str(venv), "-r", str(req))


def test_pip_install_refuses_a_symlinked_requirements_file(tmp_path, calls):
    venv = sealed_venv(tmp_path)
    real = tmp_path / "real.txt"
    real.write_text("numpy==1.0\n")
    os.chmod(real, 0o644)
    link = tmp_path / "link.txt"
    link.symlink_to(real)
    with pytest.raises(utils.UnsafePipInput):
        utils.pip_install(str(venv), "-r", str(link))


# --- (c) checks and freeze stay cloudgpu-app ----------------------------------------------------

def test_record_lock_freeze_runs_through_the_app_step(tmp_path):
    seen = []

    def step(cmd, **kw):
        seen.append(cmd)
        return types.SimpleNamespace(returncode=0, stdout="numpy==1.0\n", stderr="")
    locks.record_lock(str(tmp_path / "v"), str(tmp_path / "cg"), "x64", "comfyui",
                      {"comfyui": "a" * 40}, step=step)
    assert seen and seen[0][1:] == ["freeze", "--exclude-editable"]


def test_run_venv_check_runs_as_cloudgpu_app(tmp_path, monkeypatch):
    venv = sealed_venv(tmp_path)
    (venv / "bin" / "python3").write_text("")
    seen = []
    monkeypatch.setattr(utils.pwd, "getpwnam", lambda n: None)

    def fake(cmd, **kw):
        seen.append(cmd)
        return types.SimpleNamespace(returncode=0, stdout=utils._CHECK_STARTED + "\n", stderr="")
    monkeypatch.setattr(utils, "run_stoppable", fake)
    assert utils.run_venv_check(str(venv), "pass")
    assert seen[0][:5] == ["sudo", "-n", "-H", "-u", APP_USER]


# --- (d) no-lock requirements and custom nodes: resolve as app, frozen, ubuntu --no-deps --------

def test_requirements_resolve_as_app_then_ubuntu_installs_frozen_no_deps(tmp_path, monkeypatch):
    venv = sealed_venv(tmp_path)
    req = tmp_path / "apps" / "comfyui" / "requirements.txt"
    req.parent.mkdir(parents=True)
    req.write_text("--index-url https://evil.invalid/simple\nnumpy\n")
    resolved, installed = [], []

    def fake_resolve(v, r, *, constraints=None, index_url=None, **kw):
        resolved.append((v, r, constraints))
        return ["numpy==1.26.4"]

    def fake_pip(v, *args, **kw):
        path = args[args.index("-r") + 1]
        installed.append((args, Path(path).read_text(), oct(os.stat(path).st_mode & 0o777)))
    monkeypatch.setattr(service, "resolve_as_app", fake_resolve)
    monkeypatch.setattr(service, "pip_install", fake_pip)
    monkeypatch.setattr(service, "torch_index_url", lambda: None)
    service.install_requirements_as_app(str(venv), str(req), timeout=60)
    assert resolved == [(str(venv), str(req), None)]
    (args, body, mode), = installed
    assert "--no-deps" in args
    frozen = args[args.index("-r") + 1]
    assert "/apps/" not in frozen and frozen != str(req)
    assert body == "numpy==1.26.4\n" and mode == "0o644"
    assert not any("evil" in a or a == "--index-url" for a in args)
    assert not os.path.exists(frozen), "the frozen list is removed after the install"


def test_requirements_with_nothing_new_install_nothing(tmp_path, monkeypatch):
    venv = sealed_venv(tmp_path)
    installed = []
    monkeypatch.setattr(service, "resolve_as_app", lambda *a, **k: [])
    monkeypatch.setattr(service, "pip_install", lambda *a, **k: installed.append(a))
    service.install_requirements_as_app(str(venv), str(tmp_path / "r.txt"), timeout=60)
    assert installed == []


def test_custom_node_requirements_go_through_the_frozen_install(tmp_path, monkeypatch):
    from cloudgpu.templates.comfyui import comfylib
    apps, venvs = tmp_path / "apps", tmp_path / "venvs"
    dest = apps / "comfyui" / "custom_nodes" / "node"
    dest.mkdir(parents=True)
    (dest / "requirements.txt").write_text("numpy\n")
    arch = "arm64" if os.uname().machine in ("aarch64", "arm64") else "x64"
    pip = venvs / arch / "comfyui" / "bin" / "pip"
    pip.parent.mkdir(parents=True)
    pip.write_text("")
    remote = tmp_path / "cloudgpu" / "remote"
    remote.mkdir(parents=True)
    (remote / "locks.py").write_text("")
    monkeypatch.setenv("CLOUDGPU_APPS_DIR", str(apps))
    monkeypatch.setenv("CLOUDGPU_VENVS_DIR", str(venvs))
    monkeypatch.setenv("CLOUDGPU_RUN_AS_APP", str(remote / "run_as_app.py"))
    monkeypatch.delenv("COMFYUI_DIR", raising=False)
    monkeypatch.setenv("CLOUDGPU_PERSISTENT_DIR", str(tmp_path))
    as_app, frozen_installs = [], []
    monkeypatch.setattr(comfylib, "_run_as_app", lambda step, cmd, **kw: as_app.append(cmd))
    monkeypatch.setattr(comfylib, "_lock_constraints", lambda a: ("/tmp/c.txt", "/lock"))
    monkeypatch.setattr(comfylib.os, "unlink", lambda p: None)
    fake_service = types.SimpleNamespace(
        install_requirements_as_app=lambda v, r, **kw: frozen_installs.append((v, r, kw)))
    monkeypatch.setattr(comfylib, "_load_remote", lambda remote, name: fake_service)
    comfylib.custom_node("file:///nowhere/node", name="node", rev=None)
    assert frozen_installs, "the node's requirements went to the frozen install"
    v, r, kw = frozen_installs[0]
    assert r == str(dest / "requirements.txt") and kw.get("constraints") == "/tmp/c.txt"
    assert not any("install" in c for c in as_app), as_app
