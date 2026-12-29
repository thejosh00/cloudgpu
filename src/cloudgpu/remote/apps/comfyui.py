"""ComfyUI installer. Stdlib-only."""

from __future__ import annotations

import os
import stat
import time

from ..arch import arch_venv_dir, current_arch
from ..locks import LOCK_APPS, choose_lock, install_lock, record_lock
from ..pins import get_pin
from ..installer import AppInstaller, clone_repo, needs_clone, restored_names
from ..run_as_app import app_step
from ..service import (app_status, ensure_torch, install_requirements_as_app, install_service,
                       prepare_app_dir, prepare_venv_checks, service_active, wipe_venv,
                       create_venv, discard_unsealed_venv)
from ..utils import (run, pip_install, pip_install_torch, venv_python, check_torch_cuda,
                     checkout_pin_as_app, git_version_as_app, requirements_present, torch_cuda_status,
                     torch_index_url, trust_repo_as_app, log, phase)

COMFYUI_PORT = 8188

# What only the person can make again, relative to the persistent dir: generated images, uploaded
# inputs, and saved workflows and settings. Declared here once; local/apps.py imports it.
COMFYUI_SYNC_PATHS = ("apps/comfyui/output", "apps/comfyui/input", "apps/comfyui/user")

# Repo and commit of ComfyUI ("comfyui") and ComfyUI-Manager ("comfyui-manager"): remote/pins.json.


class ComfyUIInstaller(AppInstaller):

    @property
    def name(self) -> str:
        return "comfyui"

    @property
    def app_dir(self) -> str:
        return os.path.join(self.state.apps_dir, "comfyui")

    @property
    def venv_dir(self) -> str:
        """This architecture's venv, venvs/<arch>/comfyui (each architecture keeps its own)."""
        return arch_venv_dir(self.state.venvs_dir, "comfyui")

    @property
    def launch_script(self) -> str:
        return os.path.join(self.state.bin_dir, "comfyui")

    def install(self) -> None:
        """Install ComfyUI from scratch."""
        phase("Installing ComfyUI...")
        self._forget_start("it was installed again")
        self._migrate_flat_venv()
        self._discard_unsealed_venv()

        # 1. Clone ComfyUI. The first clone stays ubuntu's: apps_dir isn't cloudgpu-app's to write,
        # and there's nothing planted in a path that doesn't exist yet.
        # A directory holding only what a restore from the bucket put there is not an install.
        pin, manager_pin = get_pin("comfyui"), get_pin("comfyui-manager")
        fresh = needs_clone(self.app_dir, restored_names(COMFYUI_SYNC_PATHS, "comfyui"))
        if fresh:
            phase("Cloning ComfyUI...")
            os.makedirs(self.state.apps_dir, exist_ok=True)
            clone_repo(pin.repo, self.app_dir, run)
        prepare_app_dir(self.app_dir)
        trust_repo_as_app(self.app_dir)
        if not fresh:
            log(f"ComfyUI repo already exists, moving it to its pin {pin.commit[:12]}...")
        checkout_pin_as_app(self.app_dir, pin)  # never a pull; raises unless HEAD is the pin
        commit = pin.commit

        # 2. Create venv. Only a new venv is installed from a package lock (4.3), and only a new
        # one unlocked records one: an existing venv is left as it is.
        lock = None
        created = not os.path.exists(self.venv_dir)
        if created:
            phase("Creating venv (for PyTorch)...")
            create_venv(self.venv_dir, run=run, install=pip_install)
            lock = self._choose_lock()
        else:
            log("Venv already exists")

        if lock:
            # 3-4. The lock is the venv: torch trio and both apps' requirements at its versions.
            self._install_lock(lock)
        else:
            # 3. Verify PyTorch CUDA and install torchvision/torchaudio in venv
            self._ensure_torch()

            # 4. Install requirements
            phase("Installing ComfyUI requirements...")
            self._install_requirements(self.app_dir, timeout=600)

        # 5. Clone ComfyUI-Manager
        custom_nodes = os.path.join(self.app_dir, "custom_nodes")
        manager_dir = self._manager_dir
        if not os.path.exists(manager_dir):
            phase("Cloning ComfyUI-Manager...")
            app_step(["mkdir", "-p", custom_nodes], timeout=60)
            app_step(["git", "clone", manager_pin.repo, manager_dir], timeout=600)
        else:
            log(f"ComfyUI-Manager already exists, moving it to its pin {manager_pin.commit[:12]}...")
        trust_repo_as_app(manager_dir)
        checkout_pin_as_app(manager_dir, manager_pin)  # never a pull
        manager_commit = manager_pin.commit

        # Install manager requirements if they exist (the lock already has them)
        if not lock:
            self._install_requirements(manager_dir, timeout=120)
            if created:
                self._record_lock()

        # 6. Create launch script + systemd service
        self._create_launch_script()
        self._setup_service()

        # 7. Update state
        self.save_record({
            "status": "installed",
            "app_dir": self.app_dir,
            "venv_dir": self.venv_dir,
            "installed_at": time.time(),
            "version": self._get_version(),
            "commit": commit,
            "manager_commit": manager_commit,
        })

        phase("ComfyUI installed successfully!")

    def verify(self) -> bool:
        """Verify ComfyUI installation."""
        checks = {
            "app_dir": os.path.isdir(self.app_dir),
            "venv": os.path.isdir(self.venv_dir),
            "main_py": os.path.isfile(os.path.join(self.app_dir, "main.py")),
            "torch_cuda": torch_cuda_status(self.venv_dir) is True,
            "launch_script": os.path.isfile(self.launch_script),
        }
        for check, passed in checks.items():
            status = "OK" if passed else "FAIL"
            log(f"  {check}: {status}")
        return all(checks.values())

    def recover(self) -> None:
        """Recover ComfyUI on a new instance."""
        log("Recovering ComfyUI...")
        self._forget_start_if_changed()
        self._migrate_flat_venv()
        self._discard_unsealed_venv()

        if needs_clone(self.app_dir, restored_names(COMFYUI_SYNC_PATHS, "comfyui")):
            log("App directory missing, doing full install", "warn")
            # Custom nodes live in app_dir: the profiles must put them back.
            self.state.mark_reprovision(self.name)
            self.install()
            return

        if not os.path.isdir(self.venv_dir):
            log("Venv missing, recreating...", "warn")
            self._rebuild_venv(wipe=False, timeout=600)  # a new venv, as a fresh install

        # Verify PyTorch CUDA (system packages may differ on new instance)
        prepare_venv_checks(self.venv_dir)
        trust_repo_as_app(self.app_dir)  # for reading its version, here and in `status`
        commit, manager_commit = self._checkout_pins()
        if not check_torch_cuda(self.venv_dir):
            log("PyTorch CUDA broken, rebuilding venv...", "warn")
            self._rebuild_venv(wipe=True, timeout=600)

        # Regenerate launch script (transient paths need refreshing) + service
        self._create_launch_script()
        self._setup_service()

        # Update state
        self.save_record({
            "status": "installed",
            "app_dir": self.app_dir,
            "venv_dir": self.venv_dir,
            "recovered_at": time.time(),
            "version": self._get_version(),
            "commit": commit,
            "manager_commit": manager_commit,
        })

        log("ComfyUI recovery complete!")

    def _checkout_pins(self) -> tuple[str, str | None]:
        """Recover: move ComfyUI and (if there) ComfyUI-Manager to their pins, never pulling.
        Returns the commits checked out; None for a Manager that isn't there."""
        prepare_app_dir(self.app_dir)
        pin = get_pin("comfyui")
        checkout_pin_as_app(self.app_dir, pin)  # raises unless HEAD ends at the pin
        manager_commit = None
        if os.path.isdir(os.path.join(self._manager_dir, ".git")):
            manager_pin = get_pin("comfyui-manager")
            trust_repo_as_app(self._manager_dir)
            checkout_pin_as_app(self._manager_dir, manager_pin)
            manager_commit = manager_pin.commit
        return pin.commit, manager_commit

    def get_status(self) -> dict:
        """Get current ComfyUI status."""
        app_exists = os.path.isdir(self.app_dir) and not needs_clone(self.app_dir, restored_names(COMFYUI_SYNC_PATHS, "comfyui"))
        venv_exists = os.path.isdir(self.venv_dir)
        torch_ok = torch_cuda_status(self.venv_dir) if venv_exists else False

        saved = self.state.get_app(self.name) or {}
        if not (app_exists and venv_exists) or torch_ok is False:
            status = "broken"
        else:
            status = "installed" if torch_ok else "unverified"
        service = service_active(self.name)

        return {
            "status": app_status(status, service),
            "app_dir": self.app_dir,
            "venv_dir": self.venv_dir,
            "version": self._get_version() if app_exists else None,
            "torch_cuda": torch_ok,
            "service": service,
            "port": COMFYUI_PORT,
            **{k: v for k, v in saved.items() if k not in ("status", "app_dir", "venv_dir", "version")},
        }

    def service_spec(self) -> dict:
        """systemd service: run ComfyUI (loopback) as a managed, auto-restarting server."""
        return {
            "name": self.name,
            "exec_start": self.launch_script,
            "workdir": self.app_dir,
            "port": COMFYUI_PORT,
            # Only its own dirs are writable (models, outputs, custom nodes live under app_dir).
            # Not the venv: it is sealed, read-only to cloudgpu-app (4.4).
            "rw_paths": [self.app_dir],
            "app_dir": self.app_dir,
            "venv_dir": self.venv_dir,
            "custom_nodes": os.path.join(self.app_dir, "custom_nodes"),
        }

    def _discard_unsealed_venv(self) -> None:
        """A venv this version didn't seal (shared by an earlier one, or moved by the 4.1
        migration) is removed so it is rebuilt; what the profiles put in it has to go back."""
        if discard_unsealed_venv(self.venv_dir, unit=self.name, wipe=wipe_venv):
            self.state.mark_reprovision(self.name)

    def _ensure_torch(self) -> None:
        """Working CUDA torch plus matching vision/audio, as ai-toolkit gets (service.ensure_torch)."""
        ensure_torch(self.venv_dir, prepare=prepare_venv_checks, check=check_torch_cuda,
                     install_torch=pip_install_torch, install=pip_install)

    @property
    def _manager_dir(self) -> str:
        return os.path.join(self.app_dir, "custom_nodes", "ComfyUI-Manager")

    def _rebuild_venv(self, *, wipe: bool, timeout: int) -> None:
        """Make a new venv in place of a missing or wiped one, as install would.

        Marks the app first: whatever the profiles put in the venv (custom nodes' requirements)
        is gone, and the mark has to outlive a recover or `up` that dies part way through.
        """
        self.state.mark_reprovision(self.name)
        self._forget_start("its venv was rebuilt")
        prepare_app_dir(self.app_dir)
        if wipe:
            wipe_venv(self.venv_dir, unit=self.name)  # stops the service first (0.7-fix2)
        create_venv(self.venv_dir, run=run, install=pip_install)
        lock = self._choose_lock()
        if lock:
            self._install_lock(lock)
            return
        self._ensure_torch()
        self._install_requirements(self.app_dir, timeout=timeout)
        self._install_requirements(self._manager_dir, timeout=120)
        self._record_lock()

    def _lock_pins(self) -> dict[str, str]:
        """The pins this venv serves: ComfyUI's and the Manager's (a lock is made for both)."""
        return {app: get_pin(app).commit for app in LOCK_APPS[self.name]}

    def _choose_lock(self) -> str | None:
        """The package lock a new venv installs, for this architecture and the current pins."""
        return choose_lock(self.name, current_arch(), self._lock_pins(), self.state.cloudgpu_dir)

    def _install_lock(self, lock: str) -> None:
        """Install the lock (as the installer, into the sealed venv) in place of ensure_torch and
        the -r installs."""
        prepare_venv_checks(self.venv_dir)
        install_lock(self.venv_dir, lock, install=pip_install, check=check_torch_cuda,
                     index_url=torch_index_url())

    def _record_lock(self) -> None:
        """Record this venv's packages as the lock for this architecture and the current pins."""
        record_lock(self.venv_dir, self.state.cloudgpu_dir, current_arch(), self.name,
                    self._lock_pins(), step=app_step)

    def _install_requirements(self, directory: str, *, timeout: int) -> None:
        """Install ``directory``'s requirements, if it has any: resolved as cloudgpu-app, installed
        frozen by the installer (service.install_requirements_as_app).
        prepare_app_dir must have run, so cloudgpu-app can read them."""
        requirements = os.path.join(directory, "requirements.txt")
        if requirements_present(requirements):
            install_requirements_as_app(self.venv_dir, requirements, timeout=timeout)

    def _setup_service(self) -> None:
        """Install/enable the systemd service; raises if it can't (so install/recover fail)."""
        try:
            if self.restart_later:
                install_service(self.service_spec(), restart_later=True)
            else:
                install_service(self.service_spec())
        except Exception as e:
            raise RuntimeError(f"Could not set up systemd service '{self.name}': "
                               f"{str(e) or type(e).__name__}") from e

    def _create_launch_script(self) -> None:
        """Create the launch script at cloudgpu/bin/comfyui."""
        os.makedirs(self.state.bin_dir, exist_ok=True)
        python = venv_python(self.venv_dir)
        main_py = os.path.join(self.app_dir, "main.py")

        script = f"""#!/bin/bash
# ComfyUI launcher - generated by cloudgpu
exec {python} {main_py} --listen 127.0.0.1 --port 8188 "$@"
"""
        with open(self.launch_script, "w") as f:
            f.write(script)
        os.chmod(self.launch_script, os.stat(self.launch_script).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
        log(f"Launch script created: {self.launch_script}")

    def _get_version(self) -> str | None:
        """Get the current git commit short hash."""
        if not os.path.isdir(self.app_dir):
            return None
        return git_version_as_app(self.app_dir)
