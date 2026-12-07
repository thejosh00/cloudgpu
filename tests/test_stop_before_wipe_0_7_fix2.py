"""An app's service is stopped before its venv is wiped (plan item 0.7-fix2).

On a real instance ComfyUI was still running from its venv when recover's torch-broken path ran
`sudo rm -rf <venv>`. The venvs are on NFS, where a deleted file a process still holds open
becomes a `.nfs*` file that can't be removed, so the rm failed and left the venv half-deleted.

Here every command is faked (no real systemd, sudo or NFS): the fake records each command
service.wipe_venv runs, so the tests see that `systemctl stop <unit>` comes before the rm.
"""

from __future__ import annotations

import os
import shutil
import types
from unittest.mock import MagicMock, patch

import pytest
from tests.test_comfyui_rebuild_torch import Host, comfy  # noqa: F401  (comfy is a fixture)
from tests.test_records_marks_0_13 import ToolkitHost, toolkit  # noqa: F401  (toolkit is a fixture)
from tests.conftest import seal_test_venv

from cloudgpu.remote import service

REAL_WIPE = service.wipe_venv


class Commands:
    """service.run, faked: records each command; rm removes the directory as root's would."""

    def __init__(self, stop_rc: int = 0, stop_err: str = ""):
        self.ran: list[str] = []
        self.stop_rc, self.stop_err = stop_rc, stop_err

    def __call__(self, cmd, **kwargs):
        cmd = list(cmd)
        self.ran.append(" ".join(cmd))
        if cmd[:3] == ["sudo", "rm", "-rf"]:
            shutil.rmtree(cmd[3], ignore_errors=True)
        if cmd[:3] == ["sudo", "systemctl", "stop"]:
            return types.SimpleNamespace(returncode=self.stop_rc, stdout="", stderr=self.stop_err)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    def order(self, venv_dir: str, unit: str) -> list[str]:
        """The stop of ``unit`` and the rm of ``venv_dir``, in the order they ran."""
        wanted = {f"sudo systemctl stop {unit}": "stop", f"sudo rm -rf {venv_dir}": "rm"}
        return [wanted[c] for c in self.ran if c in wanted]


class ComfyHost(Host):
    """test_comfyui_rebuild_torch's host, but with the real wipe_venv, whose commands go to a
    Commands fake."""

    def __init__(self, installer, answers, commands):
        super().__init__(installer, answers)
        self.commands = commands

    def wipe(self, venv_dir, **kwargs):
        with patch.object(service, "run", self.commands):
            REAL_WIPE(venv_dir, **kwargs)
        self.events.append("wipe")


def _comfy_recover(installer, answers, commands):
    from contextlib import ExitStack
    h = ComfyHost(installer, answers, commands)
    with ExitStack() as stack:
        h.stubs(stack)
        installer.recover()
    return h


def _toolkit_recover(installer, answers, commands):
    h = ToolkitHost(installer, answers)

    def wipe(venv_dir, **kwargs):
        with patch.object(service, "run", commands):
            REAL_WIPE(venv_dir, **kwargs)
        h.events.append(("wipe", h.marked()))

    with h.stubs(), patch("cloudgpu.remote.apps.aitoolkit.wipe_venv", side_effect=wipe):
        installer.recover()
    return h


# --- the installers stop their unit before the rm --------------------------------------------

def test_comfyui_torch_broken_recover_stops_the_service_before_wiping(comfy):  # noqa: F811
    """Catches: recover's torch-broken rebuild removing ComfyUI's venv while ComfyUI still runs
    from it (rm fails on NFS, venv left half-deleted)."""
    seal_test_venv(comfy.venv_dir)
    commands = Commands()
    h = _comfy_recover(comfy, [False, True], commands)
    assert "wipe" in h.events, h.events
    assert commands.order(comfy.venv_dir, "comfyui") == ["stop", "rm"], commands.ran


def test_comfyui_unsealed_venv_discard_stops_the_service_first(comfy):  # noqa: F811
    """Catches: the unsealed-venv discard (an earlier version's venv) removing a venv a running
    ComfyUI may be using."""
    os.makedirs(comfy.venv_dir)  # not sealed
    commands = Commands()
    _comfy_recover(comfy, [True], commands)
    assert commands.order(comfy.venv_dir, "comfyui") == ["stop", "rm"], commands.ran


def test_ai_toolkit_torch_broken_recover_stops_the_service_before_wiping(toolkit):  # noqa: F811
    """Catches: AI Toolkit's torch-broken rebuild removing its venv while its service runs."""
    commands = Commands()
    _toolkit_recover(toolkit, [False], commands)
    assert commands.order(toolkit.venv_dir, "ai-toolkit") == ["stop", "rm"], commands.ran


def test_ai_toolkit_unsealed_venv_discard_stops_the_service_first(toolkit):  # noqa: F811
    """Catches: AI Toolkit's unsealed-venv discard removing a venv its running service uses."""
    os.chmod(toolkit.venv_dir, 0o775)  # group-writable: not sealed
    commands = Commands()
    _toolkit_recover(toolkit, [True], commands)
    assert commands.order(toolkit.venv_dir, "ai-toolkit") == ["stop", "rm"], commands.ran


# --- wipe_venv itself ------------------------------------------------------------------------

def test_a_unit_that_does_not_exist_yet_is_not_an_error(tmp_path):
    """Catches: a fresh instance (no unit yet: systemctl stop exits 5) failing the wipe."""
    venv = tmp_path / "venv"
    (venv / "lib").mkdir(parents=True)
    commands = Commands(stop_rc=5, stop_err="Failed to stop comfyui.service: Unit comfyui.service not loaded.")
    with patch.object(service, "run", commands):
        service.wipe_venv(str(venv), unit="comfyui")
    assert not venv.exists()
    assert commands.order(str(venv), "comfyui") == ["stop", "rm"], commands.ran


def test_an_already_stopped_unit_is_not_an_error(tmp_path):
    """Catches: an inactive unit (stop exits 0, nothing to do) being treated as a failure."""
    venv = tmp_path / "venv"
    venv.mkdir()
    commands = Commands(stop_rc=0)
    with patch.object(service, "run", commands):
        service.wipe_venv(str(venv), unit="ai-toolkit")
    assert not venv.exists()


def test_a_failed_rm_says_which_files_and_that_something_may_hold_them(tmp_path):
    """Catches: a failed rm reported only as its exit status, with nothing saying what was left
    or why."""
    venv = tmp_path / "venv"
    (venv / "lib").mkdir(parents=True)
    held = f"{venv}/lib/.nfs000000000123abcd00000001"
    stderr = (f"rm: cannot remove '{held}': Device or resource busy\n"
              f"rm: cannot remove '{venv}/lib': Directory not empty\n")

    def run(cmd, **kwargs):
        if cmd[:3] == ["sudo", "rm", "-rf"]:
            return types.SimpleNamespace(returncode=1, stdout="", stderr=stderr)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    with patch.object(service, "run", run), pytest.raises(RuntimeError) as err:
        service.wipe_venv(str(venv), unit="comfyui")
    message = str(err.value)
    assert held in message, message
    assert "may still hold" in message, message
    assert "comfyui" in message, message


def test_wipe_venv_requires_the_unit():
    """Catches: a new caller wiping a venv without naming the app's unit, so nothing is stopped."""
    with patch.object(service, "run", MagicMock()), pytest.raises(TypeError):
        service.wipe_venv("/nonexistent")  # type: ignore[call-arg]
    with patch.object(service, "run", MagicMock()), pytest.raises(TypeError):
        service.discard_unsealed_venv("/nonexistent", wipe=lambda *a, **k: None)  # type: ignore[call-arg]
