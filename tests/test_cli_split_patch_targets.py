"""Item 8.5: cli.py became a cli/ package plus core modules in cloudgpu.local.

The most-patched helpers now live (and are looked up) in new modules. Each test here patches a
helper at its new home with a stand-in that raises a sentinel, then drives the caller that uses
it: hitting the sentinel proves the patch target intercepts. The last test checks that none of
these names is left on ``cloudgpu.cli`` as a stale re-export (a patch there would pass silently).
"""

from __future__ import annotations

import contextlib

import pytest
from click.testing import CliRunner

import cloudgpu.cli
import cloudgpu.local.host_cmds
import cloudgpu.local.provisioning
import cloudgpu.local.rearm
import cloudgpu.local.targets
import cloudgpu.local.up_flow
from cloudgpu.local import configs, profiles, ssh


class Sentinel(Exception):
    pass


def _raise(*a, **k):
    raise Sentinel


def test_run_provision_patched_in_provisioning_is_hit_by_provision_profiles(monkeypatch, tmp_config_dir):
    # Same setup as test_provision_as_app's ordering test.
    monkeypatch.setattr(cloudgpu.local.provisioning, "_ensure_apps", lambda *a: None)
    monkeypatch.setattr(cloudgpu.local.provisioning, "_restart_services", lambda *a: None)
    monkeypatch.setattr(configs, "save_state", lambda *a: None)
    monkeypatch.setattr(cloudgpu.local.provisioning, "_run_provision", _raise)
    lora = {"name": "lora", "apps": ["ai-toolkit"], "dir": profiles.profile_dir("lora")}
    with pytest.raises(Sentinel):
        cloudgpu.local.provisioning._provision_profiles("c", {}, "ubuntu@h", "/p", [lora])


def test_configure_auto_terminate_patched_in_rearm_is_hit_by_autoterminate(monkeypatch):
    monkeypatch.setattr(configs, "load_config", lambda name: {"auto_terminate_hours": 8})
    monkeypatch.setattr(cloudgpu.local.rearm, "_load_state",
                        lambda name: {"host": "ubuntu@h", "persistent_dir": "/p", "instance_id": "i-1"})
    monkeypatch.setattr(cloudgpu.local.rearm, "_report_overdue", lambda *a: False)
    monkeypatch.setattr(cloudgpu.local.rearm, "_configure_auto_terminate", _raise)
    result = CliRunner().invoke(cloudgpu.cli.cli, ["autoterminate", "-C", "c"])
    assert isinstance(result.exception, Sentinel), result.output


def test_configure_auto_terminate_patched_in_up_flow_is_hit_by_up(monkeypatch, tmp_config_dir):
    # `up` runs to its "arm the cap" step on fakes: no launch, no ssh, no state written.
    monkeypatch.setattr(configs, "load_config", lambda name: {"name": "c", "filesystem": "fs"})
    monkeypatch.setattr(configs, "save_state", lambda *a: None)
    monkeypatch.setattr(configs, "hold_up_lock", lambda name: contextlib.nullcontext())
    monkeypatch.setattr(cloudgpu.local.up_flow, "_load_state", lambda name: {})
    monkeypatch.setattr(cloudgpu.local.up_flow, "_report_overdue", lambda *a: False)
    monkeypatch.setattr(cloudgpu.local.up_flow, "_recorded_profiles", lambda *a, **k: [])
    monkeypatch.setattr(cloudgpu.local.up_flow, "_plan_sync", lambda *a: None)
    monkeypatch.setattr(cloudgpu.local.up_flow, "_find_or_launch",
                        lambda name, cfg, state: {"host": "ubuntu@h", "instance_id": "i-1"})
    monkeypatch.setattr(cloudgpu.local.up_flow, "_setup_host", lambda host, fs: ("/lambda/nfs/fs", {}))
    monkeypatch.setattr(cloudgpu.local.up_flow, "_configure_auto_terminate", _raise)
    result = CliRunner().invoke(cloudgpu.cli.cli, ["up", "-C", "c"])
    assert isinstance(result.exception, Sentinel), result.output


def test_pick_persistent_dir_patched_in_targets_is_hit_by_setup_host(monkeypatch):
    # Same fakes as test_cli_setup: ssh reachable, one mount listed.
    monkeypatch.setattr(ssh, "ssh_test", lambda host: True)
    monkeypatch.setattr(ssh, "ssh_run", lambda host, cmd, **k: ssh.SSHResult(0, '{"mounts": ["fs"]}', ""))
    monkeypatch.setattr(cloudgpu.local.targets, "_pick_persistent_dir", _raise)
    with pytest.raises(Sentinel):
        cloudgpu.local.targets._setup_host("ubuntu@1.2.3.4", "fs")


def test_setup_host_patched_in_host_cmds_is_hit_by_setup_command(monkeypatch):
    monkeypatch.setattr(cloudgpu.local.host_cmds, "_setup_host", _raise)
    result = CliRunner().invoke(cloudgpu.cli.cli, ["setup", "ubuntu@1.2.3.4"])
    assert isinstance(result.exception, Sentinel), result.output


def test_plan_sync_patched_in_up_flow_is_hit_by_up_locked(monkeypatch):
    monkeypatch.setattr(cloudgpu.local.up_flow, "_load_state", lambda name: {})
    monkeypatch.setattr(cloudgpu.local.up_flow, "_report_overdue", lambda *a: False)
    monkeypatch.setattr(cloudgpu.local.up_flow, "_recorded_profiles", lambda *a, **k: [])
    monkeypatch.setattr(cloudgpu.local.up_flow, "_plan_sync", _raise)
    with pytest.raises(Sentinel):
        cloudgpu.local.up_flow._up_locked("c", {"filesystem": "fs"}, [])


def test_remote_cmd_patched_in_targets_is_hit_by_remote_run(monkeypatch):
    monkeypatch.setattr(ssh, "ssh_run", lambda *a, **k: pytest.fail("ssh reached"))
    monkeypatch.setattr(cloudgpu.local.targets, "_remote_cmd", _raise)
    with pytest.raises(Sentinel):
        cloudgpu.local.targets._remote_run("ubuntu@h", "/p", "status")


@pytest.mark.parametrize("name", ["_run_provision", "_configure_auto_terminate", "_pick_persistent_dir",
                                  "_setup_host", "_plan_sync", "_remote_cmd"])
def test_no_stale_reexport_on_cloudgpu_cli(name):
    assert not hasattr(cloudgpu.cli, name)
