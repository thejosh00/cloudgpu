"""Plan item 6.3: new configs start with the billing cap (auto_terminate_hours) on.

Only configs written by `cloudgpu init --config` / `configs.scaffold` change; a config
that omits the key still loads with 0, so existing configs behave as before.
"""

from __future__ import annotations

import cloudgpu.local.ssh
import cloudgpu.local.sync
import cloudgpu.local.provisioning
import tomllib

from click.testing import CliRunner

from cloudgpu import cli
from cloudgpu.local import configs, ssh


def _scaffold(tmp_path):
    return configs.scaffold("box", ssh_key="mini", gpu=["gh200"], configs_dir=tmp_path / "configs")


def test_default_cap_is_a_positive_named_constant():
    assert configs.DEFAULT_AUTO_TERMINATE_HOURS > 0


def test_scaffolded_config_loads_with_the_default_cap_and_no_idle(tmp_path):
    cfg = configs.load_config(_scaffold(tmp_path))
    assert cfg["auto_terminate_hours"] == configs.DEFAULT_AUTO_TERMINATE_HOURS
    assert cfg["idle_terminate_minutes"] == 0


def test_scaffolded_file_has_the_key_uncommented_with_how_to_turn_it_off(tmp_path):
    text = _scaffold(tmp_path).read_text()
    assert tomllib.loads(text)["auto_terminate_hours"] == configs.DEFAULT_AUTO_TERMINATE_HOURS
    line = next(l for l in text.splitlines() if l.startswith("auto_terminate_hours"))
    assert "billing cap" in line and "0" in line.split("#", 1)[1]
    assert "cloudgpu autoterminate" in text
    # idle termination stays opt-in: present only as a comment
    assert "idle_terminate_minutes" not in tomllib.loads(text)
    assert "# idle_terminate_minutes" in text


def test_init_config_prints_the_cap_line(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = CliRunner().invoke(cli.init, ["--config", "box", "--ssh-key", "mini"])
    assert r.exit_code == 0, r.output
    hours = f"{configs.DEFAULT_AUTO_TERMINATE_HOURS:g}h"
    assert any("Billing cap" in l and hours in l and "auto_terminate_hours" in l
               for l in r.output.splitlines()), r.output
    assert configs.load_config("box")["auto_terminate_hours"] == configs.DEFAULT_AUTO_TERMINATE_HOURS


def test_config_without_the_key_still_loads_with_no_cap(tmp_path):
    p = tmp_path / "old.toml"
    p.write_text('gpu = ["gh200"]\nssh_key = "mini"\n')
    cfg = configs.load_config(p)
    assert cfg["auto_terminate_hours"] == 0
    assert cfg["idle_terminate_minutes"] == 0


def test_scaffolded_config_arms_the_guard_with_the_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("LAMBDA_API_KEY", "secret_abc")
    monkeypatch.setattr(cloudgpu.local.sync, "copy_file", lambda *a, **k: None)
    commands = []
    monkeypatch.setattr(cloudgpu.local.ssh, "ssh_run",
                        lambda host, command, **k: commands.append(command) or ssh.SSHResult(0, "", ""))
    cfg = configs.load_config(_scaffold(tmp_path))
    deadline = cloudgpu.local.provisioning._configure_auto_terminate(cfg, "ubuntu@h", "i-123", "/lambda/nfs/p")
    assert deadline is not None
    hours = f"--hours {configs.DEFAULT_AUTO_TERMINATE_HOURS:g}"
    assert any("autoterminate" in c and hours in c for c in commands), commands
    assert not any("--idle-minutes" in c for c in commands)
