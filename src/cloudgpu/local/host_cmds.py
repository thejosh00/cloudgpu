"""cloudgpu local.host_cmds: the logic behind `cloudgpu setup`, `cloudgpu install` and `cloudgpu recover` (moved from cli/ in item 8.5)."""

from __future__ import annotations

import sys
import click
from rich.console import Console
from cloudgpu.local import apps, config, display, ssh, sync
from cloudgpu.local.targets import _record_launch_info, _remote_cmd, _resolve_target, _setup_host, _warn_marks_left

console = Console()


# Installable apps come from the app registry (cloudgpu.local.apps); core stays generic.
AVAILABLE_APPS = apps.AVAILABLE_APPS


def run_setup(host: str, filesystem: str | None) -> None:
    persistent_dir, _ = _setup_host(host, filesystem)

    # Save config
    config.save_host(host, persistent_dir)
    display.success("Config saved. You can now run commands without specifying the host.")

    # Record how to recover this deployment (filesystem + launch params)
    info = _record_launch_info(host, persistent_dir)
    detail = info.get("instance_type") or "?"
    region = info.get("region") or "?"
    display.info(f"Launch info saved for recovery: {info['filesystem']} ({detail}, {region})")


def run_install(host: str | None, app: str | None, config_name: str | None) -> None:
    host, persistent_dir = _resolve_target(host, config_name)

    # If no app specified, prompt interactively
    if not app:
        app = click.prompt(
            "Which app to install?",
            type=click.Choice(AVAILABLE_APPS),
            default=AVAILABLE_APPS[0],
        )

    # Sync latest remote scripts
    with console.status("Syncing remote tool..."):
        sync.sync_remote(host, persistent_dir)

    # Run install
    display.info(f"Installing {app}...")
    result = ssh.ssh_run(
        host,
        _remote_cmd(persistent_dir, "install", [f"--app {app}"]),
        capture=False,
        timeout=1200,
    )
    if result.ok:
        display.success(f"{app} installed successfully!")
    else:
        display.error(f"Installation failed (exit code {result.returncode})")
        sys.exit(1)


def run_recover(host: str | None, config_name: str | None) -> None:
    host, persistent_dir = _resolve_target(host, config_name)

    # Sync remote tool
    with console.status("Syncing remote tool..."):
        sync.sync_remote(host, persistent_dir)

    # Run recovery
    display.info("Running recovery...")
    result = ssh.ssh_run(
        host,
        _remote_cmd(persistent_dir, "recover"),
        capture=False,
        timeout=1200,
    )

    if result.ok:
        # Update saved host (and launch info) to the new instance
        config.save_host(host, persistent_dir)
        _record_launch_info(host, persistent_dir)
        display.success("Recovery complete!")
        _warn_marks_left(host, persistent_dir, config_name)
    else:
        display.error(f"Recovery failed (exit code {result.returncode})")
        sys.exit(1)
