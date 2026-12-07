"""cloudgpu local.host_cmds: the logic behind `cloudgpu install` (moved from cli/ in item 8.5)."""

from __future__ import annotations

import sys
import click
from rich.console import Console
from cloudgpu.local import apps, display, ssh, sync
from cloudgpu.local.targets import _remote_cmd, _resolve_target

console = Console()


# Installable apps come from the app registry (cloudgpu.local.apps); core stays generic.
AVAILABLE_APPS = apps.AVAILABLE_APPS


def run_install(app: str | None, config_name: str | None) -> None:
    host, persistent_dir = _resolve_target(config_name)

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
