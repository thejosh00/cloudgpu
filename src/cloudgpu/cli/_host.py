"""cloudgpu cli._host: `cloudgpu install` (moved from cli.py, item 8.5)."""

from __future__ import annotations


import click

from cloudgpu.local import apps
from cloudgpu.local.host_cmds import run_install
from cloudgpu.cli._group import cli

# Installable apps come from the app registry (cloudgpu.local.apps); core stays generic.
AVAILABLE_APPS = apps.AVAILABLE_APPS


@cli.command()
@click.option("--app", type=click.Choice(AVAILABLE_APPS), help="App to install")
@click.option("--config", "-C", "config_name", default=None, help="Config name (resolves the instance to act on)")
def install(app: str | None, config_name: str | None) -> None:
    """Install a GPU app on the config's instance."""
    return run_install(app=app, config_name=config_name)
