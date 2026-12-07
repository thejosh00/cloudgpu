"""cloudgpu cli._host: moved from cli.py (item 8.5)."""

from __future__ import annotations


import click

from cloudgpu.local import apps
from cloudgpu.local.host_cmds import run_setup, run_install, run_recover
from cloudgpu.cli._group import cli

# Installable apps come from the app registry (cloudgpu.local.apps); core stays generic.
AVAILABLE_APPS = apps.AVAILABLE_APPS


@cli.command()
@click.argument("host")
@click.option("--filesystem", default=None,
              help="Filesystem to use (required if the instance mounts more than one)")
def setup(host: str, filesystem: str | None) -> None:
    """Test SSH, detect persistent dir, sync tool, save config."""
    return run_setup(host=host, filesystem=filesystem)


@cli.command()
@click.argument("host", required=False)
@click.option("--app", type=click.Choice(AVAILABLE_APPS), help="App to install")
@click.option("--config", "-C", "config_name", default=None, help="Config name (resolves the instance to act on)")
def install(host: str | None, app: str | None, config_name: str | None) -> None:
    """Install a GPU app on the instance."""
    return run_install(host=host, app=app, config_name=config_name)


@cli.command()
@click.argument("host", required=False)
@click.option("--config", "-C", "config_name", default=None, help="Config name (resolves the instance to act on)")
def recover(host: str | None, config_name: str | None) -> None:
    """Restore everything on a new instance from persistent storage."""
    return run_recover(host=host, config_name=config_name)
