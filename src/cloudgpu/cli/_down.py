"""cloudgpu cli._down: moved from cli.py (item 8.5)."""

from __future__ import annotations


import click

from cloudgpu.local.teardown import run_down
from cloudgpu.cli._group import cli


@cli.command()
@click.option("--config", "-C", "config_name", required=True, help="Config name (the instance to tear down)")
@click.option("--delete-filesystem", is_flag=True, help="Also delete the persistent filesystem (DESTROYS its data)")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompts")
@click.option("--skip-sync", is_flag=True,
              help="With [sync]: terminate without the final sync (work since the last sync is lost)")
def down(config_name: str, delete_filesystem: bool, yes: bool, skip_sync: bool) -> None:
    """Terminate a config's instance. Keeps the filesystem unless --delete-filesystem.

    Without --delete-filesystem the data persists, so 'cloudgpu up' brings the machine
    back later. With it, the instance is terminated and the filesystem (and all its data)
    is permanently deleted. With [sync] in the config, a final sync to the bucket runs
    first; if it fails, nothing is terminated unless you say so (with -y: --skip-sync).
    """
    return run_down(config_name=config_name, delete_filesystem=delete_filesystem, yes=yes, skip_sync=skip_sync)
