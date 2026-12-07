"""cloudgpu cli._lock: moved from cli.py (item 8.5)."""

from __future__ import annotations


import click

from cloudgpu.local.lock_cmds import run_lock_show, run_lock_pull
from cloudgpu.cli._group import cli

@cli.group(name="lock")
def lock_group() -> None:
    """Show the per-architecture package locks in the repo (remote/locks/), or pull one an
    instance recorded into the repo, for you to review and commit."""
    pass


@lock_group.command(name="show")
def lock_show() -> None:
    """Print each architecture's lock for each app, and whether it was made for the current pins."""
    return run_lock_show()


@lock_group.command(name="pull")
@click.argument("config_name", metavar="CONFIG")
@click.argument("app")
def lock_pull(config_name: str, app: str) -> None:
    """Copy the lock CONFIG's running instance recorded for APP on its architecture into the repo
    lock path (that one file only), for you to review and commit. Never starts an instance."""
    return run_lock_pull(config_name=config_name, app=app)
