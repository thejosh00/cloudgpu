"""cloudgpu cli._forget: `cloudgpu forget` (0.3-fix2)."""

from __future__ import annotations

import click

from cloudgpu.local.forget import run_forget
from cloudgpu.cli._group import cli


@cli.command()
@click.option("--config", "-C", "config_name", required=True, help="Config name (whose saved instance to forget)")
@click.option("--yes", "-y", is_flag=True, help="Skip the confirmation prompt")
def forget(config_name: str, yes: bool) -> None:
    """Clear a config's saved instance that Lambda no longer lists, without asking Lambda for anything.

    For an instance Lambda's per-id read still calls alive while its instance list doesn't have it,
    where 'up' and 'down' stop. Shows both reads; refuses while the list has the instance (use
    'cloudgpu down') or can't be read. Terminates nothing: an instance that is in fact alive keeps billing.
    """
    run_forget(config_name=config_name, yes=yes)
