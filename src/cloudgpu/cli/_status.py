"""cloudgpu cli._status: moved from cli.py (item 8.5)."""

from __future__ import annotations


import click

from cloudgpu.local import display
from cloudgpu.local import status_view, targets
from cloudgpu.local.listing import run_ls
from cloudgpu.cli._group import JSON_OPTION_HELP, cli
from cloudgpu.local.status_view import _status


@cli.command()
@click.argument("host", required=False)
@click.option("--config", "-C", "config_name", default=None, help="Config name (resolves the instance to act on)")
@click.option("--json", "as_json", is_flag=True, help=JSON_OPTION_HELP)
def status(host: str | None, config_name: str | None, as_json: bool) -> None:
    """Show what's installed and their health. Exits 1 if the instance is past its auto-terminate deadline.

    With --json: an object with "config" (null with a bare host), "host", "persistent_dir",
    "reachable", what the instance reports ("detection", "apps", "sync"; null when not reached or not
    reported), "overdue", "auto_terminate_at" (UTC ISO) and "unloadable_profiles"; printed even when
    it exits 1 for an overdue or unreachable instance.
    """
    if not as_json:
        _status(host, config_name, as_json=False)
        return
    with display.human_output_to_stderr(status_view, targets):
        _status(host, config_name, as_json=True)


@cli.command(name="ls")
@click.option("--json", "as_json", is_flag=True, help=JSON_OPTION_HELP)
def ls(as_json: bool) -> None:
    """List every config, what it has running, and what that is costing.

    One Lambda call, no ssh. Exits 1 if Lambda's instance list couldn't be read.

    With --json: an object with "rows" (each: "config" (null for an instance no config records),
    "id", "status", "type", "region", "price_cents_per_hour", "uptime_seconds",
    "cost_estimate_dollars", "auto_terminate_at" (UTC ISO), "auto_terminate_passed", "overdue",
    "state_error"), "total_cents_per_hour" (null if Lambda wasn't read), "unpriced_count",
    "lambda_reachable", "lambda_error", "problems" and "overdue" (lists of messages).
    """
    return run_ls(as_json=as_json)
