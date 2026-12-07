"""cloudgpu cli._capacity: moved from cli.py (item 8.5)."""

from __future__ import annotations


from cloudgpu.local.capacity_cmds import run_capacity_log, run_capacity_report
from cloudgpu.cli._group import cli


@cli.group(name="capacity")
def capacity_group() -> None:
    """Record GPU capacity over time (needs LAMBDA_API_KEY)."""
    pass


@capacity_group.command(name="log")
def capacity_log() -> None:
    """Take one capacity sample and append it to the log. A failure records nothing."""
    return run_capacity_log()


@capacity_group.command(name="report")
def capacity_report() -> None:
    """Show how often each config in ./configs had capacity, from the logged samples."""
    return run_capacity_report()
