"""cloudgpu cli._up: moved from cli.py (item 8.5)."""

from __future__ import annotations


import click

from cloudgpu.local.rearm import run_autoterminate
from cloudgpu.local.bringup import run_up, run_provision
from cloudgpu.cli._group import cli

@cli.command()
@click.option("--config", "-C", "config_name", required=True, help="Config name (hardware: configs/<name>.toml)")
@click.option("--profile", "-P", "profile_csv", default=None, help="Profile(s) to provision (comma-separated; optional)")
def up(config_name: str, profile_csv: str | None) -> None:
    """Launch/recover the config's machine, then provision its profile(s).

    The config (hardware) is required. Every `up` provisions the profiles the config lists
    (`profiles = [...]`), then any given with -P (comma-separated) that aren't among them;
    with neither you get a bare instance. Idempotent: reuses a running
    instance if one exists, otherwise polls for GPU capacity, launches (auto-creating the
    filesystem if needed), sets up, and provisions. Re-run after a termination to recover.
    """
    return run_up(config_name=config_name, profile_csv=profile_csv)


@cli.command()
@click.option("--config", "-C", "config_name", required=True, help="Config name (the running instance to provision)")
@click.option("--profile", "-P", "profile_csv", required=True, help="Profile(s) to provision (comma-separated)")
def provision(config_name: str, profile_csv: str) -> None:
    """Provision profile(s) onto a config's already-running instance.

    Installs each profile's apps (recovering existing ones first) and runs its
    provisioning payload, without relaunching the machine. Use this to add a profile to
    a box that's already up, or to re-run a profile's provisioning.
    """
    return run_provision(config_name=config_name, profile_csv=profile_csv)


@cli.command()
@click.argument("hours", required=False, default=None, type=float)
@click.option("--off", is_flag=True, help="Disarm the timer entirely")
@click.option("--config", "-C", "config_name", required=True, help="Config name (the running instance to re-arm)")
def autoterminate(hours: float | None, off: bool, config_name: str) -> None:
    """Reset the instance's auto-terminate timer without a full 'up'.

    With no HOURS, re-arms to the config's auto_terminate_hours from now — a quick
    way to buy more time before the deadline (e.g. mid LoRA training). Pass HOURS
    to override this once, or --off to disarm the cap.

    \b
    Examples:
        cloudgpu autoterminate -C qwen-lora        # reset: config hours from now
        cloudgpu autoterminate 6 -C qwen-lora      # 6 hours from now, just this once
        cloudgpu autoterminate --off -C qwen-lora  # disarm the cap
    """
    return run_autoterminate(hours=hours, off=off, config_name=config_name)
