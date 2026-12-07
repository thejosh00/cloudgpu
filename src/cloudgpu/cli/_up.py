"""cloudgpu cli._up: moved from cli.py (item 8.5)."""

from __future__ import annotations

import sys
import time

import click
from rich.console import Console
from rich.markup import escape

from cloudgpu.local import apps, config, configs, display, sync
from cloudgpu.cli._group import cli
from cloudgpu.local.provisioning import _clear_reprovision, _config_profiles, _configure_auto_terminate, _each_once, _parse_profiles, _provision_profiles, _recorded_profiles, _recover_recorded, _reprovision
from cloudgpu.local.targets import _load_state, _report_overdue
from cloudgpu.local.up_flow import _step_done, _up_locked

console = Console()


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
    try:
        cfg = configs.load_config(config_name)
    except config.ConfigError as e:
        raise click.UsageError(str(e)) from e
    # All loaded here, before the lock and any Lambda call: a typo must not launch a machine.
    profile_list = _each_once(_config_profiles(cfg) + _parse_profiles(profile_csv))

    # One `up` per config at a time on this computer, so two can't both launch. Refuse rather
    # than wait: the other may be polling for capacity for hours.
    try:
        lock = configs.hold_up_lock(config_name)
    except configs.UpLocked as e:
        display.error(
            f"Another 'cloudgpu up -C {escape(config_name)}' is already running on this computer "
            f"(it holds {escape(str(e.path))}), so not starting a second one. "
            "Let it finish, or stop it first."
        )
        sys.exit(1)
    with lock:
        try:
            _up_locked(config_name, cfg, profile_list)
        except BaseException:
            _step_done(stopped=True)
            raise
        _step_done()


@cli.command()
@click.option("--config", "-C", "config_name", required=True, help="Config name (the running instance to provision)")
@click.option("--profile", "-P", "profile_csv", required=True, help="Profile(s) to provision (comma-separated)")
def provision(config_name: str, profile_csv: str) -> None:
    """Provision profile(s) onto a config's already-running instance.

    Installs each profile's apps (recovering existing ones first) and runs its
    provisioning payload, without relaunching the machine. Use this to add a profile to
    a box that's already up, or to re-run a profile's provisioning.
    """
    try:
        configs.load_config(config_name)  # validate the config exists
    except config.ConfigError as e:
        raise click.UsageError(str(e)) from e
    profile_list = _parse_profiles(profile_csv)
    if not profile_list:
        raise click.UsageError("Pass at least one profile with --profile.")

    state = _load_state(config_name)
    host, persistent_dir = state.get("host"), state.get("persistent_dir")
    if not host or not persistent_dir:
        raise click.UsageError(
            f"Config '{config_name}' has no running instance. Run "
            f"'cloudgpu up --config {config_name}' first."
        )

    with console.status("Syncing remote tool..."):
        sync.sync_remote(host, persistent_dir)
    # As `up` does: also provision the recorded profiles that use an app a venv rebuild marked,
    # and clear the marks only once all of them were provisioned again.
    _recorded_profiles(state, warn=True)
    known = _recover_recorded(host, persistent_dir)
    redo, marked = _reprovision(config_name, state, known, profile_list)
    app_list = _provision_profiles(config_name, state, host, persistent_dir, profile_list + redo, known)
    _clear_reprovision(host, persistent_dir, marked)
    names = ", ".join(p["name"] for p in profile_list + redo)
    display.success(f"Provisioned {names} onto '{config_name}'.")
    ports = apps.app_ports(app_list)
    for p in ports:
        display.info(f"  http://localhost:{p}   (cloudgpu forward -C {config_name})")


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
    if off and hours is not None:
        raise click.UsageError("Pass either HOURS or --off, not both.")
    try:
        cfg = configs.load_config(config_name)
    except config.ConfigError as e:
        raise click.UsageError(str(e)) from e
    state = _load_state(config_name)
    if not state.get("host") or not state.get("persistent_dir"):
        raise click.UsageError(f"No tracked instance for config '{config_name}'; run 'cloudgpu up' first.")
    _report_overdue(config_name, state)  # reports only; a new deadline is about to be set

    if off:
        hours = 0.0
    elif hours is None:
        hours = float(cfg.get("auto_terminate_hours") or 0)
        if hours <= 0:
            raise click.UsageError(
                "auto_terminate_hours is not set in the config; pass HOURS "
                "explicitly (or --off to disarm)."
            )

    deadline = _configure_auto_terminate(
        {**cfg, "auto_terminate_hours": hours},
        state["host"], state.get("instance_id"), state["persistent_dir"],
    )
    if deadline is not None:
        state["auto_terminate_at"] = deadline
        configs.save_state(config_name, state)
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(deadline))
        display.success(f"Auto-terminate armed: instance terminates at {when} ({hours:g}h from now).")
    elif hours > 0:
        # _configure_auto_terminate already explained why arming was skipped
        # (missing instance id or API key); an asked-for cap must not fail quietly.
        sys.exit(1)
    else:
        state.pop("auto_terminate_at", None)
        configs.save_state(config_name, state)
        display.success("Auto-terminate disarmed.")
