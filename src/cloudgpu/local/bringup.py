"""cloudgpu local.bringup: the logic behind `cloudgpu up` and `cloudgpu provision` (moved from cli/ in item 8.5)."""

from __future__ import annotations

import sys
import click
from rich.console import Console
from rich.markup import escape
from cloudgpu.local import apps, config, configs, display, sync
from cloudgpu.local.provisioning import _app_union, _clear_reprovision, _config_profiles, _each_once, _parse_profiles, _provision_profiles, _recorded_profiles, _recover_recorded, _reprovision
from cloudgpu.local.targets import _load_state
from cloudgpu.local.up_flow import _step_done, _up_locked, _up_stopped

console = Console()


def run_up(config_name: str, profile_csv: str | None) -> None:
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
        except BaseException as stop:
            _up_stopped(config_name, stop)
            raise
        _step_done()


def run_provision(config_name: str, profile_csv: str) -> None:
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
    known = _recover_recorded(host, persistent_dir, _app_union(profile_list))
    redo, marked = _reprovision(config_name, state, known, profile_list)
    app_list = _provision_profiles(config_name, state, host, persistent_dir, profile_list + redo, known)
    _clear_reprovision(host, persistent_dir, marked)
    names = ", ".join(p["name"] for p in profile_list + redo)
    display.success(f"Provisioned {names} onto '{config_name}'.")
    ports = apps.app_ports(app_list)
    for p in ports:
        display.info(f"  http://localhost:{p}   (cloudgpu forward -C {config_name})")
