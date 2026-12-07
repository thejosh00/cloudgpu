"""cloudgpu local.rearm: the logic behind `cloudgpu autoterminate` (moved from cli/ in item 8.5)."""

from __future__ import annotations

import sys
import time
import click
from cloudgpu.local import config, configs, display
from cloudgpu.local.provisioning import _configure_auto_terminate
from cloudgpu.local.targets import _load_state, _report_overdue


def run_autoterminate(hours: float | None, off: bool, config_name: str) -> None:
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
