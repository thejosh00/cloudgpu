"""cloudgpu local.status_view: moved from cli.py (item 8.5)."""

from __future__ import annotations

import json
import subprocess
import sys

import click
from rich.console import Console
from rich.markup import escape

from cloudgpu.local import apps, display, liveness, pins, sync
from cloudgpu.local.provisioning import _recorded_profiles
from cloudgpu.local.targets import SSH_CONNECT_FAILED, _load_state, _overdue_for, _remote_run, _report_overdue, _resolve_target, _unreachable

console = Console()


def _status(host: str | None, config_name: str | None, *, as_json: bool) -> None:
    explicit_host = host
    host, persistent_dir = _resolve_target(host, config_name)
    doc: dict = {"config": config_name if not explicit_host else None, "host": host,
                 "persistent_dir": persistent_dir, "reachable": False, "detection": None, "apps": None,
                 "sync": None, "overdue": False, "auto_terminate_at": None, "unloadable_profiles": []}
    # Before the ssh, so it is said even if the instance can't be reached.
    overdue = False
    if config_name and not explicit_host:
        state = _load_state(config_name)
        overdue = bool(_report_overdue(config_name, state))
        _recorded_profiles(state, warn=True, unloadable=doc["unloadable_profiles"])
        doc.update(overdue=overdue, auto_terminate_at=_utc_iso(state.get("auto_terminate_at")))

    try:
        with console.status("Syncing remote tool..."):
            sync.sync_remote(host, persistent_dir)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        if isinstance(e, subprocess.CalledProcessError) and e.returncode != SSH_CONNECT_FAILED:
            raise
        if as_json:
            _print_json(doc)
        _unreachable(host)

    with console.status("Checking status..."):
        output = _remote_run(host, persistent_dir, "status")
        status_data = json.loads(output)

    if as_json:
        doc.update(reachable=True, detection=status_data.get("detection", {}), apps=status_data.get("apps", {}),
                   sync=status_data.get("sync"))
        _print_json(doc)
        if overdue:
            display.error(f"Instance is past its auto-terminate deadline (see above); run 'cloudgpu down -C {config_name}'.")
            sys.exit(1)
        return

    display.show_detection(status_data.get("detection", {}))
    display.show_status(status_data.get("apps", {}))
    _show_pins(status_data.get("apps", {}))
    if "sync" in status_data:
        _show_sync(status_data["sync"])
    if overdue:
        display.error(f"Instance is past its auto-terminate deadline (see above); run 'cloudgpu down -C {config_name}'.")
        sys.exit(1)


def _show_pins(apps: dict) -> None:
    """The pinned vs installed commit of each installed app (4.2), from the app records the
    instance reported and the local pins file. A pins file that can't be read is said, not fatal."""
    try:
        current = {pin.app: pin for pin in pins.show()}
    except pins.PinError as e:
        display.error(f"Can't compare commits to their pins: {escape(str(e))}")
        return
    display.show_pins(pins.pinned_vs_installed(apps, current))


# A last success older than this many intervals (or STALE_FLOOR_SECONDS, if longer) is stale.
STALE_INTERVALS = 3
STALE_FLOOR_SECONDS = 15 * 60


def _sync_stale_after(interval_minutes: object) -> int:
    """Seconds after which the last successful sync is stale. An unknown interval: the floor."""
    if isinstance(interval_minutes, bool) or not isinstance(interval_minutes, int) or interval_minutes < 1:
        return STALE_FLOOR_SECONDS
    return max(STALE_INTERVALS * interval_minutes * 60, STALE_FLOOR_SECONDS)


def _show_sync(info: dict) -> None:
    """The sync lines of `status`, from what the instance reported (only sent when installed).
    Stale (older than the threshold, or the timer not active) and never-succeeded each warn."""
    remote = escape(str(info.get("remote") or "an unknown remote"))
    interval = info.get("interval_minutes")
    every = f" every {interval} min" if isinstance(interval, int) else ""
    active = info.get("timer_active") is True
    display.info(f"Sync: to {remote}{every}, timer {'active' if active else '[red]not active[/red]'}")
    last, age = info.get("last_success"), info.get("age_seconds")
    if not isinstance(age, (int, float)) or not last:
        display.info("  Last successful sync: none yet")
        not_active = "The sync timer is not active and there is " if not active else "There is "
        display.warn(f"{not_active}no successful sync yet: work on the instance is only on the instance.")
        return
    ago = f"{_overdue_for(age)} ago"
    display.info(f"  Last successful sync: {escape(str(last))} ({ago})")
    if not active:
        display.warn(f"The sync timer is not active, so nothing more is uploaded; the last successful "
                     f"sync was {ago}: newer work is only on the instance.")
    elif age > _sync_stale_after(interval):
        display.warn(f"The last successful sync was {ago} (stale after "
                     f"{_overdue_for(_sync_stale_after(interval))}): newer work is only on the instance.")


def _cost_estimate(seconds: float | None, cents_per_hour: object) -> str:
    """Uptime x price, as an estimate ("~$1.23"); "?" when either is missing."""
    if seconds is None or isinstance(cents_per_hour, bool) or not isinstance(cents_per_hour, (int, float)):
        return "?"
    return f"~${seconds / 3600 * cents_per_hour / 100:.2f}"


def _number(value: object) -> float | None:
    return None if isinstance(value, bool) or not isinstance(value, (int, float)) else float(value)


def _lambda_created_at(inst: dict) -> float | None:
    """When Lambda says it created the instance (epoch seconds), if it says."""
    from datetime import datetime, timezone

    value = inst.get("created_at")
    if _number(value) is not None:
        return _number(value)
    if not isinstance(value, str) or not value:
        return None
    try:
        when = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).timestamp()


def _lambda_price(inst: dict | None) -> object:
    itype = (inst or {}).get("instance_type")
    return itype.get("price_cents_per_hour") if isinstance(itype, dict) else None


def _lambda_name(inst: dict | None, key: str) -> str | None:
    value = (inst or {}).get(key)
    return value.get("name") if isinstance(value, dict) else None


def _billing(inst: dict) -> bool:
    """Counted in the total: Lambda lists it, it isn't terminated, and it isn't on its way out."""
    return liveness.kind_in_listing(inst) is not liveness.Kind.GONE and inst.get("status") != "terminating"


def _utc_iso(epoch: object) -> str | None:
    """Epoch seconds as a UTC ISO time ("2026-01-02T03:04:05Z"), for `--json`; None if not a number."""
    from datetime import datetime, timezone

    seconds = _number(epoch)
    if seconds is None:
        return None
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _print_json(doc: object) -> None:
    """The one JSON document a `--json` command prints on stdout."""
    click.echo(json.dumps(doc, indent=2))


def _cost_dollars(seconds: float | None, cents_per_hour: object) -> float | None:
    """`_cost_estimate` as a number of dollars, for `--json`."""
    cents = _number(cents_per_hour)
    if seconds is None or cents is None:
        return None
    return round(seconds / 3600 * cents / 100, 4)
