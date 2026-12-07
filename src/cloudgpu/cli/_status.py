"""cloudgpu cli._status: moved from cli.py (item 8.5)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import click
from rich.markup import escape

from cloudgpu.local import configs, display, liveness
from cloudgpu.local import status_view, targets
from cloudgpu.cli._group import JSON_OPTION_HELP, cli
from cloudgpu.local.status_view import _billing, _cost_dollars, _cost_estimate, _lambda_created_at, _lambda_name, _lambda_price, _number, _print_json, _status, _utc_iso
from cloudgpu.local.targets import _overdue_for, _whole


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
    now = time.time()
    listing, why = liveness.list_once()
    by_id = {str(i.get("id")): i for i in listing or []}
    base = Path.cwd() / configs.CONFIGS_DIR
    names = sorted(p.stem for p in base.glob(f"*{configs.CONFIG_SUFFIX}")) if base.is_dir() else []

    rows: list[dict] = []
    facts: list[dict] = []  # each row's numbers, for --json (same order as rows)
    problems: list[str] = []
    overdue: list[str] = []
    recorded_ids: set[str] = set()
    total_cents, counted, unpriced = 0.0, 0, 0

    for name in names:
        row = {"config": name, "id": "-", "status": "-", "type": "-", "region": "-",
               "price": "-", "uptime": "-", "cost": "-", "guard": "-"}
        rows.append(row)
        fact = {"config": name, "id": None, "status": None, "type": None, "region": None,
                "price_cents_per_hour": None, "uptime_seconds": None, "cost_estimate_dollars": None,
                "auto_terminate_at": None, "auto_terminate_passed": False, "overdue": False,
                "state_error": None}
        facts.append(fact)
        try:
            state = configs.load_state(name)
        except configs.StateFileError as e:
            fact["state_error"] = f"{e.path}: {e.why}"
            row.update(id="?", status="can't read state file (below)")
            problems.append(f"Config '{name}': its state file {e.path} can't be used ({e.why}), so which "
                            f"instance it tracks is unknown. 'cloudgpu status -C {name}' says how to repair it.")
            continue
        instance_id = state.get("instance_id")
        if not instance_id:
            continue
        instance_id = str(instance_id)
        recorded_ids.add(instance_id)
        inst = by_id.get(instance_id)
        row["id"] = instance_id
        row["type"] = _lambda_name(inst, "instance_type") or state.get("instance_type") or "?"
        row["region"] = _lambda_name(inst, "region") or state.get("region") or "?"
        fact.update(id=instance_id, type=_lambda_name(inst, "instance_type") or state.get("instance_type"),
                    region=_lambda_name(inst, "region") or state.get("region"))
        if listing is None:
            kind = liveness.Kind.UNKNOWN
            row["status"] = "unknown"
            fact["status"] = "unknown"
        else:
            kind = liveness.kind_in_listing(inst)
            status = str((inst or {}).get("status"))
            row["status"] = {liveness.Kind.GONE: "gone", liveness.Kind.ALIVE: status}.get(kind, f"unknown ({status})")
            fact["status"] = {liveness.Kind.GONE: "gone", liveness.Kind.ALIVE: status}.get(kind, "unknown")
        if kind is liveness.Kind.GONE:
            continue
        cents = _lambda_price(inst)
        if _number(cents) is None:
            cents = state.get("price_cents_per_hour")
        launched = _number(state.get("launched_at"))
        up_for = max(0.0, now - launched) if launched is not None else None
        row["price"] = display.price(cents if _number(cents) is not None else None)
        row["uptime"] = _overdue_for(up_for) if up_for is not None else "? (no launched_at)"
        row["cost"] = _cost_estimate(up_for, cents)
        deadline = _number(state.get("auto_terminate_at"))
        fact.update(price_cents_per_hour=cents if _number(cents) is not None else None,
                    uptime_seconds=None if up_for is None else round(up_for),
                    cost_estimate_dollars=_cost_dollars(up_for, cents), auto_terminate_at=_utc_iso(deadline),
                    auto_terminate_passed=deadline is not None and deadline < now)
        if deadline is not None:
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(deadline))
            going = inst is not None and inst.get("status") == "terminating"
            if deadline >= now or going:
                row["guard"] = when
            elif kind is liveness.Kind.ALIVE:
                row["guard"] = f"OVERDUE ({_overdue_for(now - deadline)})"
                fact["overdue"] = True
                overdue.append(
                    f"Instance {instance_id} (config '{name}') is OVERDUE: its auto-terminate deadline passed "
                    f"{_overdue_for(now - deadline)} ago ({when}) and it is still billing. "
                    f"Run 'cloudgpu down -C {name}' to terminate it.")
            else:
                row["guard"] = f"{when}, passed: may be OVERDUE"
        if inst is not None and _billing(inst):
            if _number(cents) is None:
                unpriced += 1
            else:
                total_cents += float(cents)
                counted += 1

    strays = [i for i in listing or [] if str(i.get("id")) not in recorded_ids
              and liveness.kind_in_listing(i) is not liveness.Kind.GONE]
    for inst in strays:
        cents = _lambda_price(inst)
        created = _lambda_created_at(inst)
        up_for = max(0.0, now - created) if created is not None else None
        kind = liveness.kind_in_listing(inst)
        status = str(inst.get("status"))
        rows.append({
            "config": "(no config)", "id": str(inst.get("id")),
            "status": status if kind is liveness.Kind.ALIVE else f"unknown ({status})",
            "type": _lambda_name(inst, "instance_type") or "?", "region": _lambda_name(inst, "region") or "?",
            "price": display.price(cents if _number(cents) is not None else None),
            "uptime": _overdue_for(up_for) if up_for is not None else "? (not given by Lambda)",
            "cost": _cost_estimate(up_for, cents), "guard": "?",
        })
        facts.append({
            "config": None, "id": str(inst.get("id")),
            "status": status if kind is liveness.Kind.ALIVE else "unknown",
            "type": _lambda_name(inst, "instance_type"), "region": _lambda_name(inst, "region"),
            "price_cents_per_hour": cents if _number(cents) is not None else None, "uptime_seconds": None if up_for is None else round(up_for),
            "cost_estimate_dollars": _cost_dollars(up_for, cents), "auto_terminate_at": None,
            "auto_terminate_passed": False, "overdue": False, "state_error": None,
        })
        if _billing(inst):
            if _number(cents) is None:
                unpriced += 1
            else:
                total_cents += float(cents)
                counted += 1

    if listing is None:
        total = "Total running cost: unknown, as Lambda's instance list wasn't read."
    else:
        total = (f"Total running cost: {display.price(total_cents)} across {counted} instance(s) "
                 "Lambda lists as running")
        total += f", plus {unpriced} with no price." if unpriced else "."
    if as_json:
        _print_json({
            "rows": facts,
            "total_cents_per_hour": None if listing is None else _whole(total_cents),
            "unpriced_count": None if listing is None else unpriced,
            "lambda_reachable": listing is not None,
            "lambda_error": why if listing is None else None,
            "problems": problems,
            "overdue": overdue,
        })
    else:
        display.show_ls(rows, total, configs_dir=str(base), strays=bool(strays))
    for problem in problems:
        display.error(escape(problem))
    for line in overdue:
        display.error(escape(line))
    if listing is None:
        display.error(escape(f"Lambda couldn't be asked, so the status of each instance is unknown: {why}"))
        sys.exit(1)
