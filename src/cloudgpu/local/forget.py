"""cloudgpu local.forget: the logic behind `cloudgpu forget` (0.3-fix2).

When Lambda's per-id read keeps saying an instance is alive while its instance list doesn't have it
(seen 2026-12-09), `up` and `down` stop on UNKNOWN for ever (I37) and the config's saved instance never
clears. `forget` shows the person both reads and, unless the list has the instance or can't be read,
clears it from the config's local state once they confirm. It only reads Lambda: it never terminates,
deletes a filesystem or launches.
"""

from __future__ import annotations

import sys

import click
from rich.markup import escape

from cloudgpu.local import config, configs, display, lambda_api, liveness
from cloudgpu.local.targets import _hold_up_lock_or_refuse, _load_state


def _first_line(e: BaseException) -> str:
    return (str(e).splitlines() or [type(e).__name__])[0]


def _per_id_said(instance_id: str) -> str:
    """What one per-id read said, in words. Never raises for a Lambda failure."""
    try:
        inst = lambda_api.get_instance(instance_id)
    except lambda_api.LambdaAPIError as e:
        if e.status == 404 and e.code == liveness.NOT_FOUND_CODE:
            return "not found"
        return f"couldn't be read: {_first_line(e)}"
    except lambda_api.LambdaReplyLost as e:
        return f"couldn't be read: {_first_line(e)}"
    if not isinstance(inst, dict):
        return "couldn't be read: Lambda's reply wasn't an instance"
    ip = inst.get("ip")
    return f"status '{inst.get('status')}'" + (f" with ip {ip}" if ip else ", no ip")


def run_forget(config_name: str, yes: bool) -> None:
    try:
        cfg = configs.load_config(config_name)
    except config.ConfigError as e:
        raise click.UsageError(str(e)) from e

    # Held for the whole command: never clear the state under a running `up` (R49).
    with _hold_up_lock_or_refuse(config_name, "forget"):
        _forget_locked(config_name, cfg, yes)


def _forget_locked(config_name: str, cfg: dict, yes: bool) -> None:
    name = cfg["name"]

    state = _load_state(config_name)  # an unusable state file stops here, unchanged
    instance_id = state.get("instance_id")
    if not instance_id:
        display.info(f"Config '{name}' has no saved instance; nothing to forget. Nothing was changed.")
        return

    # Each read once: this shows what Lambda says, it doesn't wait for Lambda to make up its mind.
    per_id = _per_id_said(instance_id)
    instances, why = liveness.list_once()
    display.info(escape(f"Instance {instance_id}, saved by config '{name}':"))
    display.info(escape(f"  reading the instance: {per_id}"))
    if instances is None:
        display.info(escape(f"  the instance list: couldn't be read: {why}"))
        display.error(
            f"The instance list couldn't be read, so nothing shows that instance {escape(instance_id)} is gone. "
            f"Nothing was changed. Try again later, or look with 'cloudgpu lambda instances'."
        )
        sys.exit(1)
    listed = next((i for i in instances if i.get("id") == instance_id), None)
    if listed is None:
        display.info("  the instance list doesn't have it")
    else:
        ip = listed.get("ip")
        display.info(escape(f"  the instance list: status '{listed.get('status')}'"
                            + (f" with ip {ip}" if ip else ", no ip")))
    if listed is not None and listed.get("status") == "terminated":
        # Refused too, whatever the status: forget acts only once Lambda drops the id from its list.
        display.error(
            f"Lambda's instance list still has instance {escape(instance_id)}, as 'terminated'. Not forgetting it "
            "while Lambda still lists it; once Lambda drops it from the list, 'cloudgpu forget "
            f"-C {escape(config_name)}' will go ahead. Nothing was changed."
        )
        sys.exit(1)
    if listed is not None:
        display.error(
            f"Lambda's instance list still has instance {escape(instance_id)}, so it may be running and billing. "
            f"Not forgetting it: 'cloudgpu down -C {escape(config_name)}' stops it. Nothing was changed."
        )
        sys.exit(1)

    display.warn(
        f"If instance {escape(instance_id)} is in fact still alive, it will keep billing and config "
        f"'{escape(name)}' will no longer know about it: no 'cloudgpu down -C {escape(config_name)}' will stop it. "
        "Forgetting asks Lambda for nothing; it only clears the instance from this config."
    )
    if not yes and not click.confirm(f"Forget instance {instance_id} for config '{name}'?", default=False):
        display.info("Nothing was changed.")
        sys.exit(1)
    configs.clear_state(config_name)
    display.success(f"Forgot instance {escape(instance_id)}: config '{escape(name)}' no longer tracks it.")
