"""cloudgpu cli._down: moved from cli.py (item 8.5)."""

from __future__ import annotations

import sys

import click
from rich.markup import escape

from cloudgpu.local import config, configs, display, lambda_api, liveness
from cloudgpu.cli._group import cli
from cloudgpu.local.down_flow import DOWN_CONFIRM_POLL_SECONDS, DOWN_CONFIRM_SECONDS, _delete_filesystem_when_free, _final_sync, _find_filesystem, _wait_terminated
from cloudgpu.local.provisioning import _stop_unchanged
from cloudgpu.local.targets import _api_call, _load_state, _report_overdue


@cli.command()
@click.option("--config", "-C", "config_name", required=True, help="Config name (the instance to tear down)")
@click.option("--delete-filesystem", is_flag=True, help="Also delete the persistent filesystem (DESTROYS its data)")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompts")
@click.option("--skip-sync", is_flag=True,
              help="With [sync]: terminate without the final sync (work since the last sync is lost)")
def down(config_name: str, delete_filesystem: bool, yes: bool, skip_sync: bool) -> None:
    """Terminate a config's instance. Keeps the filesystem unless --delete-filesystem.

    Without --delete-filesystem the data persists, so 'cloudgpu up' brings the machine
    back later. With it, the instance is terminated and the filesystem (and all its data)
    is permanently deleted. With [sync] in the config, a final sync to the bucket runs
    first; if it fails, nothing is terminated unless you say so (with -y: --skip-sync).
    """
    try:
        cfg = configs.load_config(config_name)
    except config.ConfigError as e:
        raise click.UsageError(str(e)) from e

    name = cfg["name"]
    filesystem = cfg["filesystem"]
    state = _load_state(config_name)
    _report_overdue(config_name, state)  # reports only; this `down` is about to fix it

    # Find the instance: tracked id, or whatever is mounting the filesystem.
    instance_id = state.get("instance_id")
    already_terminating = False
    already_gone = False
    found: dict = {}
    if instance_id:
        # Read it first: terminating an id Lambda has lost fails, and would keep the stale id forever.
        read = liveness.read_instance(instance_id)
        if read.kind is liveness.Kind.UNKNOWN:
            _stop_unchanged(read.detail)
        already_gone = read.kind is liveness.Kind.GONE
        if read.kind is liveness.Kind.ALIVE:
            found = read.instance or {}
    else:
        mounting = liveness.find_mounting(filesystem)
        if mounting.kind is liveness.Kind.UNKNOWN:
            _stop_unchanged(mounting.detail)
        if mounting.kind is liveness.Kind.ALIVE:
            found = mounting.instance or {}
            instance_id = found.get("id")
            already_terminating = found.get("status") == "terminating"

    # Confirm (a single, appropriately-scoped prompt).
    if not yes:
        if delete_filesystem:
            click.confirm(
                f"Terminate config '{name}' AND permanently delete filesystem "
                f"'{filesystem}' and all its data?",
                abort=True,
            )
        elif instance_id and not already_terminating and not already_gone:
            click.confirm(
                f"Terminate instance {instance_id} for config '{name}'? "
                f"(filesystem '{filesystem}' is kept)",
                abort=True,
            )

    # The final sync: after the confirmation, before anything is terminated or cleared.
    sync_cfg = cfg.get("sync")
    if sync_cfg:
        if not instance_id or already_gone or already_terminating:
            display.info("No instance to sync from, so no final sync was possible.")
        elif skip_sync:
            display.warn("Final sync skipped (--skip-sync): work since the last sync is not in the bucket.")
        else:
            host = state.get("host") or (f"ubuntu@{found['ip']}" if found.get("ip") else None)
            persistent_dir = state.get("persistent_dir") or f"/lambda/nfs/{filesystem}"
            try:
                ok, why = _final_sync(config_name, sync_cfg, host, persistent_dir)
            except KeyboardInterrupt:
                display.error(
                    f"Interrupted during the final sync: nothing was terminated or deleted, instance "
                    f"{instance_id} is still running and billing, and config '{config_name}' still tracks it "
                    f"(its sync timer may be stopped until the next 'cloudgpu up -C {config_name}')."
                )
                sys.exit(130)
            if not ok:
                display.error(escape(f"The final sync to {sync_cfg['remote']} failed: {why}"))
                still = (f"Nothing was terminated or deleted. Instance {instance_id} is still running and billing; "
                         f"config '{config_name}' still tracks it.")
                if yes:
                    display.error(f"{still} 'cloudgpu down -C {config_name} -y --skip-sync' terminates it "
                                  "without a final sync.")
                    sys.exit(1)
                if not click.confirm("Terminate anyway, without the work since the last successful sync?",
                                     default=False):
                    display.error(f"{still} 'cloudgpu down -C {config_name}' tries again; "
                                  f"'--skip-sync' terminates it without a final sync.")
                    sys.exit(1)

    if already_gone:
        display.info(f"Instance {instance_id} is already gone; clearing it from this config.")
    elif already_terminating:
        display.info(f"Instance {instance_id} is already terminating.")
    elif instance_id:
        _api_call(lambda_api.terminate_instances, [instance_id])
        display.success(f"Termination requested for {instance_id}.")
        # Forget the instance only once Lambda shows it going: a request that didn't take
        # would otherwise leave a billing instance this config no longer knows about.
        pace = lambda_api.pace()
        if not _wait_terminated(instance_id, timeout=DOWN_CONFIRM_SECONDS / pace, poll=DOWN_CONFIRM_POLL_SECONDS / pace,
                                going=True):
            display.error(
                f"Lambda accepted the request, but instance {instance_id} is still listed as running after "
                f"{DOWN_CONFIRM_SECONDS}s and may still be billing. Nothing was cleared: config '{config_name}' "
                f"still tracks it. Run 'cloudgpu down -C {config_name}' again, or check it with "
                "'cloudgpu lambda instances'."
            )
            sys.exit(1)
    else:
        display.info("No running instance for this config.")
    configs.clear_state(config_name)

    if not delete_filesystem:
        return

    fs = _find_filesystem(config_name, filesystem)
    if not fs:
        display.info(f"Filesystem '{filesystem}' not found; nothing to delete.")
        return
    # Lambda refuses to delete a filesystem an instance still mounts, so ask as soon as the
    # instance is going and keep asking while it says "in use" (3.12): Lambda can keep an
    # instance 'terminating' for over 15 minutes yet accept the delete after about 5.
    _delete_filesystem_when_free(config_name, filesystem, fs.get("id"),
                                 instance_id if instance_id and not already_gone else None)
