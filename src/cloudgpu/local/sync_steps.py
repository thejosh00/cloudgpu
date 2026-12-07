"""cloudgpu local.sync_steps: moved from cli.py (item 8.5)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from typing import NoReturn

from rich.markup import escape

from cloudgpu.local import apps, config, display, profiles, ssh, sync
from cloudgpu.local.provisioning import _app_union, _config_ports, _each_once, _recorded_profiles
from cloudgpu.local.targets import _remote_cmd, _remote_run


# Where the two files of a sync setup land in ubuntu's home; the remote setup deletes both.
SYNC_KEY_TRANSFER = ".cloudgpu-rclone.conf"
SYNC_REQUEST_TRANSFER = ".cloudgpu-datasync.json"


def _plan_sync(cfg: dict, state: dict, profile_list: list[dict]) -> dict | None:
    """What this `up` will ask the instance to sync, or None without ``[sync]``. Local only.

    Run before `up` launches or changes anything: with ``[sync]``, the bucket key must be in the
    person's rclone config under the remote's name, and every path must stay inside the
    persistent dir (the instance would refuse it anyway, after the launch). The paths are
    ``apps.sync_paths`` for the config, this `up`'s profiles and the ones the state file records
    as already provisioned, and those profiles' apps. Nothing from the key file is kept or shown.
    """
    sync_cfg = cfg.get("sync")
    if not sync_cfg:
        return None
    try:
        profiles.rclone_remote_section(sync_cfg["remote"])
    except config.ConfigError as e:
        display.error(escape(f"{e} Nothing was launched or changed."))
        sys.exit(1)
    # A recorded profile that won't load was named at the start of `up`.
    in_play = _each_once(list(profile_list) + _recorded_profiles(state, warn=False))
    paths = apps.sync_paths(cfg, _app_union(in_play), in_play)
    for path in paths:
        if path.startswith(("/", "~")) or ".." in path.split("/"):
            display.error(escape(
                f"The sync path '{path}' must be a relative path inside the persistent dir "
                "(no leading '/', no '~', no '..'). Nothing was launched or changed."
            ))
            sys.exit(1)
    return {"remote": sync_cfg["remote"], "paths": paths, "interval_minutes": sync_cfg["interval_minutes"]}


def _stop_sync_failed(config_name: str, runtime: dict, what: str, e: Exception) -> NoReturn:
    """Sync the person asked for must never be silently absent: stop, and say what is billing."""
    display.error(
        f"{what}: {escape(str(e))}\n"
        f"Instance {runtime.get('instance_id') or '?'} is still running and billing. "
        f"'cloudgpu down -C {config_name}' stops it; 'cloudgpu up -C {config_name}' tries again."
    )
    sys.exit(1)


def _install_sync(config_name: str, runtime: dict, persistent_dir: str, plan: dict) -> None:
    """Put the bucket key, the path list and the sync units in place on the instance. Starts nothing.

    Only the remote's own section of the person's rclone config travels, as file content over
    the rsync stream (never a command line or an environment variable); the remote setup moves
    it to root-only storage and deletes the transferred copy whether or not it worked. The local
    temporary copy is mode 600 in a private temp dir and is removed whatever happens.
    """
    host = runtime["host"]
    display.info(f"Setting up sync to {escape(plan['remote'])} ({len(plan['paths'])} paths, "
                 f"every {plan['interval_minutes']} minutes)...")
    try:
        with tempfile.TemporaryDirectory(prefix="cloudgpu-sync-") as tmp:
            key_path = os.path.join(tmp, "rclone.conf")
            fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(profiles.rclone_remote_section(plan["remote"]))
            request_path = os.path.join(tmp, "datasync.json")
            with open(request_path, "w") as f:
                json.dump(plan, f)
            sync.copy_file(request_path, host, SYNC_REQUEST_TRANSFER)
            sync.copy_file(key_path, host, SYNC_KEY_TRANSFER)
        _remote_run(host, persistent_dir, "datasync",
                    ["setup", f"--key-file {SYNC_KEY_TRANSFER}", f"--spec-file {SYNC_REQUEST_TRANSFER}"])
    except (ssh.SSHError, subprocess.SubprocessError, OSError, config.ConfigError) as e:
        _stop_sync_failed(config_name, runtime, "Could not set up the bucket sync", e)


# A restore of real datasets can take hours; the instance bounds it (datasync_setup's
# RESTORE_WAIT_SECONDS: the six-hour run limit plus five minutes), and this waits a little longer.
RESTORE_SSH_TIMEOUT = 6 * 60 * 60 + 600


def _restore_from_bucket(config_name: str, runtime: dict, persistent_dir: str, plan: dict) -> None:
    """Bring the declared paths down from the bucket if this filesystem has not been restored
    (the instance decides, and says so). Before the timer and before any service starts.

    What the remote tool says goes to stderr; it is shown here, on success and on failure,
    in place of the ssh command line. The bucket key is never in it: the remote tool passes
    rclone the key file's path only.
    """
    remote = escape(plan["remote"])
    display.info(f"Restoring from {remote} if this filesystem has not been restored yet "
                 "(a first restore of large files can take a long time)...")
    try:
        result = ssh.ssh_run(runtime["host"], _remote_cmd(persistent_dir, "datasync", ["restore"]),
                             timeout=RESTORE_SSH_TIMEOUT)
    except (ssh.SSHError, subprocess.SubprocessError, OSError) as e:
        _stop_sync_failed(config_name, runtime, f"Could not restore from {plan['remote']}", e)
    said = [line.removeprefix(">>> ").removeprefix("error: ").strip()
            for line in result.stderr.splitlines() if line.strip()]
    if not result.ok:
        why = "\n".join(said) or f"the remote restore exited {result.returncode} and said nothing"
        _stop_sync_failed(config_name, runtime, f"Could not restore from {plan['remote']}",
                          RuntimeError(f"{why}\n{_restore_failed_after(config_name)}"))
    for line in said:
        display.info(escape(line))


def _restore_failed_after(config_name: str) -> str:
    """What is true after the instance said its restore failed. The instance itself said what
    it did with the timer (stopped and left off, or left off); this says what that means. On
    an instance that was already running, its apps were running before this `up` and still are:
    `up` stops before it recovers or starts any app."""
    return (f"Sync is not running for this instance. 'cloudgpu up -C {config_name}' with a working "
            "bucket key restores and starts it. App services were left as they were: nothing "
            "was started or stopped.")


def _start_sync_timer(config_name: str, runtime: dict, persistent_dir: str) -> None:
    """Start (or keep running) the sync timer that `_install_sync` put in place."""
    try:
        _remote_run(runtime["host"], persistent_dir, "datasync", ["start"])
    except (ssh.SSHError, subprocess.SubprocessError, OSError) as e:
        _stop_sync_failed(config_name, runtime, "Could not start the bucket sync timer", e)
    display.info("Sync timer running.")


def _remove_sync(config_name: str, runtime: dict, persistent_dir: str) -> None:
    """The config has no ``[sync]``: take timer, units and key off the instance (quiet if none)."""
    try:
        _remote_run(runtime["host"], persistent_dir, "datasync", ["remove"])
    except (ssh.SSHError, subprocess.SubprocessError, OSError) as e:
        _stop_sync_failed(config_name, runtime, "Could not remove the bucket sync", e)


def _verify_services(config_name: str, runtime: dict, persistent_dir: str, services: list[str],
                     *, settled: bool) -> None:
    """Stop `up` unless every expected service is running, as systemd on the instance reports it.

    The remote `verify` reads systemd (it never goes by the restart's exit code) with the test
    install and recover use: active, running, and not restarted across a settle. ``settled``:
    recovery confirmed these same services a moment ago and `up` hasn't restarted them since, so
    one look is enough; after `up`'s own restart (even a failed one) they get the full settle.
    A check that can't be made is a failure. Changes nothing: not the state file, not the instance.
    """
    if not services:
        display.info("No service apps on this machine, so nothing to verify.")
        return
    names = ", ".join(services)
    display.info(f"Checking that {names} {'is' if len(services) == 1 else 'are'} running...")
    args = [f"--service {s}" for s in services] + (["--settle 0"] if settled else [])
    try:
        result = ssh.ssh_run(runtime["host"], _remote_cmd(persistent_dir, "verify", args), timeout=300)
        if not result.ok:
            raise ValueError(f"the check exited {result.returncode}: {result.stderr.strip()[-500:]}")
        reported = {s["name"]: s for s in json.loads(result.stdout)["services"]}
    except (ValueError, KeyError, TypeError, OSError, ssh.subprocess.SubprocessError) as e:
        display.error(f"Couldn't check whether {names} {'is' if len(services) == 1 else 'are'} "
                      f"running, and unknown is not running: {escape(str(e) or type(e).__name__)}")
        _stop_not_verified(config_name, runtime)
    unknown = {"ok": False, "active": "unknown", "sub": "unknown", "restarts": "unknown",
               "journal": "(the check didn't report this service)"}
    failed = [s for s in services if reported.get(s, unknown).get("ok") is not True]
    if not failed:
        display.info(f"  running: {names}")
        return
    for s in failed:
        r = {**unknown, **reported.get(s, {})}
        display.error(
            f"Service '{s}' is not running: {escape(str(r['active']))}/{escape(str(r['sub']))}, "
            f"restarts: {escape(str(r['restarts']))}. Last journal lines:\n{escape(str(r['journal']))}"
        )
    display.error(f"Config '{escape(config_name)}' is not up: {len(failed)} of {len(services)} "
                  f"expected service(s) not running ({', '.join(failed)}).")
    _stop_not_verified(config_name, runtime)


def _stop_not_verified(config_name: str, runtime: dict) -> NoReturn:
    """Verify failed: nothing is forgotten or terminated, so say what is still billing."""
    display.error(
        f"Instance {runtime.get('instance_id') or '?'} is still running and billing. "
        f"'cloudgpu down -C {config_name}' stops it; 'cloudgpu up -C {config_name}' tries again."
    )
    sys.exit(1)


def _report_up(config_name: str, runtime: dict, persistent_dir: str, app_list: list[str]) -> None:
    """Print final status + how to reach the machine + billing reminder."""
    output = _remote_run(runtime["host"], persistent_dir, "status")
    data = json.loads(output)
    display.show_detection(data.get("detection", {}))
    display.show_status(data.get("apps", {}))

    provisioned = runtime.get("provisioned_profiles") or []
    prof_note = f" (profiles: {escape(', '.join(provisioned))})" if provisioned else ""
    display.success(f"Config '{config_name}' is up{prof_note}.")
    display.info(
        f"  GPU: {runtime.get('instance_type') or '?'}   Region: {runtime.get('region') or '?'}"
        f"   IP: {runtime.get('ip') or '?'}   Price: {display.price(runtime.get('price_cents_per_hour'))}"
    )
    display.info(f"  Instance: {runtime.get('instance_id') or '?'}   Filesystem: {runtime.get('filesystem')}")
    ports = apps.app_ports(app_list)
    if ports:
        display.info(f"Apps run as services on the instance. Reach them:  cloudgpu forward -C {config_name}")
        for p in ports:
            display.info(f"  http://localhost:{p}")
    else:
        display.info(f"Bare machine (no apps). SSH in with:  cloudgpu ssh -C {config_name}")
    # Profile-declared ports have no service behind them — they're forwarded for
    # whatever the profile installs and you start yourself (e.g. imgv).
    extra = [p for p in _config_ports(config_name) if p not in ports]
    if extra:
        display.info(
            f"Profile ports forwarded on demand ({', '.join(str(p) for p in extra)}):  "
            f"cloudgpu forward -C {config_name}"
        )
    if runtime.get("instance_id"):
        display.warn(
            "Billing per hour while running. Tear down with 'cloudgpu down' (keeps the "
            "filesystem; 'cloudgpu up' brings it back), or 'cloudgpu down --delete-filesystem' "
            "to remove the data too."
        )
        if runtime.get("auto_terminate_at"):
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(runtime["auto_terminate_at"]))
            display.info(f"  Auto-terminate: {when} ('cloudgpu autoterminate -C {config_name}' to reset/extend)")
        else:
            display.info(
                "  Tip: set auto_terminate_hours in the config to cap billing "
                "if you forget 'cloudgpu down'."
            )
