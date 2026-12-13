"""cloudgpu local.targets: moved from cli.py (item 8.5)."""

from __future__ import annotations

import json
import sys
import time
from typing import NoReturn

import click
from rich.console import Console
from rich.markup import escape

from cloudgpu.local import config, configs, display, lambda_api, liveness, ssh, sync

console = Console()


def _hold_up_lock_or_refuse(config_name: str, command: str):
    """Take the config's up lock for `down` or `forget` (R49), or refuse with exit 1 if an `up` holds it.

    The same lock `up` holds (bringup.run_up), taken without waiting: a running `up` may be polling
    for capacity for hours, and clearing the state under it lets it launch an instance nothing tracks.
    """
    try:
        return configs.hold_up_lock(config_name)
    except configs.UpLocked as e:
        pid = f"pid {e.pid}" if e.pid else "pid unknown"
        display.error(
            f"A 'cloudgpu up -C {escape(config_name)}' is running for this config ({pid}; it holds "
            f"{escape(str(e.path))}), so not running '{command}'. Stop it first. Nothing was changed."
        )
        sys.exit(1)


def _whole(value: float | None) -> float | int | None:
    """A number for `--json`, as an int when it is whole (75, not 75.0)."""
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _remote_cmd(persistent_dir: str, command: str, extra_args: list[str] | None = None) -> str:
    """Build the SSH command string to invoke the remote tool."""
    cloudgpu_dir = f"{persistent_dir}/cloudgpu"
    cmd_parts = [
        f"PYTHONPATH={cloudgpu_dir}",
        "python3 -m remote",
        f"--persistent-dir {persistent_dir}",
        command,
    ]
    if extra_args:
        cmd_parts.extend(extra_args)
    return " ".join(cmd_parts)


def _remote_run(host: str, persistent_dir: str, command: str, extra_args: list[str] | None = None) -> str:
    """Run a remote command via the synced tool and return stdout."""
    full_cmd = _remote_cmd(persistent_dir, command, extra_args)
    result = ssh.ssh_run(host, full_cmd, check=True, timeout=1200)
    return result.stdout


def _load_state(config_name: str) -> dict:
    """The config's state, or stop: a state file that can't be used is reported, never read as
    "no instance" (which would let `up` launch a second machine and `down` find nothing)."""
    try:
        return configs.load_state(config_name)
    except configs.StateFileError as e:
        display.error(escape(str(e)))
        sys.exit(1)


def _overdue_for(seconds: float) -> str:
    minutes = int(seconds // 60)
    if minutes < 1:
        return "under a minute"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m"


def _report_overdue(config_name: str, state: dict) -> bool:
    """Say so on stderr if the instance has outlived its auto-terminate deadline. True if it has.

    The cap is enforced only by a timer on the instance; when that fails, nothing else notices.
    This only reports: it terminates nothing and changes no state. No Lambda call is made unless
    the saved deadline has passed.
    """
    deadline = state.get("auto_terminate_at")
    instance_id = state.get("instance_id")
    if not instance_id or isinstance(deadline, bool) or not isinstance(deadline, (int, float)):
        return False
    late = time.time() - deadline
    if late <= 0:
        return False
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(deadline))
    read = liveness.read_instance(instance_id)
    if read.kind is liveness.Kind.UNKNOWN:
        display.error(
            f"The auto-terminate deadline for config '{escape(config_name)}' passed {_overdue_for(late)} ago "
            f"({when}), and the state of instance {escape(str(instance_id))} couldn't be read: it may still be "
            f"running and billing.\n{escape(read.detail)}\n"
            f"Check it with 'cloudgpu lambda instances', or run 'cloudgpu down -C {escape(config_name)}'."
        )
        return False
    if read.kind is liveness.Kind.GONE or read.instance.get("status") == "terminating":
        return False
    status = str(read.instance.get("status"))
    display.error(
        f"Instance {escape(str(instance_id))} is OVERDUE: its auto-terminate deadline passed "
        f"{_overdue_for(late)} ago ({when}) and it is still '{escape(status)}', "
        f"so the cap on the instance did not work and it is still billing. "
        f"Run 'cloudgpu down -C {escape(config_name)}' to terminate it."
    )
    return True


NO_CONFIG = "No config given. Pass -C <config> (run 'cloudgpu ls' to see your configs)."


def _resolve_target(config_name: str | None) -> tuple[str, str]:
    """Resolve the (host, persistent_dir) of the config's instance, from its configs/<name>.state.json.

    Every command acts on a config: with none given this stops with a usage error naming -C.
    """
    if not config_name:
        raise click.UsageError(NO_CONFIG)
    try:
        configs.find_config(config_name)  # validate it exists
    except config.ConfigError as e:
        raise click.UsageError(str(e)) from e
    state = _load_state(config_name)
    if state.get("host") and state.get("persistent_dir"):
        return state["host"], state["persistent_dir"]
    if state.get("instance_id") and not state.get("host"):
        raise click.UsageError(
            f"Config '{config_name}' tracks instance {state['instance_id']}, which isn't set up yet "
            "(it may still be booting, and is billed while it runs). Run "
            f"'cloudgpu up -C {config_name}' to finish, or 'cloudgpu down -C {config_name}' to terminate it."
        )
    raise click.UsageError(
        f"Config '{config_name}' has no running instance yet. Run 'cloudgpu up --config {config_name}' first."
    )


def _pick_persistent_dir(mounts: list[str], filesystem: str) -> str:
    """The persistent dir: the mount, under /lambda/nfs, of the config's filesystem.

    The matching mount is required — installing onto any other filesystem would silently
    strand the config's data. Exits with a clear message when it isn't mounted.
    """
    if filesystem in mounts:
        return f"/lambda/nfs/{filesystem}"
    display.error(f"Filesystem '{filesystem}' is not mounted on this instance.")
    display.info(f"Mounted under /lambda/nfs: {', '.join(mounts) or '(none)'}")
    sys.exit(1)


# How long `up` keeps trying ssh before giving up (item 2.2-fix). Lambda reports an instance
# `active` before its sshd accepts connections; on a real launch the first try failed and the same
# host answered later. Five minutes covers a slow sshd start several times over, while a host
# that is truly unreachable (wrong key, firewall, gone) still fails within one coffee break.
SSH_WAIT_SECONDS = 300
# The pause between tries: short, so `up` goes on soon after sshd starts answering. Each try
# itself can take up to ssh.ssh_test's 15 s timeout.
SSH_RETRY_PAUSE = 5


def _wait_for_ssh(host: str) -> None:
    """Return once ssh to ``host`` answers; exit 1 if it hasn't within SSH_WAIT_SECONDS.

    A host that answers the first try returns at once, with no pause. Every `up` path (launched,
    reused, adopted) reaches this through _setup_host. A Ctrl-C during the wait stops `up` as it
    does anywhere else in its steps (the KeyboardInterrupt is not caught here).
    """
    with console.status("Testing SSH connection..."):
        if ssh.ssh_test(host):
            return
    pace = lambda_api.pace()
    started = time.monotonic()
    deadline = started + SSH_WAIT_SECONDS / pace
    tries = 1
    display.info(
        f"SSH to {escape(host)} isn't answering yet (sshd may still be starting); "
        f"waiting up to {SSH_WAIT_SECONDS // 60} minutes for it..."
    )
    with console.status(f"Waiting for ssh on {escape(host)}..."):
        while time.monotonic() < deadline:
            time.sleep(SSH_RETRY_PAUSE / pace)
            tries += 1
            if ssh.ssh_test(host):
                return
    waited = int(round((time.monotonic() - started) * pace))
    took = f"{waited // 60}m{waited % 60:02d}s" if waited >= 60 else f"{waited}s"
    display.error(f"Cannot connect to {escape(host)} via SSH after waiting {took} ({tries} tries).")
    display.info("Make sure you can run: ssh " + host)
    sys.exit(1)


def _setup_host(host: str, filesystem: str) -> tuple[str, dict]:
    """SSH-test, detect the persistent dir, sync the remote tool, run full detection.

    ``filesystem`` (the config's) names the mount that must back the persistent dir.
    Returns (persistent_dir, detection). Exits the process with a clear message on SSH
    failure or a missing persistent directory. Used by `up`.
    """
    # 1. Test SSH, waiting for sshd if the instance has only just turned active
    _wait_for_ssh(host)
    display.success(f"SSH connection to {host} OK")

    # 2. List mounted filesystems (standalone one-liner, before the tool is synced)
    with console.status("Detecting instance environment..."):
        detect_cmd = "python3 -c \"" + (
            "import os, json; "
            "nfs='/lambda/nfs'; "
            "m=sorted(e for e in os.listdir(nfs) "
            "if os.path.isdir(os.path.join(nfs,e)) and not e.startswith('.')) "
            "if os.path.isdir(nfs) else []; "
            "print(json.dumps({'mounts': m}))"
        ) + "\""
        result = ssh.ssh_run(host, detect_cmd, check=True)
        mounts = json.loads(result.stdout).get("mounts") or []

    persistent_dir = _pick_persistent_dir(mounts, filesystem)
    display.success(f"Persistent directory: {persistent_dir}")

    # 3. Sync remote tool
    with console.status("Syncing remote tool..."):
        sync.sync_remote(host, persistent_dir)
    display.success("Remote tool synced")

    # 4. Full detection via synced tool
    with console.status("Running full detection..."):
        output = _remote_run(host, persistent_dir, "detect")
        detection = json.loads(output)
    display.show_detection(detection)

    return persistent_dir, detection


# ssh's exit status when it couldn't connect (refused, no route, ...); rsync passes its remote
# shell's 255 on as its own.
SSH_CONNECT_FAILED = 255

# One app install over one ssh session (it streams to the terminal); ssh's keepalive
# (ssh.SSH_OPTIONS) ends a dead connection long before this.
INSTALL_SSH_TIMEOUT = 3600


def _unreachable(host: str) -> NoReturn:
    """Say in one sentence that the host didn't answer, and exit 1 (what was said before stays)."""
    display.error(f"Couldn't reach {escape(host)} over ssh: the instance may be gone or still booting.")
    sys.exit(1)


def _marked_apps(known: dict) -> list[str]:
    """The recorded apps carrying a re-provision mark (their venv was rebuilt)."""
    return [app for app, rec in known.items() if isinstance(rec, dict) and rec.get("reprovision")]


def _api_call(fn, *args, **kwargs):
    """Run a Lambda API call, surfacing errors as a clean message and exit."""
    try:
        return fn(*args, **kwargs)
    except (lambda_api.LambdaAPIError, lambda_api.LambdaReplyLost) as e:
        display.error(str(e))
        sys.exit(1)
