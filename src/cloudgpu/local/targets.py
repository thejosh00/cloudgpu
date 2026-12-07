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


def _resolve_target(host: str | None = None, config_name: str | None = None) -> tuple[str, str]:
    """Resolve the (host, persistent_dir) to operate on.

    Precedence:
      1. An explicit ``host`` argument/flag (persistent_dir from config.json).
      2. A config (``--config``) — uses its configs/<name>.state.json.
      3. The global single-host config saved by ``cloudgpu setup``.
    """
    if not host and config_name:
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
    try:
        host = config.get_host(host)
        persistent_dir = config.get_persistent_dir()
    except config.ConfigError as e:
        raise click.UsageError(str(e)) from e
    return host, persistent_dir


def _record_launch_info(host: str, persistent_dir: str) -> dict:
    """Save how to recover this deployment, enriching via the Lambda API if possible.

    The filesystem (tail of persistent_dir) is always recorded. region,
    instance_type, and ssh_key are best-effort: they need LAMBDA_API_KEY and the
    instance to be findable, so any API failure is swallowed silently.
    """
    filesystem = persistent_dir.rstrip("/").split("/")[-1]
    instance_type = region = ssh_key = None
    try:
        ip = host.split("@")[-1]
        for inst in lambda_api.list_instances():
            if inst.get("ip") == ip:
                instance_type = (inst.get("instance_type") or {}).get("name")
                region = (inst.get("region") or {}).get("name")
                names = inst.get("ssh_key_names") or []
                ssh_key = names[0] if names else None
                break
        if region is None:  # instance not matched; derive region from the filesystem
            for fs in lambda_api.list_filesystems():
                if fs.get("name") == filesystem:
                    r = fs.get("region") or {}
                    region = r.get("name") if isinstance(r, dict) else r
                    break
    except Exception:
        pass  # best-effort enrichment: still record the filesystem below

    config.save_launch_info(
        filesystem, instance_type=instance_type, ssh_key=ssh_key, region=region
    )
    return {
        "filesystem": filesystem,
        "instance_type": instance_type,
        "region": region,
        "ssh_key": ssh_key,
    }


def _pick_persistent_dir(mounts: list[str], filesystem: str | None) -> str:
    """Choose the persistent dir from the filesystems mounted under /lambda/nfs.

    With ``filesystem`` (the profile flow) the matching mount is required — installing
    onto any other filesystem would silently strand the profile's data. Without it (the
    manual ``setup`` flow) a single mount is unambiguous; anything else needs
    --filesystem. Exits with a clear message when no safe choice exists.
    """
    if filesystem:
        if filesystem in mounts:
            return f"/lambda/nfs/{filesystem}"
        display.error(f"Filesystem '{filesystem}' is not mounted on this instance.")
        display.info(f"Mounted under /lambda/nfs: {', '.join(mounts) or '(none)'}")
        sys.exit(1)
    if not mounts:
        display.error("No persistent directory found at /lambda/nfs/")
        display.info("Make sure a filesystem is attached to this instance.")
        sys.exit(1)
    if len(mounts) > 1:
        display.error(f"Multiple filesystems mounted: {', '.join(mounts)}.")
        display.info("Pass --filesystem <name> to pick the one to use.")
        sys.exit(1)
    return f"/lambda/nfs/{mounts[0]}"


def _setup_host(host: str, filesystem: str | None = None) -> tuple[str, dict]:
    """SSH-test, detect the persistent dir, sync the remote tool, run full detection.

    ``filesystem`` (when known, e.g. from the profile) names the mount that must back
    the persistent dir. Returns (persistent_dir, detection). Exits the process with a
    clear message on SSH failure or a missing persistent directory. Shared by `setup`
    and `up`.
    """
    # 1. Test SSH
    with console.status("Testing SSH connection..."):
        if not ssh.ssh_test(host):
            display.error(f"Cannot connect to {host} via SSH.")
            display.info("Make sure you can run: ssh " + host)
            sys.exit(1)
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


def _warn_marks_left(host: str, persistent_dir: str, config_name: str | None) -> None:
    """After `recover`: name the apps whose venv a rebuild emptied, and the command that
    re-provisions their profiles and clears the mark. `recover` provisions nothing itself."""
    try:
        known = json.loads(_remote_run(host, persistent_dir, "status")).get("apps", {})
    except (ssh.SSHError, ValueError) as e:
        display.warn(f"Couldn't check for apps whose profiles must be provisioned again: {e}")
        return
    marked = _marked_apps(known)
    if not marked:
        return
    command = f"cloudgpu up -C {config_name}" if config_name else "cloudgpu up -C <this instance's config>"
    apps_list = ", ".join(marked)
    display.warn(
        f"Recovery rebuilt the venv of {apps_list}, so what its profiles installed there is gone. "
        f"{apps_list} stays marked for re-provisioning until you run '{command}', which provisions "
        "those profiles again and clears the mark.")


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
