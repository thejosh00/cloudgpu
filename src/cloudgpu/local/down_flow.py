"""cloudgpu local.down_flow: moved from cli.py (item 8.5)."""

from __future__ import annotations

import subprocess
import sys
import time

from rich.markup import escape

from cloudgpu.local import display, lambda_api, liveness, orchestration, ssh
from cloudgpu.local.targets import _remote_cmd


# How long plain `down` waits for Lambda to show the instance terminating or gone.
DOWN_CONFIRM_SECONDS = 60
DOWN_CONFIRM_POLL_SECONDS = 5

# How long `down --delete-filesystem` keeps asking Lambda to delete the filesystem while Lambda
# refuses because the instance still mounts it (3.12: asked from 'terminating', not only once
# gone). In the Phase 3 session v3 Lambda took a little over 5 minutes, twice, so the old 300s ran out moments too early; 15 minutes is
# about three times what was seen, and a wait that still runs out says how to finish.
FILESYSTEM_WAIT_SECONDS = 15 * 60
FILESYSTEM_WAIT_POLL_SECONDS = 10
# While that wait runs, a line this often says it is still waiting, so it doesn't look hung.
FILESYSTEM_WAIT_PROGRESS_SECONDS = 60


def _find_filesystem(config_name: str, name: str) -> dict | None:
    """Return the account filesystem with this name, or None if the list doesn't have it.

    A lookup that fails stops: it must not read as "no filesystem", which would leave one billing.
    """
    try:
        return orchestration.filesystem_record(name)
    except (lambda_api.LambdaAPIError, lambda_api.LambdaReplyLost) as e:
        display.error(
            f"Couldn't look up filesystem '{escape(name)}': {escape(str(e))}\n"
            f"Filesystem '{escape(name)}' was not deleted and may still be billing. "
            f"Run 'cloudgpu down -C {config_name} --delete-filesystem' again to delete it."
        )
        sys.exit(1)


def _wait_terminated(instance_id: str, timeout: float = 300, poll: float = 10, *, going: bool = False) -> bool:
    """Poll until the instance is terminated/gone.

    A read that can't tell keeps polling. With `going`, 'terminating' is enough: that is what
    `down` needs before it forgets the instance.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        read = liveness.read_instance(instance_id)
        if read.kind is liveness.Kind.GONE:
            return True
        if going and read.kind is liveness.Kind.ALIVE and read.instance.get("status") == "terminating":
            return True
        if read.kind is liveness.Kind.UNKNOWN:
            display.warn(escape(read.detail))
        time.sleep(poll)
    return False


# The instance bounds a final sync (datasync_setup.FINAL_WAIT_SECONDS, the six-hour run limit
# plus five minutes, per wait; a run in progress is waited out first, so two waits worst case);
# this waits a little longer, so the instance's own answer arrives first.
FINAL_SYNC_SSH_TIMEOUT = 2 * (6 * 60 * 60 + 300) + 600


def _final_sync(config_name: str, sync_cfg: dict, host: str | None,
                persistent_dir: str | None) -> tuple[bool, str]:
    """Ask the instance for one fresh upload run before termination (`datasync final`).

    Returns (True, "") on success, else (False, one sentence on why, with the last successful
    sync time when the instance gave one). Nothing is re-sent: what the last `up` installed is
    synced. The bucket key is in no command or output here; the instance names only its time.
    Ctrl-C is not caught here (the caller says what was left).
    """
    remote = escape(sync_cfg["remote"])
    display.info(f"Final sync to {remote} before terminating "
                 "(waits for a run in progress and one more full run)...")
    if not host or not persistent_dir:
        return False, "This config's state has no address for the instance, so it could not be reached."
    try:
        result = ssh.ssh_run(host, _remote_cmd(persistent_dir, "datasync", ["final"]),
                             timeout=FINAL_SYNC_SSH_TIMEOUT)
    except subprocess.TimeoutExpired:
        return False, (f"The final sync did not answer within {FINAL_SYNC_SSH_TIMEOUT // 3600} hours; "
                       "the sync timer on the instance may be stopped.")
    except (ssh.SSHError, subprocess.SubprocessError, OSError) as e:
        return False, f"Could not reach the instance over ssh: {e}"
    said = [line.removeprefix(">>> ").removeprefix("error: ").strip()
            for line in result.stderr.splitlines() if line.strip()]
    if result.ok:
        for line in said:
            display.info(escape(line))
        display.success(f"Final sync to {remote} done.")
        return True, ""
    if result.returncode == 255:
        return False, "Could not reach the instance over ssh" + (f": {said[-1]}" if said else ".")
    return False, " ".join(said) or f"The remote final sync exited {result.returncode} and said nothing."


# Lambda's error code (HTTP 400) for deleting a filesystem an instance still mounts (its API docs list it
# for DELETE /filesystems/{id}). Asking again can help; any other refusal can't.
FILESYSTEM_IN_USE_CODE = "filesystems/filesystem-in-use"


def _delete_refusal_is_final(e: lambda_api.LambdaAPIError) -> bool:
    """True when asking again can't help: anything but "in use", a server error, or no answer."""
    if e.code == FILESYSTEM_IN_USE_CODE:
        return False
    if e.status is None or e.status == 429 or e.status >= 500:
        return not e.retryable
    return True


def _delete_filesystem_when_free(config_name: str, filesystem: str, filesystem_id: str | None,
                                 instance_id: str | None) -> None:
    """Delete the filesystem, asking again while Lambda says it is in use, for up to
    FILESYSTEM_WAIT_SECONDS. `instance_id` is the instance that was asked to terminate (None if
    none, or already gone). A delete is only asked while that instance shows terminating or gone,
    never while it still shows running. Exits 1, saying the filesystem was kept, if it can't."""
    pace = lambda_api.pace()
    started = time.time()
    deadline = started + FILESYSTEM_WAIT_SECONDS / pace
    progress_every = FILESYSTEM_WAIT_PROGRESS_SECONDS / pace
    next_progress = started + progress_every
    if instance_id:
        display.info(f"Deleting filesystem '{escape(filesystem)}' once Lambda accepts it: it refuses while "
                     f"instance {instance_id} still mounts it (asking for up to "
                     f"{FILESYSTEM_WAIT_SECONDS // 60} minutes)...")
    where = "gone"  # what Lambda last showed the instance as
    why = ""        # why the filesystem isn't deleted yet
    while True:
        going = True
        if instance_id:
            read = liveness.read_instance(instance_id)
            if read.kind is liveness.Kind.GONE:
                where = "gone"
            elif read.kind is liveness.Kind.ALIVE:
                where = str((read.instance or {}).get("status") or "unknown")
                going = where in ("terminating", "terminated")
                if not going:
                    why = "not asked yet, while it shows as running"
            else:
                where, going = "unknown", False
                why = f"not asked yet: {read.detail}"
        if going:
            try:
                lambda_api.delete_filesystem(filesystem_id)
                display.success(f"Deleted filesystem '{escape(filesystem)}'.")
                return
            except lambda_api.LambdaAPIError as e:
                if _delete_refusal_is_final(e):
                    display.error(
                        f"Lambda refused to delete filesystem '{escape(filesystem)}': {escape(str(e))}\n"
                        f"Filesystem '{escape(filesystem)}' was kept: it was NOT deleted and may still be "
                        f"billing. Run 'cloudgpu down -C {config_name} --delete-filesystem' to try again."
                    )
                    sys.exit(1)
                why = f"Lambda refused the delete: {e}"
        now = time.time()
        if now >= deadline:
            break
        if now >= next_progress:
            elapsed = int(now - started)
            if instance_id:
                display.info(escape(f"Still waiting to delete filesystem '{filesystem}' ({elapsed}s so far): "
                                    f"instance {instance_id} is {where}; {why}"))
            else:
                display.info(escape(f"Still waiting to delete filesystem '{filesystem}' ({elapsed}s so far): {why}"))
            next_progress += progress_every
        time.sleep(FILESYSTEM_WAIT_POLL_SECONDS / pace)
    shown = f"instance {instance_id} is {where}; {why}" if instance_id else why
    display.error(
        f"Lambda still would not delete filesystem '{escape(filesystem)}' after {FILESYSTEM_WAIT_SECONDS // 60} "
        f"minutes (last: {escape(shown)}). Filesystem '{escape(filesystem)}' was kept: it was NOT deleted and "
        f"is still billing. Once the instance is gone, run 'cloudgpu down -C {config_name} --delete-filesystem' "
        "to delete it."
    )
    sys.exit(1)
