"""Is an instance gone, alive, or can't we tell?

`up` and `down` act on the answer by launching, clearing state or deleting a filesystem, so only
a clear answer counts. Everything else is UNKNOWN, retried here, and left for the caller to stop on.

Statuses and the not-found code are Lambda's published ones (https://docs.lambda.com/api/cloud/spec.json).
"""

from __future__ import annotations

import enum
import time
from collections.abc import Callable
from dataclasses import dataclass

from rich.markup import escape

from cloudgpu.local import display, lambda_api

# How long to wait before the second and third attempts.
RETRY_DELAYS_SECONDS = (2, 5)

NOT_FOUND_CODE = "global/object-does-not-exist"

_ALIVE_STATUSES = {"booting", "active", "unhealthy", "terminating", "preempted"}
_GONE_STATUS = "terminated"


class Kind(enum.Enum):
    GONE = "gone"  # for a listing: nothing there
    ALIVE = "alive"  # exists, and not necessarily usable: see usable()
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Answer:
    kind: Kind
    instance: dict | None = None
    detail: str = ""  # for UNKNOWN: what went wrong and what was tried


class _CantTell(Exception):
    def __init__(self, reason: str, *, retryable: bool = True):
        super().__init__(reason)
        self.retryable = retryable


def usable(inst: dict) -> bool:
    """True if `up` can use it now: active, with an ip."""
    return inst.get("status") == "active" and bool(inst.get("ip"))


def describe(inst: dict) -> str:
    """Its status in words, for a message."""
    status = inst.get("status")
    return "active but has no ip yet" if status == "active" else f"'{status}'"


def _status_of(inst: dict) -> str | None:
    status = inst.get("status")
    if isinstance(status, str) and (status == _GONE_STATUS or status in _ALIVE_STATUSES):
        return status
    return None


def _read_once(instance_id: str) -> Answer:
    try:
        inst = lambda_api.get_instance(instance_id)
    except lambda_api.LambdaAPIError as e:
        if e.status == 404 and e.code == NOT_FOUND_CODE:
            return Answer(Kind.GONE)
        raise _CantTell(str(e), retryable=e.retryable) from e
    except lambda_api.LambdaReplyLost as e:
        raise _CantTell(str(e)) from e
    if not isinstance(inst, dict):
        raise _CantTell("Lambda's reply wasn't an instance")
    status = _status_of(inst)
    if status is None:
        raise _CantTell(f"Lambda's reply had no status it publishes (got {inst.get('status')!r})")
    if status == _GONE_STATUS:
        return Answer(Kind.GONE)
    return _confirm_listed(instance_id, inst)


def _confirm_listed(instance_id: str, inst: dict) -> Answer:
    """The per-id read said alive; ALIVE only if the listing has it too.

    Observed on Lambda 2026-12-09: the per-id read kept answering `active` with an ip after the
    instance had dropped out of the listing and its filesystem was deleted. Only not-found or
    `terminated` counts as gone, so a listing without it makes the answer UNKNOWN, not GONE.
    When both have it, the listing's entry is the answer: it's the read that wasn't stale."""
    try:
        instances = lambda_api.list_instances()
    except lambda_api.LambdaAPIError as e:
        raise _CantTell(f"the instance list couldn't be read: {e}", retryable=e.retryable) from e
    except lambda_api.LambdaReplyLost as e:
        raise _CantTell(f"the instance list couldn't be read: {e}") from e
    if not isinstance(instances, list) or not all(isinstance(i, dict) for i in instances):
        raise _CantTell("Lambda's instance list wasn't a list of instances")
    listed = next((i for i in instances if i.get("id") == instance_id), None)
    if listed is None:
        raise _CantTell(
            f"Lambda disagrees with itself: reading instance {instance_id} says status '{inst.get('status')}'"
            f"{' with ip ' + str(inst['ip']) if inst.get('ip') else ''}, but the instance list doesn't have it"
        )
    status = _status_of(listed)
    if status is None:
        raise _CantTell(f"Lambda listed instance {instance_id} with no status it publishes (got {listed.get('status')!r})")
    if status == _GONE_STATUS:
        raise _CantTell(
            f"Lambda disagrees with itself: reading instance {instance_id} says status '{inst.get('status')}', "
            "but the instance list says 'terminated'"
        )
    return Answer(Kind.ALIVE, instance=listed)


def _mounting_once(filesystem: str) -> Answer:
    try:
        instances = lambda_api.list_instances()
    except lambda_api.LambdaAPIError as e:
        raise _CantTell(str(e), retryable=e.retryable) from e
    except lambda_api.LambdaReplyLost as e:
        raise _CantTell(str(e)) from e
    if not isinstance(instances, list):
        raise _CantTell("Lambda's instance list wasn't a list")

    found = []
    for inst in instances:
        if not isinstance(inst, dict):
            raise _CantTell("Lambda's instance list had an entry that wasn't an instance")
        status = _status_of(inst)
        if status is None:
            raise _CantTell(f"Lambda listed an instance with no status it publishes (got {inst.get('status')!r})")
        names = inst.get("file_system_names") or []
        if not isinstance(names, list):
            raise _CantTell("Lambda listed an instance whose filesystems weren't a list")
        if filesystem in names and status != _GONE_STATUS:
            found.append(inst)
    if not found:
        return Answer(Kind.GONE)
    return Answer(Kind.ALIVE, instance=next((i for i in found if usable(i)), found[0]))


def _with_retries(what: str, once: Callable[[], Answer]) -> Answer:
    """Ask, with a few retries on an unclear answer. A retry that can't help isn't made."""
    started = time.monotonic()
    attempts = 0
    for delay in (*RETRY_DELAYS_SECONDS, None):
        attempts += 1
        try:
            return once()
        except _CantTell as e:
            failure = e
        if delay is None or not failure.retryable:
            break
        display.warn(escape(f"Couldn't tell {what} ({failure}); retrying in {delay}s..."))
        time.sleep(delay / lambda_api.pace())
    tries = "Tried once" if attempts == 1 else f"Tried {attempts} times over {time.monotonic() - started:.0f}s"
    return Answer(Kind.UNKNOWN, detail=f"Couldn't tell {what}: {failure}\n{tries}.")


def read_instance(instance_id: str) -> Answer:
    """GONE only on the published not-found or status terminated. ALIVE only when the listing has it
    too, and carries the listing's entry; a listing without it is UNKNOWN."""
    return _with_retries(f"whether instance {instance_id} is still there", lambda: _read_once(instance_id))


def find_mounting(filesystem: str) -> Answer:
    """GONE if nothing not terminated mounts it. Else ALIVE, preferring a usable instance."""
    return _with_retries(f"what is mounting filesystem '{filesystem}'", lambda: _mounting_once(filesystem))


def list_once() -> tuple[list[dict] | None, str]:
    """Every instance Lambda lists, from one read with no retries (`ls` stays fast); or None and
    why it couldn't be read. The reason never holds the API key."""
    try:
        instances = lambda_api.list_instances()
    except (lambda_api.LambdaAPIError, lambda_api.LambdaReplyLost) as e:
        first = (str(e).splitlines() or [type(e).__name__])[0]
        return None, first.split(". ", 1)[0].rstrip(".") + "."  # its first sentence: never the key hint
    if not isinstance(instances, list) or not all(isinstance(i, dict) for i in instances):
        return None, "Lambda's instance list wasn't a list of instances"
    return instances, ""


def kind_in_listing(inst: dict | None) -> Kind:
    """For an instance looked up in a listing (None: not in it): GONE if absent or terminated,
    ALIVE for a status Lambda publishes as alive, UNKNOWN for any other status."""
    if inst is None:
        return Kind.GONE
    status = _status_of(inst)
    if status is None:
        return Kind.UNKNOWN
    return Kind.GONE if status == _GONE_STATUS else Kind.ALIVE
