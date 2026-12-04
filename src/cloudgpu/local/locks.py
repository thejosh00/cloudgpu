"""`cloudgpu lock show` / `lock pull` (plan item 4.3 part 2): the reviewable way a lock moves forward.

The reviewed locks live in the repo at remote/locks/<arch>/<app>.txt (cloudgpu.remote.locks), so
they go to the instance with remote/. An unlocked install records a lock on the filesystem
(<fs>/cloudgpu/locks/<arch>/<app>.txt). `lock pull` copies that recorded lock, for the instance's
architecture, into the repo lock path: that one file and nothing else, for you to review with
git and commit; the next fresh venv or rebuild on that architecture installs it. A recorded lock
made for other pins than the local pins.json is refused: the installer would never use it.

`lock show` reads only the repo (no ssh, no Lambda).
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass

from cloudgpu.local import pins
from cloudgpu.remote import locks as remote_locks
from cloudgpu.remote.arch import ARM64, X64

ARCHES = (ARM64, X64)
LOCK_APPS = remote_locks.LOCK_APPS


class LockError(Exception):
    """A lock can't be shown or pulled; the message says why."""


@dataclass(frozen=True)
class LockRow:
    arch: str
    app: str
    path: str
    state: str  # "current", "stale", "no lock" or "no header"
    made_for: dict[str, str] | None
    wanted: dict[str, str]
    packages: int


@dataclass(frozen=True)
class Pulled:
    path: str
    changed: bool
    old_pins: dict[str, str] | None  # None: there was no repo lock before
    new_pins: dict[str, str]
    changes: list[str]  # one line per package changed, added or removed
    packages: int


def known_app(app: str) -> None:
    if app not in LOCK_APPS:
        raise LockError(f"No package lock for '{app}'. Locked apps: {', '.join(LOCK_APPS)}.")


def wanted_pins(app: str) -> dict[str, str]:
    """The pins a lock for ``app`` must be made for: those in the local pins.json."""
    known_app(app)
    try:
        current = {pin.app: pin.commit for pin in pins.show()}
    except pins.PinError as e:
        raise LockError(str(e)) from e
    missing = [name for name in LOCK_APPS[app] if name not in current]
    if missing:
        raise LockError(f"The pins file has no pin for {', '.join(missing)}.")
    return {name: current[name] for name in LOCK_APPS[app]}


def packages(text: str) -> dict[str, str]:
    """A lock's requirement lines by (normalised, lower-case) package name."""
    found = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        name = line
        for sep in ("==", " @ ", "@", "===", ";"):
            name = name.split(sep, 1)[0]
        found[name.strip().lower().replace("_", "-")] = line
    return found


def show(locks_dir: str | None = None) -> list[LockRow]:
    """Every (architecture, app) lock the repo can hold, and whether its pins are the current ones."""
    rows = []
    for arch in ARCHES:
        for app in LOCK_APPS:
            wanted = wanted_pins(app)
            path = remote_locks.repo_lock_path(arch, app, locks_dir)
            if not os.path.isfile(path):
                rows.append(LockRow(arch, app, path, "no lock", None, wanted, 0))
                continue
            with open(path) as f:
                text = f.read()
            made_for = remote_locks.header_pins(text.splitlines(keepends=True))
            if made_for is None:
                state = "no header"
            else:
                state = "current" if made_for == wanted else "stale"
            rows.append(LockRow(arch, app, path, state, made_for, wanted, len(packages(text))))
    return rows


def check_recorded(app: str, arch: str, text: str, wanted: dict[str, str]) -> dict[str, str]:
    """Refuse a recorded lock that the installer wouldn't use; return the pins it was made for."""
    if arch not in ARCHES:
        raise LockError(f"The instance reported an unknown architecture {arch!r}.")
    lines = text.splitlines(keepends=True)
    made_for = remote_locks.header_pins(lines)
    if made_for is None:
        raise LockError(f"The recorded {arch} {app} lock has no '{remote_locks.HEADER}' header; "
                        "not pulling it.")
    lock_arch = remote_locks.header_arch(lines)
    if lock_arch != arch:
        raise LockError(f"The recorded {app} lock says it was made on {lock_arch or 'no architecture'}, "
                        f"but it was read from the {arch} path; not pulling it.")
    if made_for != wanted:
        raise LockError(
            f"The recorded {arch} {app} lock was made for {remote_locks.format_pins(made_for)}, "
            f"but the pins are now {remote_locks.format_pins(wanted)}; a lock for other pins is "
            f"never installed, so it isn't pulled. A new venv for {app} on {arch} made with the "
            f"current pins records a lock for them (an existing venv records none); pull after that.")
    if not packages(text):
        raise LockError(f"The recorded {arch} {app} lock lists no packages; not pulling it.")
    return made_for


def changes(old: str, new: str) -> list[str]:
    """Package lines changed (~ old -> new), added (+) and removed (-), by package name."""
    before, after = packages(old), packages(new)
    out = []
    for name in sorted(before.keys() | after.keys()):
        a, b = before.get(name), after.get(name)
        if a == b:
            continue
        if a is None:
            out.append(f"+ {b}")
        elif b is None:
            out.append(f"- {a}")
        else:
            out.append(f"~ {a} -> {b}")
    return out


def pull(app: str, arch: str, text: str, *, locks_dir: str | None = None) -> Pulled:
    """Write the recorded lock ``text`` (read from an instance of ``arch``) to the repo lock
    path for ``arch`` and ``app``, atomically. Nothing else is written. Refuses (LockError) a
    lock the installer wouldn't use."""
    wanted = wanted_pins(app)
    new_pins = check_recorded(app, arch, text, wanted)
    if not text.endswith("\n"):
        text += "\n"
    path = remote_locks.repo_lock_path(arch, app, locks_dir)
    old_text = None
    if os.path.isfile(path):
        with open(path) as f:
            old_text = f.read()
    old_pins = remote_locks.header_pins(old_text.splitlines(keepends=True)) if old_text is not None else None
    count = len(packages(text))
    if old_text == text:
        return Pulled(path, False, old_pins, new_pins, [], count)
    _write(path, text)
    return Pulled(path, True, old_pins, new_pins, changes(old_text or "", text) if old_text is not None else [],
                  count)


def _write(path: str, text: str) -> None:
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=f".{os.path.basename(path)}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
