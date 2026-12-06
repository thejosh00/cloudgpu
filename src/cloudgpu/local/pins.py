"""`cloudgpu pin show` / `pin upgrade`, and the pinned-vs-installed rows of `status` (plan item 4.2).

The pins themselves live in remote/pins.json (read by cloudgpu.remote.pins, which the installer
uses on the instance). Upgrading a pin only asks git for upstream's current head
(`git ls-remote`) and rewrites that one commit in the local file, so the move is a change you
review and commit; the next `up` installs it. No Lambda API, no instance.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from urllib.parse import urlparse

from cloudgpu.remote.apps import View, registry
from cloudgpu.remote.pins import PINS_FILE, Pin, load_pins

# Test-only: resolve every upgrade's head from this local repo (a path or file:// URL) instead
# of the pinned upstream, so tests and transcripts run git against a bare repo, never the network.
UPSTREAM_ENV = "CLOUDGPU_PIN_UPSTREAM"

GIT = "git"
LS_REMOTE_TIMEOUT = 60

_SHA = re.compile(r"^[0-9a-f]{40}$")

# Which pin each installed app's record answers for, and the record field holding the commit
# the install checked out (the record part 1 writes); from the app registry, read when used.
RECORD_COMMITS = View(lambda: {app.name: app.record_commits for app in registry.APPS
                               if app.record_commits})


class PinError(Exception):
    """A pin can't be shown or moved; the message says why."""


def upstream_override() -> str | None:
    """The test-only upstream if one is set, else None. Refuses anything but a local repo."""
    override = os.environ.get(UPSTREAM_ENV)
    if not override:
        return None
    scheme = urlparse(override).scheme
    if scheme not in ("", "file"):
        raise PinError(f"Refusing {UPSTREAM_ENV}={override!r}: it must be a local path or file:// URL.")
    return override


def remote_head(repo: str) -> str:
    """The commit upstream's HEAD (its default branch) is at now, from `git ls-remote`."""
    try:
        result = subprocess.run(
            [GIT, "ls-remote", repo, "HEAD"],
            capture_output=True, text=True, timeout=LS_REMOTE_TIMEOUT,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise PinError(f"git ls-remote {repo} failed: {e}") from e
    if result.returncode != 0:
        raise PinError(f"git ls-remote {repo} failed: {result.stderr.strip() or f'exit {result.returncode}'}")
    for line in result.stdout.splitlines():
        sha, _, ref = line.partition("\t")
        if ref == "HEAD" and _SHA.match(sha):
            return sha
    raise PinError(f"git ls-remote {repo} reported no HEAD commit")


def show(path: str | None = None) -> list[Pin]:
    """Every pin, in file order."""
    return list(_load(path).values())


def upgrade(app: str, path: str | None = None, resolve=remote_head) -> tuple[str, str]:
    """Move ``app``'s pin to upstream's current head; return (old, new).

    Only that entry's commit changes: the file keeps its key order and two-space formatting.
    """
    path = path or PINS_FILE
    pins = _load(path)
    if app not in pins:
        raise PinError(f"No pin for '{app}'. Pinned apps: {', '.join(pins)}.")
    old = pins[app].commit
    new = resolve(upstream_override() or pins[app].repo)
    if not _SHA.match(new):
        raise PinError(f"upstream of {app} gave {new!r}, not a full commit sha")
    if new == old:
        return old, new
    with open(path) as f:
        data = json.load(f)
    data[app]["commit"] = new
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), prefix=".pins.")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(data, indent=2) + "\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return old, new


def pinned_vs_installed(apps: dict, pins: dict[str, Pin]) -> list[tuple[str, str | None, str | None, str]]:
    """Rows of (pin name, pinned, installed, state) for the installed apps that have pins.

    state is "match", "differs", "not recorded" (a record from before pins, or a missing
    field) or "not installed" (the record says the part isn't there, e.g. no Manager).
    """
    rows = []
    for app_name, record in apps.items():
        for pin_name, field in RECORD_COMMITS.get(app_name, {}).items():
            pinned = pins[pin_name].commit if pin_name in pins else None
            if field not in record:
                rows.append((pin_name, pinned, None, "not recorded"))
                continue
            actual = record[field]
            if actual is None:
                rows.append((pin_name, pinned, None, "not installed"))
            else:
                rows.append((pin_name, pinned, actual, "match" if actual == pinned else "differs"))
    return rows


def _load(path: str | None) -> dict[str, Pin]:
    path = path or PINS_FILE
    try:
        return load_pins(path)
    except (OSError, ValueError) as e:
        raise PinError(f"Can't read the pins file {path}: {e}") from e
