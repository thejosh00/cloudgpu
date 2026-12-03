"""The commit each app installs at (plan item 4.2). Stdlib-only.

The pins live in pins.json beside this file: remote/ is what goes to the instance, so the
installer reads the same file that is committed in the repo, and moving a pin is a reviewable
change to that file rather than whatever upstream is at install time.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

PINS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pins.json")

_SHA = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class Pin:
    app: str
    repo: str
    commit: str


def load_pins(path: str | None = None) -> dict[str, Pin]:
    """Every pin in the pins file, by app name. Raises ValueError on a malformed entry."""
    with open(path or PINS_FILE) as f:
        data = json.load(f)
    pins = {}
    for app, entry in data.items():
        repo, commit = entry.get("repo"), entry.get("commit")
        if not isinstance(repo, str) or not repo:
            raise ValueError(f"pin for {app} has no repo")
        if not isinstance(commit, str) or not _SHA.match(commit):
            raise ValueError(f"pin for {app} is not a full 40-character commit sha: {commit!r}")
        pins[app] = Pin(app, repo, commit)
    return pins


def get_pin(app: str) -> Pin:
    """The pin for ``app``; KeyError if there is none."""
    pins = load_pins()
    if app not in pins:
        raise KeyError(f"no pin for {app} in {PINS_FILE}")
    return pins[app]
