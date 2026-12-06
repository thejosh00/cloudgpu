"""The installable apps: one module per app, listed once in ``registry.py``. Stdlib-only.

The lists other modules keep by name (``APP_INSTALLERS``, ``LOCK_APPS``, ``local.apps.APPS``, ...)
are ``View``s: read-only mappings built from ``registry.APPS`` each time they are read, so the
registry stays the one place an app is named. Defined here, not in ``registry.py``, so modules the
app modules import (``remote/locks.py``) can make a view without importing the app modules.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any


class View(Mapping):
    """A read-only mapping rebuilt by ``build()`` on every read."""

    def __init__(self, build: Callable[[], Mapping]) -> None:
        self._build = build

    def __getitem__(self, key: Any) -> Any:
        return self._build()[key]

    def __iter__(self) -> Iterator:
        return iter(self._build())

    def __len__(self) -> int:
        return len(self._build())

    def __repr__(self) -> str:
        return repr(dict(self._build()))


class Names(Sequence):
    """A read-only list of names rebuilt by ``build()`` on every read."""

    def __init__(self, build: Callable[[], Sequence[str]]) -> None:
        self._build = build

    def __getitem__(self, index: Any) -> Any:
        return list(self._build())[index]

    def __len__(self) -> int:
        return len(self._build())

    def __eq__(self, other: object) -> bool:
        return isinstance(other, (list, tuple, Names)) and list(self) == list(other)

    def __repr__(self) -> str:
        return repr(list(self._build()))
