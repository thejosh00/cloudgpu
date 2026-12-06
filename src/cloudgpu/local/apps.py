"""Local app view — per-app metadata the core needs, app-agnostic glue.

Installing/recovering an app and running it as a service live on the remote side
(``cloudgpu/remote/apps/*``). This module gives the CLI the small
amount it needs to stay generic: which ports an app exposes (for ``cloudgpu forward``),
whether it's a managed service (restart after provisioning), and which files ``cloudgpu init``
should vendor into a profile folder.

Core code (cli.py, profiles.py) iterates a profile's ``apps`` through here and never
hardcodes a specific app. The apps themselves are listed once, in the remote app registry
(``cloudgpu/remote/apps/registry.py``); ``APPS`` and ``AVAILABLE_APPS`` are views of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
import posixpath
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any

from ..remote.apps import Names, View, registry


@dataclass(frozen=True)
class AppSpec:
    """What the local CLI needs to know about an installable app."""

    name: str
    ports: tuple[int, ...] = ()          # ports `cloudgpu forward` opens for this app
    is_service: bool = False             # runs as a systemd service (restart after provision)
    template_pkg: str | None = None      # importlib package holding files to vendor
    templates: tuple[str, ...] = ()      # files `cloudgpu init` drops into the profile folder
    sync_paths: tuple[str, ...] = ()     # default [sync] paths, relative to the persistent dir

    def scaffold(self, profile_dir: Path) -> list[str]:
        """Vendor this app's template files into ``profile_dir``. Returns names written."""
        if not self.template_pkg:
            return []
        written = []
        for fname in self.templates:
            dest = profile_dir / fname
            # Never clobber a user's edited provision.py.
            if fname == "provision.py" and dest.exists():
                continue
            dest.write_text(resources.files(self.template_pkg).joinpath(fname).read_text())
            written.append(fname)
        return written


# Views of the app registry (remote/apps/registry.py, the one list of apps), read when used.
APPS: Mapping[str, AppSpec] = View(lambda: {
    app.name: AppSpec(name=app.name, ports=app.ports, is_service=app.is_service,
                      template_pkg=app.template_pkg, templates=app.templates,
                      sync_paths=app.sync_paths)
    for app in registry.APPS
})

# Installable apps the CLI offers, in registry order (the first is `install`'s default).
AVAILABLE_APPS: Sequence[str] = Names(lambda: [app.name for app in registry.APPS])


def app_ports(apps: list[str]) -> list[int]:
    """All forward ports for the given apps, deduped, in order."""
    ports: list[int] = []
    for name in apps:
        spec = APPS.get(name)
        if not spec:
            continue
        for p in spec.ports:
            if p not in ports:
                ports.append(p)
    return ports


def sync_paths(cfg: dict[str, Any], apps: list[str], profiles: list[dict[str, Any]]) -> list[str]:
    """The paths this config syncs, relative to the persistent dir; [] if it has no ``[sync]``.

    Each app's defaults, then the profiles' ``extra_paths``, then the config's, in that order.
    A path named twice is listed once, and a path inside another listed one is dropped (the
    outer one already covers it), whichever of the two came first. Unknown apps are skipped.

    Args:
        cfg: A config from ``configs.load_config``.
        apps: The app names in play.
        profiles: Profiles from ``profiles.load_profile``.
    """
    sync = cfg.get("sync")
    if not sync:
        return []
    declared: list[str] = []
    for name in apps:
        spec = APPS.get(name)
        if spec:
            declared += spec.sync_paths
    for profile in profiles:
        declared += (profile.get("sync") or {}).get("extra_paths", [])
    declared += sync.get("extra_paths", [])

    paths: list[str] = []
    for raw in declared:
        path = posixpath.normpath(raw)
        if any(path == kept or path.startswith(kept + "/") for kept in paths):
            continue
        paths = [kept for kept in paths if not kept.startswith(path + "/")]
        paths.append(path)
    return paths


def service_apps(apps: list[str]) -> list[str]:
    """The given apps that run as a managed service."""
    return [a for a in apps if a in APPS and APPS[a].is_service]


def scaffold_apps(profile_dir: Path, apps: list[str]) -> list[str]:
    """Vendor each app's template files into the profile folder. Returns names written."""
    written: list[str] = []
    for name in apps:
        spec = APPS.get(name)
        if spec:
            written += spec.scaffold(profile_dir)
    return written
