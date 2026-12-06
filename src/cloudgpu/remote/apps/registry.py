"""The app registry: the one place the installable apps are listed (plan v2, 8.4). Stdlib-only.

Everything else that names apps is a view of ``APPS``, read when it is used:
``local.apps.APPS``/``AVAILABLE_APPS`` (ports, services, templates, sync paths; ``init``'s and
``install``'s choices), ``remote.__main__.APP_INSTALLERS``, ``local.pins.RECORD_COMMITS``,
``remote.locks.LOCK_APPS`` and the app sources of ``remote.autoterminate.read_activity``.

Adding an app: write its module beside this one (an ``AppInstaller``), add one ``App`` below,
add its pins to ``remote/pins.json`` and, if it has a venv, its locks under ``remote/locks/``.
Order matters: the first app is ``install``'s default.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .aitoolkit import AITOOLKIT_PORT, AITOOLKIT_SYNC_PATHS, AIToolkitInstaller
from .comfyui import COMFYUI_PORT, COMFYUI_SYNC_PATHS, ComfyUIInstaller


@dataclass(frozen=True)
class App:
    """Everything cloudgpu knows about an installable app."""

    name: str
    installer: type                       # its AppInstaller subclass
    ports: tuple[int, ...] = ()           # ports `cloudgpu forward` opens for it
    is_service: bool = False              # runs as a systemd service (restart after provision)
    template_pkg: str | None = None       # importlib package holding files `init` vendors
    templates: tuple[str, ...] = ()       # those files
    sync_paths: tuple[str, ...] = ()      # default [sync] paths, relative to the persistent dir
    # The pins (remote/pins.json names) its install record answers for -> the record field
    # holding the commit the install checked out.
    record_commits: dict[str, str] = field(default_factory=dict)
    # The pins its venv's package lock is made for; () when it has no lock.
    lock_pins: tuple[str, ...] = ()
    # Its activity reader in remote/autoterminate.py (which can't import this: its /etc copy runs
    # standalone, so `arm` writes these into the guard's config): the function's name, then the
    # guard-config keys passed to it as arguments. None: the guard reads no activity for it.
    activity: tuple[str, ...] | None = None


APPS: tuple[App, ...] = (
    App(
        name="comfyui",
        installer=ComfyUIInstaller,
        ports=(COMFYUI_PORT,),
        is_service=True,
        template_pkg="cloudgpu.templates.comfyui",
        templates=("comfylib.py", "provision.py"),
        sync_paths=COMFYUI_SYNC_PATHS,
        record_commits={"comfyui": "commit", "comfyui-manager": "manager_commit"},
        lock_pins=("comfyui", "comfyui-manager"),
        activity=("read_comfyui",),
    ),
    # LoRA trainer with a web UI; manages its own datasets/configs, so nothing to vendor.
    App(
        name="ai-toolkit",
        installer=AIToolkitInstaller,
        ports=(AITOOLKIT_PORT,),
        is_service=True,
        sync_paths=AITOOLKIT_SYNC_PATHS,
        record_commits={"ai-toolkit": "commit"},
        lock_pins=("ai-toolkit",),
        activity=("read_aitoolkit", "persistent_dir"),
    ),
)


def activity_readers() -> dict[str, list[str]]:
    """Each app's activity reader as the guard's config holds it: name -> [function, conf keys...]."""
    return {app.name: list(app.activity) for app in APPS if app.activity}
