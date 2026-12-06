"""Per-architecture package locks (plan item 4.3). Stdlib-only.

A lock is ``pip freeze`` output from a working venv, headed with the app pins (remote/pins.json)
of the repos that venv serves and the architecture it was made on::

    # cloudgpu-lock pins: comfyui=<sha> comfyui-manager=<sha>
    # arch: arm64
    torch==2.5.1+cu124
    ...

Two places hold locks, both per architecture (a lock for the other architecture is never even
looked at, because the path names the arch):

- the repo: locks/<arch>/<app>.txt beside this file. remote/ is what goes to the instance, so the
  installer reads the committed, reviewed lock, and moving a lock forward is a change to that file.
- the filesystem: <fs>/cloudgpu/locks/<arch>/<app>.txt, recorded after an unlocked install. It's
  written by ubuntu (the installer itself, never a cloudgpu-app step), 0644 in 0755 directories,
  so cloudgpu-app can read it (pip runs as cloudgpu-app) but never write what later installs read.
  It survives the instance with the filesystem, and is where a new lock is reviewed from.

A lock made for other pins than the current ones is never installed: the install goes unlocked,
as before locks, and records a new lock for the current pins.

Custom nodes' requirements (comfylib, in a profile's provisioning) install with the ComfyUI lock
in effect as a pip ``-c`` constraint (node_constraints), so a node can't move a package it pins.
"""

from __future__ import annotations

import os
import re
import tempfile

from .apps import View
from .utils import log, phase

REPO_LOCKS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "locks")

HEADER = "# cloudgpu-lock pins:"
ARCH_HEADER = "# arch:"

# Each venv that has a lock, and the pins (remote/pins.json names) its lock is made for: the
# ComfyUI venv serves ComfyUI and ComfyUI-Manager, so its lock is headed with both. From the app
# registry, read when used (imported then: the app modules import this one).
def _lock_apps() -> dict[str, tuple[str, ...]]:
    from .apps import registry
    return {app.name: app.lock_pins for app in registry.APPS if app.lock_pins}


LOCK_APPS = View(_lock_apps)


def repo_lock_path(arch: str, app: str, locks_dir: str | None = None) -> str:
    """The committed lock for ``app`` on ``arch`` (it may not exist)."""
    return os.path.join(locks_dir or REPO_LOCKS_DIR, arch, f"{app}.txt")


def recorded_lock_path(cloudgpu_dir: str, arch: str, app: str) -> str:
    """The lock recorded on the filesystem for ``app`` on ``arch`` (it may not exist)."""
    return os.path.join(cloudgpu_dir, "locks", arch, f"{app}.txt")


def format_pins(pins: dict[str, str]) -> str:
    return " ".join(f"{app}={commit}" for app, commit in sorted(pins.items()))


def lock_pins(path: str) -> dict[str, str] | None:
    """The pins a lock was made for, from its header; None if it has no (readable) header."""
    try:
        with open(path) as f:
            return header_pins(f)
    except OSError:
        return None


def header_pins(lines) -> dict[str, str] | None:
    """The pins in a lock's header, from its lines; None if it has no (well-formed) header."""
    for line in lines:
        if line.startswith(HEADER):
            pins = {}
            for item in line[len(HEADER):].split():
                app, sep, commit = item.partition("=")
                if not sep:
                    return None
                pins[app] = commit
            return pins
        if line.strip() and not line.startswith("#"):
            return None  # the header comes before any requirement
    return None


def header_arch(lines) -> str | None:
    """The architecture in a lock's ``# arch:`` header line (before any requirement), or None."""
    for line in lines:
        if line.startswith(ARCH_HEADER):
            return line[len(ARCH_HEADER):].strip() or None
        if line.strip() and not line.startswith("#"):
            return None
    return None


def lock_names(path: str) -> set[str]:
    """The (lower-case) package names a lock installs."""
    names = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("-"):
                continue
            for sep in ("==", " @ ", "@", "===", ";"):
                line = line.split(sep, 1)[0]
            names.add(line.strip().lower().replace("_", "-"))
    return names


def find_lock(app: str, arch: str, pins: dict[str, str], cloudgpu_dir: str,
              *, locks_dir: str | None = None) -> tuple[str | None, list[tuple[str, dict | None]]]:
    """The lock in effect for ``app`` on ``arch`` (or None), and each lock looked at before it
    that was made for other pins (its path and the pins it was made for). Logs nothing.

    The repo lock if it was made for ``pins``, else the recorded one if it was, else none.
    """
    stale = []
    for path in (repo_lock_path(arch, app, locks_dir), recorded_lock_path(cloudgpu_dir, arch, app)):
        if not os.path.isfile(path):
            continue
        made_for = lock_pins(path)
        if made_for == pins:
            return path, stale
        stale.append((path, made_for))
    return None, stale


def choose_lock(app: str, arch: str, pins: dict[str, str], cloudgpu_dir: str,
                *, locks_dir: str | None = None) -> str | None:
    """The lock a fresh venv (or a rebuild) of ``app`` on ``arch`` installs, or None.

    The repo lock if it was made for ``pins``, else the recorded one if it was, else none. A lock
    for other pins is logged as stale and not installed.
    """
    lock, stale = find_lock(app, arch, pins, cloudgpu_dir, locks_dir=locks_dir)
    for path, made_for in stale:
        was = format_pins(made_for) if made_for else "no recorded pins"
        log(f"Package lock {path} was made for {was}, pins are now {format_pins(pins)}; "
            f"installing unlocked and recording a new lock; run `cloudgpu lock pull` to review it",
            "warn")
    if lock:
        phase(f"Installing {app} from its package lock {lock}")
    return lock


_CONSTRAINT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\s*===?\s*[^\s;@]+\s*(;.*)?$")


def constraint_lines(path: str) -> list[str]:
    """The lines of a lock a pip constraint file can hold: ``name==version`` (or ``===``), with an
    optional environment marker. Comments, options (``-e``, ``--extra-index-url`` ...) and direct
    references (``name @ file://...``) are left out: pip refuses them as constraints."""
    with open(path) as f:
        return [line.strip() for line in f if _CONSTRAINT.match(line.strip())]


def node_constraints(arch: str, cloudgpu_dir: str, *, app: str = "comfyui",
                     locks_dir: str | None = None,
                     pins_file: str | None = None) -> tuple[str | None, str | None, str]:
    """A pip constraint file from the lock in effect for ``app``'s venv on ``arch``, for a custom
    node's requirements: ``(constraint file, lock, message)``.

    The lock is chosen as a fresh venv chooses it (find_lock, current pins from pins.json); a lock
    for other pins, or for the other architecture, is never a constraint, and then the file and
    lock are None and the message says the requirements install unconstrained. The file is
    written by the caller's user (the provisioning user, not cloudgpu-app), 0644 so pip as
    cloudgpu-app can read it; the caller deletes it after pip.
    """
    from .pins import load_pins
    all_pins = load_pins(pins_file)
    pins = {name: all_pins[name].commit for name in LOCK_APPS[app]}
    lock, stale = find_lock(app, arch, pins, cloudgpu_dir, locks_dir=locks_dir)
    notes = []
    for path, made_for in stale:
        was = format_pins(made_for) if made_for else "no recorded pins"
        notes.append(f"  ! package lock {path} was made for {was}, pins are now "
                     f"{format_pins(pins)}: not used as a constraint")
    if not lock:
        notes.append(f"  · no {app} package lock in effect for {arch}: "
                     f"custom node requirements install unconstrained")
        return None, None, "\n".join(notes)
    fd, constraints = tempfile.mkstemp(prefix=f"cloudgpu-{app}-constraints.", suffix=".txt")
    try:
        with os.fdopen(fd, "w") as f:
            f.write("".join(line + "\n" for line in constraint_lines(lock)))
        os.chmod(constraints, 0o644)
    except BaseException:
        try:
            os.unlink(constraints)
        except OSError:
            pass
        raise
    notes.append(f"  · custom node requirements constrained by the {app} package lock {lock}")
    return constraints, lock, "\n".join(notes)


def lock_install_args(lock: str, index_url: str | None) -> list[str]:
    """pip install arguments for a lock: exactly its versions, nothing resolved beyond it, with
    the torch CUDA index as an extra index so torch, torchvision and torchaudio come at theirs."""
    args = ["--no-deps", "-r", lock]
    if index_url:
        args += ["--extra-index-url", index_url]
    return args


def write_lock(cloudgpu_dir: str, arch: str, app: str, pins: dict[str, str], freeze: str) -> str:
    """Record ``freeze`` as the lock for ``app`` on ``arch``, atomically, 0644 in 0755 dirs.

    Runs in the installer (ubuntu), never as cloudgpu-app, so cloudgpu-app can't write it.
    """
    path = recorded_lock_path(cloudgpu_dir, arch, app)
    directory = os.path.dirname(path)
    for d in (os.path.dirname(directory), directory):
        os.makedirs(d, exist_ok=True)
        os.chmod(d, 0o755)
    body = "".join(line + "\n" for line in freeze.splitlines()
                   if line.strip() and not line.startswith(HEADER) and not line.startswith(ARCH_HEADER))
    text = f"{HEADER} {format_pins(pins)}\n{ARCH_HEADER} {arch}\n{body}"
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=f".{app}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    log(f"Recorded package lock {path}")
    return path


def install_lock(venv_dir: str, lock: str, *, install, check, index_url: str | None) -> None:
    """Install ``lock`` into a new venv, then check torch's CUDA. Raises RuntimeError naming the
    lock if pip fails or CUDA doesn't work after it.

    The installer passes its own pip_install (which runs pip as cloudgpu-app) and check_torch_cuda,
    as for service.ensure_torch. The lock replaces ensure_torch's torch install and the ``-r``
    installs: ``--no-deps`` so nothing beyond the lock is resolved.
    """
    from .run_as_app import CouldNotRun
    try:
        install(venv_dir, *lock_install_args(lock, index_url), timeout=1800)
    except CouldNotRun:
        raise
    except Exception as e:
        raise RuntimeError(f"Installing the package lock {lock} failed ({e}); fix or remove the "
                           f"lock, or move it forward with `cloudgpu lock pull`") from e
    if not check(venv_dir):
        raise RuntimeError(f"PyTorch CUDA doesn't work in the venv installed from the package "
                           f"lock {lock}")


def record_lock(venv_dir: str, cloudgpu_dir: str, arch: str, app: str, pins: dict[str, str],
                *, step) -> str | None:
    """Record the venv's ``pip freeze`` as the lock for ``app`` on ``arch``.

    ``step`` is the installer's app_step: freeze runs the venv's pip, so it runs as cloudgpu-app;
    only the file is written here, as the installer's user. A freeze that fails warns and records
    nothing (the install itself worked); one that can't run as cloudgpu-app raises.
    """
    from .run_as_app import CouldNotRun
    pip = os.path.join(venv_dir, "bin", "pip")
    try:
        result = step([pip, "freeze", "--exclude-editable"],
                      env={"PATH": os.environ.get("PATH", os.defpath)}, capture=True, timeout=300)
    except CouldNotRun:
        raise
    except Exception as e:
        log(f"Couldn't record a package lock for {app} ({e}); the install itself is fine", "warn")
        return None
    return write_lock(cloudgpu_dir, arch, app, pins, result.stdout)
