"""systemd service management for app servers. Stdlib-only; runs on the instance.

A *service spec* is a dict: {"name", "exec_start", "workdir", "port"} plus an optional
"rw_paths" list (the only directories the app may write; defaults to [workdir]). Apps that are
long-running servers (e.g. ComfyUI) return one from ``AppInstaller.service_spec()``; we
install it as a system unit so it auto-starts on boot and restarts on crash.

The instance's filesystem (where exec_start/workdir live) is the persistent identity, but
``/etc/systemd/system`` is instance-local, so the unit is re-created on every fresh
instance through the normal install/recover path. Needs passwordless sudo (Lambda Ubuntu).

App services never run as ``ubuntu`` (which has passwordless sudo, and so could read
the root-only Lambda key in /etc/cloudgpu). They run as the unprivileged system user
``cloudgpu-app`` (no login shell, no sudo) inside a systemd sandbox: the whole OS is
read-only, /home is hidden, and only the app's own dirs on the persistent filesystem plus
its private HOME/tmp are writable. Provisioning, setup and auto-terminate stay ubuntu/root.

Persistent filesystems written by earlier (ubuntu-run) versions are shared through the
``cloudgpu-app`` group: ``migrate_ownership`` (run before every service install, and a no-op on a tree it already
finished) gives the group read/write on the app's dirs, with setgid dirs so new files inherit it;
``ubuntu`` joins the group so provisioning can keep writing there too.
"""

from __future__ import annotations

import os
import pwd
import stat
import time
from typing import Any, Callable

from .run_as_app import app_step
from .utils import APP_USER, log, run


APP_HOME = f"/var/lib/{APP_USER}"  # instance-local; owned by APP_USER (caches live here)


def rw_paths(spec: dict[str, Any]) -> list[str]:
    """The app's writable dirs on the persistent filesystem (excluding its HOME)."""
    return list(spec.get("rw_paths") or [spec["workdir"]])


def unit_text(spec: dict[str, Any]) -> str:
    """Render the systemd unit for a service spec (pure; testable without sudo)."""
    writable = " ".join([*rw_paths(spec), APP_HOME])
    return f"""[Unit]
Description=cloudgpu {spec['name']}
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User={APP_USER}
Group={APP_USER}
UMask=0002
Environment=HOME={APP_HOME}
WorkingDirectory={spec['workdir']}
ExecStart={spec['exec_start']}
Restart=always
RestartSec=3
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
ReadWritePaths={writable}

[Install]
WantedBy=multi-user.target
"""


def ensure_app_user() -> None:
    """Create the unprivileged ``cloudgpu-app`` user + its HOME (idempotent).

    System user, own group, no login shell, not in sudo. The provisioning user
    (``ubuntu``) joins its group so both can write the shared app dirs.
    """
    try:
        pwd.getpwnam(APP_USER)
    except KeyError:
        run(["sudo", "useradd", "--system", "--user-group", "--home-dir", APP_HOME,
             "--no-create-home", "--shell", "/usr/sbin/nologin", APP_USER])
        log(f"Created unprivileged service user '{APP_USER}'.")
    run(["sudo", "install", "-d", "-o", APP_USER, "-g", APP_USER, "-m", "750", APP_HOME])
    run(["sudo", "usermod", "-aG", APP_USER, pwd.getpwuid(os.getuid()).pw_name])


# Left at the top of a tree once all of migrate_ownership's commands succeeded on it. A tree
# without it (one from an earlier, ubuntu-run version, a new clone or venv, one whose migration
# stopped part way) is walked; one with it isn't, because the walk touches every file and on the
# NFS filesystem costs minutes per tree on every `up` (plan item 3.9). Being inside the tree, it
# goes when the tree does (a wiped venv, a re-cloned app).
SHARED_MARKER = ".cloudgpu-app-shared"


def is_shared(path: str) -> bool:
    """Whether migrate_ownership already finished on ``path`` (its marker is a regular file)."""
    try:
        return stat.S_ISREG(os.lstat(os.path.join(path, SHARED_MARKER)).st_mode)
    except OSError:
        return False


def migrate_ownership(paths: list[str]) -> None:
    """Share ``paths`` with the ``cloudgpu-app`` group, once per tree (safe to re-run).

    Group gets read/write (models readable; outputs, custom_nodes, venvs writable);
    dirs get setgid so files created later by either user keep the group. ``-h`` so a
    symlink planted by app code can't redirect the chgrp onto a system file (chmod -R
    already skips symlinks). A tree already marked shared (is_shared) is left alone: setgid
    dirs and the app's UMask=0002 keep what is written there later shared. The marker is
    written only after all three commands succeeded, by ``install``, which replaces a symlink
    rather than following it.
    """
    for path in paths:
        if not os.path.isdir(path) or is_shared(path):
            continue
        run(["sudo", "chgrp", "-hR", APP_USER, path])
        run(["sudo", "chmod", "-R", "g+rwX", path])
        run(["sudo", "find", path, "-type", "d", "-exec", "chmod", "g+s", "{}", "+"])
        run(["sudo", "install", "-m", "644", "-g", APP_USER, "/dev/null",
             os.path.join(path, SHARED_MARKER)])


def prepare_app_dir(app_dir: str) -> None:
    """Make sure ``cloudgpu-app`` exists and can write ``app_dir``, so steps can run as it there.

    A new instance may have neither the user nor a shared directory: a filesystem from an earlier
    (ubuntu-run) version has files only ubuntu can change, including an old build's. Raises if
    it can't, and the step that needed it must not go ahead.
    """
    ensure_app_user()
    migrate_ownership([app_dir])


def prepare_venv_checks(venv_dir: str) -> None:
    """Make sure ``cloudgpu-app`` exists and can read and write ``venv_dir``, so checks and
    installs can run as it.

    Not for read-only callers: this creates the user and changes ownership. On a new
    instance the user doesn't exist yet, and a venv from an earlier (ubuntu-run) version
    may not have been migrated, so install and recovery call this before checking.
    """
    ensure_app_user()
    migrate_ownership([venv_dir])


def install_requirements_as_app(venv_dir: str, requirements: str, *, timeout: int) -> None:
    """``pip install -r`` as cloudgpu-app, because pip builds what a requirements file names.

    cloudgpu-app can write those files, and ubuntu has passwordless sudo. Raises if it can't run or
    pip fails. The venv must already be shared with cloudgpu-app: ensure_torch does that, and runs
    before this in every install and rebuild. Nothing installs as ubuntu any more, so there are no
    files of ubuntu's to share again here. No token reaches pip: a requirements file that needs
    one has to get it some other way. PATH is for sdist compiles, as sudo may reset it. pip's cache
    and temp files go to cloudgpu-app's own HOME and /tmp, and it streams its output.
    """
    pip = os.path.join(venv_dir, "bin", "pip")
    app_step([pip, "install", "-r", requirements],
             env={"PATH": os.environ.get("PATH", os.defpath)}, timeout=timeout)


def ensure_torch(venv_dir: str, *, prepare: Callable[[str], None], check: Callable[[str], bool],
                 install_torch: Callable[..., None], install: Callable[..., None]) -> None:
    """Make sure the venv has a working CUDA PyTorch, plus matching torchvision/torchaudio.

    The one torch step for every installer's install and venv rebuild, run before any ``-r``
    install so a requirements file can't settle which torch the venv gets: check (as
    cloudgpu-app), install CUDA torch if that fails, check again and raise if it still fails.

    The installer passes its own prepare_venv_checks, check_torch_cuda, pip_install_torch and
    pip_install, so each step is the one it imports (and that its tests stub, in-process). Both
    installs run pip as cloudgpu-app (utils.pip_install), which ``prepare`` makes possible.
    """
    log("Checking PyTorch CUDA availability...")
    prepare(venv_dir)
    if not check(venv_dir):
        log("PyTorch CUDA not available via system packages, installing...", "warn")
        install_torch(venv_dir, timeout=600)
        if not check(venv_dir):
            log("PyTorch CUDA still not working after install!", "error")
            raise RuntimeError("Failed to get PyTorch with CUDA support")
    else:
        log("PyTorch with CUDA is available via system packages")

    # Always install torchvision/torchaudio into the venv so they match its torch.
    log("Installing matching torchvision and torchaudio in venv...")
    install(venv_dir, "--no-deps", "torchvision", "torchaudio", timeout=600)


def wipe_venv(venv_dir: str) -> None:
    """Remove a venv so it can be rebuilt, or raise.

    It's root's rm because neither user can be relied on: cloudgpu-app can't write the venvs
    directory, and ubuntu may not have the group yet on a new instance (`usermod -aG` doesn't
    reach a process that's already running).
    rm runs nothing from the venv, and doesn't follow symlinks in it.
    """
    run(["sudo", "rm", "-rf", venv_dir], timeout=1800)
    if os.path.lexists(venv_dir):
        raise RuntimeError(f"Couldn't remove {venv_dir}")


def install_service(spec: dict[str, Any]) -> None:
    """Write + enable + start the systemd unit for ``spec`` (idempotent)."""
    name = spec["name"]
    ensure_app_user()
    migrate_ownership(rw_paths(spec))
    tmp = f"/tmp/cloudgpu-{name}.service"
    with open(tmp, "w") as f:
        f.write(unit_text(spec))
    run(["sudo", "install", "-m", "644", tmp, f"/etc/systemd/system/{name}.service"])
    os.remove(tmp)
    run(["sudo", "systemctl", "daemon-reload"])
    run(["sudo", "systemctl", "enable", "--now", name])
    # enable --now leaves an already-running process alone; restart so an instance
    # upgraded in place stops running the old (ubuntu, unsandboxed) process right away.
    run(["sudo", "systemctl", "restart", name])
    confirm_running(name)
    log(f"Service '{name}' enabled and started (systemd, restarts on boot/crash).")


# How long a started service must stay up before install believes it. systemd accepts a
# Type=simple start before the process has run, and Restart=always / RestartSec=3 (unit_text)
# then hides a process that exits at once behind restarts, so this covers more than one cycle.
SETTLE_SECONDS = 10
JOURNAL_LINES = 20


def service_props(name: str) -> dict[str, str]:
    """The service's ActiveState, SubState and NRestarts from ``systemctl show`` ({} if unreadable)."""
    result = run(["systemctl", "show", "-p", "ActiveState,SubState,NRestarts", name],
                 capture=True, check=False)
    props: dict[str, str] = {}
    for line in (getattr(result, "stdout", "") or "").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            props[key.strip()] = value.strip()
    return props


def _restarts(props: dict[str, str]) -> int | None:
    try:
        return int(props["NRestarts"])
    except (KeyError, ValueError):
        return None


def _running(before: dict[str, str], after: dict[str, str], settle: float) -> tuple[bool, str, str, str]:
    """Whether a service read before and after a settle stayed up, and what systemd reports.

    Up means ActiveState=active, SubState=running, and NRestarts no higher than before the
    settle. Returns (up, ActiveState, SubState, restarts in words); unreadable is not up.
    """
    active, sub = after.get("ActiveState", "unknown"), after.get("SubState", "unknown")
    restarts_before, restarts_after = _restarts(before), _restarts(after)
    restarted = (restarts_after is None or restarts_before is None
                 or restarts_after > restarts_before)
    restarts = "unknown" if restarts_after is None else str(restarts_after)
    if restarts_before is not None and restarts_after is not None:
        restarts = f"{restarts_after - restarts_before} in {settle:g}s"
    return active == "active" and sub == "running" and not restarted, active, sub, restarts


def _journal_tail(name: str) -> str:
    journal = run(["sudo", "journalctl", "-u", name, "-n", str(JOURNAL_LINES), "--no-pager"],
                  capture=True, check=False)
    return (getattr(journal, "stdout", "") or "").strip() or "(no journal output)"


def confirm_running(name: str, *, settle: float = SETTLE_SECONDS) -> None:
    """Raise unless ``name`` is still up ``settle`` seconds after a start, without having restarted.

    The error names the service, says what systemd reports, and ends with the last lines
    of its journal, so install and recover fail saying why.
    """
    before = service_props(name)
    time.sleep(settle)
    up, active, sub, restarts = _running(before, service_props(name), settle)
    if up:
        return
    raise RuntimeError(f"Service '{name}' didn't stay up after starting: {active}/{sub}, "
                       f"restarts: {restarts}. Last journal lines:\n{_journal_tail(name)}")


def verify_services(names: list[str], *, settle: float = SETTLE_SECONDS) -> list[dict[str, Any]]:
    """What systemd says of each service, by confirm_running's test, after one settle for all.

    Read-only (`up`'s verify step): starts and restarts nothing. Each entry is {"name", "ok",
    "active", "sub", "restarts", "journal"}; the journal's last lines only for one that isn't ok.
    ``settle`` 0 is a single look, for services recovery confirmed a moment ago.
    """
    before = {name: service_props(name) for name in names}
    time.sleep(settle)
    report = []
    for name in names:
        up, active, sub, restarts = _running(before[name], service_props(name), settle)
        report.append({"name": name, "ok": up, "active": active, "sub": sub, "restarts": restarts,
                       "journal": "" if up else _journal_tail(name)})
    return report


def restart_service(name: str) -> None:
    """Restart a service (e.g. after provisioning adds custom nodes)."""
    run(["sudo", "systemctl", "restart", name])
    log(f"Service '{name}' restarted.")


def app_status(status: str, service: str) -> str:
    """An app's status given its service state: "installed" only while the service is active.

    Otherwise it says what the service is ("service-inactive", "service-unknown", ...).
    """
    if status == "installed" and service != "active":
        return f"service-{service}"
    return status


def service_active(name: str) -> str:
    """Return the service's systemd state ('active', 'inactive', ...); best-effort."""
    try:
        result = run(["systemctl", "is-active", name], capture=True, check=False)
        return result.stdout.strip() or "unknown"
    except Exception:
        return "unknown"
