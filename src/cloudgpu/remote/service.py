"""systemd service management for app servers. Stdlib-only; runs on the instance.

A *service spec* is a dict: {"name", "exec_start", "workdir", "port"} plus an optional
"rw_paths" list (the only directories the app may write; defaults to [workdir]) and optional "app_dir",
"venv_dir" and "custom_nodes" (what a restart is decided on, see started_from.py). Apps that are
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

import glob
import os
import pwd
import stat
import tempfile
import time
from collections.abc import Collection
from pathlib import Path
from typing import Any, Callable

from . import started_from
from .frozen import resolve_as_app, write_frozen
from .run_as_app import app_step
from .utils import (APP_USER, LEGACY_SHARED_MARKER, PIP_GUARD_MODULE, PIP_GUARD_PTH,
                    SEALED_MARKER, is_sealed, log, phase, pip_install,
                    run, torch_index_url)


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
Environment=PYTHONNOUSERSITE=1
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
SHARED_MARKER = LEGACY_SHARED_MARKER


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
    """Make sure ``cloudgpu-app`` exists, so venv checks can run as it (it reads, never writes,
    a sealed venv). The venv is no longer shared with it (4.4): see seal_venv."""
    ensure_app_user()


def seal_venv(venv_dir: str, *, run: Callable[..., Any] | None = None) -> None:
    """Make ``venv_dir`` the installer's and writable by nobody else, then mark it sealed (4.4).

    cloudgpu-app reads and runs it (a+rX) but can't write any file or directory in it, so the
    installer's pip, which runs the venv's Python, never loads a file cloudgpu-app wrote. setgid
    goes, so nothing created later inherits the cloudgpu-app group. Only for a venv the installer
    has just made: one an earlier version shared is rebuilt (discard_unsealed_venv), not sealed,
    because sealing wouldn't remove a file already planted in it. The marker goes last, by
    ``install``, which replaces a symlink rather than following it.
    """
    run = run or globals()["run"]
    user = pwd.getpwuid(os.getuid())
    import grp
    group = grp.getgrgid(user.pw_gid).gr_name
    run(["sudo", "chown", "-hR", f"{user.pw_name}:{group}", venv_dir])
    run(["sudo", "chmod", "-R", "go-w,a+rX", venv_dir])
    run(["sudo", "find", venv_dir, "-type", "d", "-exec", "chmod", "g-s", "{}", "+"])
    run(["sudo", "rm", "-f", os.path.join(venv_dir, SHARED_MARKER)])
    install_pip_guard(venv_dir, owner=user.pw_name, group=group, run=run)
    run(["sudo", "install", "-m", "644", "-o", user.pw_name, "-g", group, "/dev/null",
         os.path.join(venv_dir, SEALED_MARKER)])


def install_pip_guard(venv_dir: str, *, owner: str, group: str,
                      run: Callable[..., Any]) -> None:
    """Put the pip guard (pip_guard.py) and its .pth in each site-packages of ``venv_dir``, owned
    by the installer, 0644 (4.4 part 3).

    In the sealed venv a `pip install` by cloudgpu-app (ComfyUI-Manager installing a node's
    requirements) then stops with a message pointing at provisioning, rather than failing on a
    permission error or falling back to ``--user``. Written from private temp files by
    ``install``, which replaces a symlink rather than following it.
    """
    sources = {
        PIP_GUARD_MODULE: Path(__file__).with_name("pip_guard.py").read_text(),
        PIP_GUARD_PTH: "import _cloudgpu_pip_guard\n",
    }
    for site in sorted(glob.glob(os.path.join(venv_dir, "lib", "python*", "site-packages"))):
        for name, text in sources.items():
            fd, tmp = tempfile.mkstemp(prefix="cloudgpu-pip-guard.")
            try:
                with os.fdopen(fd, "w") as f:
                    f.write(text)
                run(["sudo", "install", "-m", "644", "-o", owner, "-g", group, tmp,
                     os.path.join(site, name)])
            finally:
                os.unlink(tmp)


def discard_unsealed_venv(venv_dir: str, *, unit: str,
                          wipe: Callable[..., None] | None = None) -> bool:
    """Remove a venv this version didn't seal, so it is rebuilt; True if one was removed.

    A venv an earlier version left shared read/write with cloudgpu-app (or the 4.1 migration
    moved into place, or a build that stopped before its seal) may hold a file cloudgpu-app
    planted, which making it read-only wouldn't remove. A sealed one is kept (quick `up`, 3.9).
    """
    if not os.path.lexists(venv_dir) or is_sealed(venv_dir):
        return False
    log(f"{venv_dir} isn't sealed against cloudgpu-app (an earlier version shared it); "
        f"rebuilding it", "warn")
    (wipe or globals()["wipe_venv"])(venv_dir, unit=unit)  # the installer's own, as its tests stub it
    return True


def create_venv(venv_dir: str, *, run: Callable[..., Any] | None = None,
                install: Callable[..., None] | None = None) -> None:
    """Make a new venv as the installer, seal it, and upgrade its pip as the installer, so it has
    ``install --report`` (pip 22.2+) for frozen.resolve_as_app.

    The installer passes its own ``run`` and ``install`` (pip_install), as for ensure_torch, so
    each command is the one it imports (and that its tests stub, in-process)."""
    run = run or globals()["run"]
    install = install or globals()["pip_install"]
    os.makedirs(os.path.dirname(venv_dir), exist_ok=True)
    run(["python3", "-m", "venv", venv_dir])
    globals()["seal_venv"](venv_dir, run=run)
    install(venv_dir, "--upgrade", "pip", timeout=300)


def install_requirements_as_app(venv_dir: str, requirements: str, *, timeout: int,
                                constraints: str | None = None,
                                vcs_allow: Collection[str] = ()) -> None:
    """Install what ``requirements`` names into a sealed venv: resolved as cloudgpu-app, installed
    by the installer from a frozen list.

    ``requirements`` (an app's or a custom node's, under apps/) is cloudgpu-app-writable, so only
    cloudgpu-app's pip reads it, with ``--dry-run`` (frozen.resolve_as_app). What it would install
    is frozen to strict ``name==version`` lines in an installer-owned file, which the installer's
    pip installs with ``--no-deps`` from the installer's own indexes (PyPI, plus the torch CUDA
    index); an ``--index-url`` the requirements file names isn't passed on. ``vcs_allow`` is for
    an app's own requirements only (AI Toolkit's git diffusers, 4.4-vcs): git requirements from
    those repositories are frozen to their exact commit (frozen.parse_report); custom nodes never
    pass one. Raises NotFrozen,
    CouldNotRun or UnsafePipInput rather than install anything else.
    """
    index_url = torch_index_url()
    lines = resolve_as_app(venv_dir, requirements, constraints=constraints, index_url=index_url,
                           vcs_allow=vcs_allow, timeout=timeout)
    if not lines:
        log(f"Nothing new to install for {requirements}")
        return
    frozen = write_frozen(lines, vcs_allow=vcs_allow)
    try:
        args = ["--no-deps", "-r", frozen]
        if index_url:
            args += ["--extra-index-url", index_url]
        pip_install(venv_dir, *args, timeout=timeout)
    finally:
        os.unlink(frozen)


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
    phase("Checking PyTorch CUDA availability...")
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
    phase("Installing matching torchvision and torchaudio in venv...")
    install(venv_dir, "--no-deps", "torchvision", "torchaudio", timeout=600)


def wipe_venv(venv_dir: str, *, unit: str) -> None:
    """Stop the app's service ``unit``, then remove its venv so it can be rebuilt, or raise.

    The service is stopped first (0.7-fix2): the venvs are on NFS, where a file a running process
    still holds open becomes a `.nfs*` file when deleted and can't be removed, so rm fails and
    leaves the venv half-deleted under a process still running from it. `systemctl stop` returns
    once the unit's processes have exited (or its stop timeout killed them). A unit that doesn't
    exist yet (a fresh instance) or is already stopped is fine. install/recover start the service
    again afterwards (_setup_service).

    It's root's rm because neither user can be relied on: cloudgpu-app can't write the venvs
    directory, and ubuntu may not have the group yet on a new instance (`usermod -aG` doesn't
    reach a process that's already running).
    rm runs nothing from the venv, and doesn't follow symlinks in it.
    """
    started_from.forget(unit, "its venv was rebuilt", run=run)
    stop_service(unit)
    result = run(["sudo", "rm", "-rf", venv_dir], timeout=1800, check=False, capture=True)
    if result.returncode != 0 or os.path.lexists(venv_dir):
        raise RuntimeError(_wipe_failure(venv_dir, unit, result.stderr or ""))


# systemctl stop's exit status for a unit that isn't loaded (doesn't exist yet).
_UNIT_NOT_LOADED = 5


def stop_service(name: str) -> None:
    """Stop the service ``name`` and wait for its processes to exit; a missing or already
    stopped unit is not an error. Anything else is logged: the rm that follows says what's left."""
    result = run(["sudo", "systemctl", "stop", name], check=False, capture=True)
    if result.returncode not in (0, _UNIT_NOT_LOADED):
        detail = (result.stderr or "").strip()
        log(f"Couldn't stop service '{name}' (exit {result.returncode}){': ' + detail if detail else ''}",
            "warn")


def _wipe_failure(venv_dir: str, unit: str, stderr: str, shown: int = 10) -> str:
    """What a failed wipe says: which files rm couldn't remove, and what may still hold them."""
    left = [line.split("'")[1] for line in stderr.splitlines()
            if line.startswith("rm: cannot remove '") and line.count("'") >= 2]
    message = f"Couldn't remove {venv_dir}"
    if left:
        message += f": {len(left)} path(s) could not be removed, including " + \
            ", ".join(left[:shown]) + (" ..." if len(left) > shown else "")
    return (message + f". Something may still hold them open: a process still running from this "
            f"venv after service '{unit}' was stopped (on NFS a deleted file that is still open "
            f"stays behind as .nfs*).")


def install_service(spec: dict[str, Any], *, always: bool = False,
                    restart_later: bool = False) -> None:
    """Write + enable the systemd unit for ``spec`` and make sure it runs what is there now.

    A running service is restarted only when it needs it (2.4), because that stops everything it
    started: it is left alone when nothing it was started from changed (started_from.py) and it
    stays up across a settle. An old, unsandboxed process has another unit, so it is replaced.

    ``always``: restart it whatever the comparison says (`cloudgpu provision`). ``restart_later``:
    the caller restarts it itself after provisioning, so a running one isn't restarted here too.
    Raises if the service doesn't stay up; only one that does gets a record.
    """
    name = spec["name"]
    ensure_app_user()
    migrate_ownership(rw_paths(spec))
    unit = unit_text(spec)
    fd, tmp = tempfile.mkstemp(prefix=f"cloudgpu-{name}.", suffix=".service")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(unit)
        run(["sudo", "install", "-m", "644", tmp, f"/etc/systemd/system/{name}.service"])
    finally:
        os.unlink(tmp)
    run(["sudo", "systemctl", "daemon-reload"])

    # A state that can't be read counts as running: restart covers both.
    stopped = service_active(name) in ("inactive", "failed")
    if restart_later and not stopped:
        run(["sudo", "systemctl", "enable", name])
        log(f"Not restarting {name} yet: it is restarted after provisioning.")
        return
    # Read before the start, so a change made while it starts shows up next time.
    now = started_from.current(spec, unit)
    if not stopped:
        reasons = (["`cloudgpu provision` always restarts its apps"] if always
                   else started_from.why_restart(name, now) or _why_unhealthy(name))
        if not reasons:
            run(["sudo", "systemctl", "enable", name])
            log(f"Left {name} running: nothing it uses changed.")
            return
        log(f"Restarting {name}: {started_from.in_words(reasons)}")
    else:
        log(f"Starting {name}: it wasn't running.")
    started_from.forget(name, "its last start wasn't confirmed", run=run)
    run(["sudo", "systemctl", "enable", "--now", name])
    if not stopped:  # enable --now leaves an already-running process alone
        run(["sudo", "systemctl", "restart", name])
    confirm_running(name)
    started_from.save(name, now, run=run)
    log(f"Service '{name}' enabled and started (systemd, restarts on boot/crash).")


def _why_unhealthy(name: str) -> list[str]:
    """Why a service that reads as running isn't, by confirm_running's test; [] if it stays up."""
    before = service_props(name)
    time.sleep(SETTLE_SECONDS)
    up, active, sub, restarts = _running(before, service_props(name), SETTLE_SECONDS)
    return [] if up else [f"it isn't staying up ({active}/{sub}, restarts: {restarts})"]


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


def restart_services(specs: list[dict[str, Any]], *, always: bool = False) -> dict[str, str]:
    """After provisioning: restart each service that needs it (all of them with ``always``).

    Goes on after one fails, and returns the failures as {name: error}. When it returns none,
    every service has been through a settle since it was last started or left running.
    """
    failures: dict[str, str] = {}
    for spec in specs:
        try:
            install_service(spec, always=always)
        except Exception as e:
            failures[spec["name"]] = str(e) or type(e).__name__
            log(f"Couldn't make sure {spec['name']} is running: {failures[spec['name']]}", "error")
    return failures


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
