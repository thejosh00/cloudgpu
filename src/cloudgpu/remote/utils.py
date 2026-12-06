"""Shared utilities for remote scripts. Stdlib-only."""

from __future__ import annotations

import os
import pwd
import stat
import subprocess
import sys
import time

# APP_USER: the unprivileged user that runs app services and app-venv code.
from .run_as_app import APP_USER, CouldNotRun, app_step, run_stoppable

# Printed by every app-venv check before it does anything else, so a check that never got as
# far as running (sudo refused, venv unreadable) can't be mistaken for one that failed.
_CHECK_STARTED = "cloudgpu-venv-check-started"


class VenvCheckUnavailable(RuntimeError):
    """An app-venv check couldn't run to a conclusion, so it says nothing about the venv."""


def run(
    cmd: list[str],
    *,
    cwd: str | None = None,
    env: dict | None = None,
    timeout: int = 600,
    check: bool = True,
    capture: bool = False,
    clean_env: bool = False,
) -> subprocess.CompletedProcess:
    """Run a subprocess with sensible defaults (``clean_env``: ``env`` is the whole environment).

    Args:
        cmd: Command and arguments.
        cwd: Working directory.
        env: Environment variables (merged with os.environ).
        timeout: Timeout in seconds.
        check: Raise CalledProcessError on non-zero exit.
        capture: Capture stdout/stderr instead of streaming.
    """
    full_env = None
    if clean_env:
        full_env = dict(env or {})
    elif env:
        full_env = {**os.environ, **env}

    if capture:
        return subprocess.run(
            cmd,
            cwd=cwd,
            env=full_env,
            timeout=timeout,
            check=check,
            capture_output=True,
            text=True,
        )
    else:
        return subprocess.run(
            cmd,
            cwd=cwd,
            env=full_env,
            timeout=timeout,
            check=check,
        )


# Left at the top of a venv by service.seal_venv once it is the installer's and nothing in it is
# writable by group or others. Only counts (is_sealed) when the installer owns it and the venv's
# top, bin and site-packages dirs are the installer's and not group/other-writable, so
# cloudgpu-app can't plant one: it can't write a sealed venv, and one it can write isn't sealed.
SEALED_MARKER = ".cloudgpu-sealed"
LEGACY_SHARED_MARKER = ".cloudgpu-app-shared"  # what earlier versions left on a shared venv
# The pip guard seal_venv puts in each site-packages (4.4 part 3, see pip_guard.py).
PIP_GUARD_MODULE = "_cloudgpu_pip_guard.py"
PIP_GUARD_PTH = "cloudgpu-pip-guard.pth"


class UnsafePipInput(RuntimeError):
    """A pip install as the installer was refused: the venv isn't sealed, or an input isn't one
    only the installer can write (an apps/ path, a symlink, a group-writable file, a VCS or
    local reference)."""


def installer_uid() -> int:
    return os.getuid()


def _owned_not_shared(path: str, *, directory: bool) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    kind_ok = stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode)
    return (kind_ok and st.st_uid in (installer_uid(), 0)
            and not st.st_mode & (stat.S_IWGRP | stat.S_IWOTH | stat.S_ISGID))


def is_sealed(venv_dir: str) -> bool:
    """Whether ``venv_dir`` is sealed: an installer-owned marker in an installer-owned venv whose
    top, bin and site-packages dirs nobody else can write, the installer's pip guard and its
    .pth in each site-packages, and no marker of an earlier shared venv. A few lstats, so a quick `up` (3.9) keeps a sealed venv without walking it."""
    if os.path.lexists(os.path.join(venv_dir, LEGACY_SHARED_MARKER)):
        return False
    if not _owned_not_shared(os.path.join(venv_dir, SEALED_MARKER), directory=False):
        return False
    dirs = [venv_dir, os.path.join(venv_dir, "bin"), os.path.join(venv_dir, "lib")]
    lib = os.path.join(venv_dir, "lib")
    try:
        for name in os.listdir(lib):
            dirs.append(os.path.join(lib, name))
            dirs.append(os.path.join(lib, name, "site-packages"))
    except OSError:
        pass
    if not all(_owned_not_shared(d, directory=True) for d in dirs if os.path.lexists(d)
               or d in (venv_dir,)):
        return False
    # Sealed before part 3 (no pip guard), or a guard that isn't the installer's: not sealed,
    # so it is rebuilt and ComfyUI-Manager's installs there get the provisioning message.
    return all(_owned_not_shared(os.path.join(d, name), directory=False)
               for d in dirs if d.endswith("site-packages") and os.path.lexists(d)
               for name in (PIP_GUARD_MODULE, PIP_GUARD_PTH))


_FILE_OPTIONS = ("-r", "--requirement", "-c", "--constraint")
_REFUSED_OPTIONS = ("-e", "--editable", "-f", "--find-links", "--src", "-t", "--target",
                    "--prefix", "--root")


def _check_input_file(path: str) -> None:
    real = os.path.abspath(path)
    if "apps" in real.split(os.sep):
        raise UnsafePipInput(f"{path} is under apps/, which cloudgpu-app can write; resolve it as "
                             f"cloudgpu-app and install the frozen list instead")
    if not _owned_not_shared(real, directory=False):
        raise UnsafePipInput(f"{path} isn't a regular file only the installer can write")


def check_pip_args(args: tuple[str, ...]) -> None:
    """Refuse any pip argument that could hand the installer's pip something cloudgpu-app wrote.

    Files (-r/-c) must be regular installer-owned files nobody else can write, never under apps/.
    Package arguments must be names (with a version spec), never a path, URL or VCS reference.
    """
    it = iter(args)
    for arg in it:
        opt, eq, value = arg.partition("=")
        if opt in _REFUSED_OPTIONS:
            raise UnsafePipInput(f"pip option {opt} isn't allowed in an install as the installer")
        if opt in _FILE_OPTIONS:
            _check_input_file(value if eq else next(it, ""))
            continue
        if arg in ("--index-url", "-i", "--extra-index-url", "--timeout"):
            next(it, None)  # chosen by the installer itself (the torch CUDA index)
            continue
        if arg.startswith("-"):
            continue
        if ("/" in arg or ":" in arg or arg.startswith(".") or "@" in arg
                or os.path.lexists(arg)):
            raise UnsafePipInput(f"{arg!r} isn't a package name; only names install as the "
                                 f"installer")


def pip_install(venv_dir: str, *args: str, timeout: int = 600) -> None:
    """Run pip install in a sealed venv as the installer (ubuntu), never as APP_USER.

    The venv's pip is a script run by the venv's Python, which loads every .pth file in
    site-packages first, so the venv must be sealed (is_sealed: nothing in it cloudgpu-app can
    write), and every file pip is given must be one only the installer can write (a package lock,
    or a frozen name==version list from frozen.write_frozen), never anything under apps/.
    Raises UnsafePipInput otherwise, before pip runs. Known gap (ARCHITECTURE.md, 4.4): the names
    in a frozen list were chosen by a cloudgpu-app-writable requirements file, so a package it
    names can carry a .pth that runs as the installer on the next install. Only PATH and HOME
    reach pip (no tokens), from /, with umask 022 so nothing it writes is group-writable.
    """
    if not is_sealed(venv_dir):
        raise UnsafePipInput(f"{venv_dir} isn't sealed; pip won't run in it as the installer")
    check_pip_args(args)
    pip = os.path.join(venv_dir, "bin", "pip")
    env = {"PATH": os.environ.get("PATH", os.defpath),
           "HOME": os.environ.get("HOME", "/"), "PIP_NO_INPUT": "1"}
    old = os.umask(0o022)
    try:
        run([pip, "install", *args], cwd="/", env=env, clean_env=True, timeout=timeout)
    finally:
        os.umask(old)


def requirements_present(path: str) -> bool:
    """Whether there's a requirements file to install. False only if nothing is there.

    cloudgpu-app controls this path. A broken symlink counts as present, so pip fails on it rather
    than the install being skipped quietly, and a directory the caller can't enter raises. It's
    lstat, so the caller doesn't read or follow anything.
    """
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    return True


def venv_python(venv_dir: str) -> str:
    """Get the python executable path for a venv."""
    return os.path.join(venv_dir, "bin", "python3")


def run_venv_check(venv_dir: str, code: str, timeout: int = 600) -> bool:
    """Run ``code`` with a venv's Python as APP_USER; True if it succeeded.

    App code can write the venv, so its Python must never run as ``ubuntu``, which has
    passwordless sudo. sudo resets the environment, so secrets don't reach it either.

    False is a verdict: the check ran and failed, or the venv has no Python. Raises
    VenvCheckUnavailable when the check couldn't run to a conclusion, because callers
    rebuild a venv on False and that must not happen to a good one.
    """
    python = venv_python(venv_dir)
    if not os.path.exists(python):
        return False
    try:
        pwd.getpwnam(APP_USER)
    except KeyError:
        raise VenvCheckUnavailable(f"user '{APP_USER}' doesn't exist yet") from None
    try:
        # From / (ubuntu's cwd may be unreadable to APP_USER, or hold planted modules), and on a
        # timeout nothing the check started is left running as APP_USER.
        result = run_stoppable(
            ["sudo", "-n", "-H", "-u", APP_USER, "--", python, "-c",
             f"print({_CHECK_STARTED!r}, flush=True)\n{code}"],
            capture=True, timeout=timeout,
        )
    except (subprocess.TimeoutExpired, OSError) as e:
        raise VenvCheckUnavailable(f"couldn't run as '{APP_USER}': {e}") from e
    if _CHECK_STARTED not in result.stdout:
        raise VenvCheckUnavailable(
            f"couldn't run as '{APP_USER}': {result.stderr.strip() or 'no output'}")
    return result.returncode == 0


def trust_repo_as_app(repo: str) -> None:
    """Let APP_USER's git use a repo another user cloned, which it otherwise calls dubious.

    Older gits ignore `-c safe.directory`, so this has to be APP_USER's global config. That lives
    in its instance-local HOME, so every new instance needs this again. It names this one repo,
    and it doesn't reach ubuntu's own git.
    """
    app_step(["git", "config", "--global", "--add", "safe.directory", repo], timeout=60)


def _has_commit_as_app(repo: str, commit: str) -> bool:
    result = app_step(["git", "-C", repo, "cat-file", "-e", f"{commit}^{{commit}}"],
                      capture=True, check=False, timeout=60)
    return result.returncode == 0


def checkout_pin_as_app(repo: str, pin) -> str:
    """Move the checkout at ``repo`` to ``pin.commit`` (a pins.Pin) as APP_USER, and return it.

    Never pulls: the commit is fetched from ``pin.repo`` only if the checkout doesn't have it,
    then checked out detached. Run as APP_USER because a hook or config in .git is theirs to
    write; the caller has already trusted the repo (trust_repo_as_app). Not forced, so a file
    of the person's that a restore put over the repo's is never overwritten (git refuses
    instead). Raises RuntimeError naming app, repo and commit if upstream doesn't have it.
    """
    if not _has_commit_as_app(repo, pin.commit):
        log(f"Fetching {pin.app} pinned commit {pin.commit[:12]} from {pin.repo}...")
        # By sha first (GitHub serves any reachable commit), then every branch and tag.
        for refspec in ([pin.commit], ["+refs/heads/*:refs/remotes/origin/*", "--tags"]):
            app_step(["git", "-C", repo, "fetch", pin.repo, *refspec], check=False, timeout=600)
            if _has_commit_as_app(repo, pin.commit):
                break
        else:
            raise RuntimeError(
                f"{pin.app}: pinned commit {pin.commit} could not be fetched from {pin.repo} "
                f"(not there, or the repo couldn't be reached); "
                f"{repo} was left as it was. Fix the pin in src/cloudgpu/remote/pins.json.")
    app_step(["git", "-C", repo, "checkout", "--quiet", "--detach", pin.commit], timeout=600)
    head = app_step(["git", "-C", repo, "rev-parse", "HEAD"], capture=True, timeout=60).stdout.strip()
    if head != pin.commit:
        raise RuntimeError(f"{pin.app}: {repo} is at {head}, not at its pin {pin.commit}.")
    return head


def git_version_as_app(repo: str) -> str | None:
    """The repo's short commit hash, or None if it couldn't be read. Read-only.

    `status` comes through here, so a user that doesn't exist yet means no sudo at all.
    """
    try:
        pwd.getpwnam(APP_USER)
    except KeyError:
        return None
    try:
        result = app_step(["git", "-C", repo, "rev-parse", "--short", "HEAD"],
                          capture=True, check=False, timeout=60)
    except (CouldNotRun, subprocess.TimeoutExpired) as e:
        log(f"Couldn't read the version of {repo}: {e}", "warn")
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def check_torch_cuda(venv_dir: str) -> bool:
    """Check if PyTorch with CUDA works in a venv (see run_venv_check)."""
    return run_venv_check(venv_dir, "import torch; assert torch.cuda.is_available()")


def torch_cuda_status(venv_dir: str) -> bool | None:
    """check_torch_cuda for read-only callers: None means it couldn't be checked."""
    try:
        return check_torch_cuda(venv_dir)
    except VenvCheckUnavailable as e:
        log(f"PyTorch CUDA unverified: {e}", "warn")
        return None


def detect_cuda_version() -> str | None:
    """Detect the system CUDA version via nvidia-smi.

    Returns a pip index tag like 'cu124' or None if detection fails.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if result.returncode != 0:
            return None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None

    # Use nvcc to get the actual CUDA toolkit version
    try:
        result = subprocess.run(
            ["nvcc", "--version"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if result.returncode == 0:
            import re
            m = re.search(r"release (\d+)\.(\d+)", result.stdout)
            if m:
                major, minor = m.group(1), m.group(2)
                return f"cu{major}{minor}"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Fallback: check /usr/local/cuda/version.txt or similar
    for path in ["/usr/local/cuda/version.txt", "/usr/local/cuda/version.json"]:
        if os.path.exists(path):
            try:
                import re
                with open(path) as f:
                    text = f.read()
                m = re.search(r"(\d+)\.(\d+)", text)
                if m:
                    major, minor = m.group(1), m.group(2)
                    return f"cu{major}{minor}"
            except OSError:
                pass

    # If nvidia-smi works but we can't detect version, default to cu124
    return "cu124"


def torch_index_url() -> str | None:
    """PyTorch wheel index for the system CUDA, or None if undetectable."""
    cuda_tag = detect_cuda_version()
    return f"https://download.pytorch.org/whl/{cuda_tag}" if cuda_tag else None


def pip_install_torch(venv_dir: str, timeout: int = 600) -> None:
    """Install PyTorch with CUDA support into a venv."""
    index_url = torch_index_url()
    if index_url:
        phase(f"Detected CUDA: {index_url.rsplit('/', 1)[1]}, "
            f"installing PyTorch from CUDA index...")
        pip_install(
            venv_dir,
            "--force-reinstall",
            "torch", "torchvision", "torchaudio",
            "--index-url", index_url,
            timeout=timeout,
        )
    else:
        log("Could not detect CUDA version, installing PyTorch from default index...", "warn")
        pip_install(venv_dir, "torch", "torchvision", "torchaudio", timeout=timeout)


def log(msg: str, level: str = "info") -> None:
    """Print a log message to stderr."""
    prefix = {"info": ">>>", "warn": "!!!", "error": "ERR"}
    print(f"{prefix.get(level, '>>>')} {msg}", file=sys.stderr, flush=True)


# When this process (one remote command, e.g. one app's install) started, for phase().
_STARTED = time.monotonic()


def elapsed_since_start() -> str:
    """How long this remote command has run, as +12s, +3m05s or +1h02m03s."""
    total = int(time.monotonic() - _STARTED)
    hours, rest = divmod(total, 3600)
    minutes, seconds = divmod(rest, 60)
    if hours:
        return f"+{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"+{minutes}m{seconds:02d}s"
    return f"+{seconds}s"


def phase(msg: str) -> None:
    """Log the start of an install phase with the UTC time and how long the command has run,
    e.g. ``>>> [22:31:05Z +3m12s] Creating venv (for PyTorch)...``, so a slow install's log
    shows where the time went (a quiet pip install prints nothing for minutes)."""
    log(f"[{time.strftime('%H:%M:%SZ', time.gmtime())} {elapsed_since_start()}] {msg}")
