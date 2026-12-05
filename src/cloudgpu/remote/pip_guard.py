"""Refuse `pip install` into a sealed venv by anyone who can't write it (4.4 part 3).

seal_venv copies this file into each site-packages of the venv as ``_cloudgpu_pip_guard.py``,
next to ``cloudgpu-pip-guard.pth`` (``import _cloudgpu_pip_guard``), so it runs at interpreter
start-up in every process of the venv. In a pip process (``python -m pip`` or a ``pip`` script)
running ``install`` without ``--dry-run``, as a user who can't write site-packages (cloudgpu-app,
e.g. ComfyUI-Manager installing a node's requirements), it prints the provisioning message to
stderr and exits 1 before pip has written anything. That covers ``--user``/``--target``/
``--prefix`` too, which would otherwise put code somewhere other than the read-only venv.

The installer (ubuntu) can write site-packages and is never refused; cloudgpu-app's resolve
(``install --dry-run --report``) and ``pip freeze`` go through. Any other process is left alone,
and if anything here goes wrong it lets the process run (fails open): the venv's read-only
modes, not this file, are what keep cloudgpu-app out. Stdlib only, no cloudgpu imports: it runs
in the app's venv, not cloudgpu's.
"""

import os
import sys

MESSAGE = ("cloudgpu: this venv is read-only to cloudgpu-app. Packages go in through "
           "provisioning: add custom_node(...) to your profile and run `cloudgpu up`.")

# Interpreter options that take a value (python -X dev -m pip ...).
_PY_VALUE_OPTIONS = ("-X", "-W", "--check-hash-based-pycs")
# pip's general options that take a value (pip --log f install ...).
_PIP_VALUE_OPTIONS = ("--log", "--log-file", "--local-log", "--cache-dir", "--proxy", "--retries",
                      "--timeout", "--exists-action", "--trusted-host", "--cert", "--client-cert",
                      "--python", "--use-feature", "--use-deprecated", "--keyring-provider",
                      "--resume-retries")


def _pip_args(argv):
    """pip's own arguments if ``argv`` (sys.orig_argv-shaped) runs pip, else None."""
    i = 1
    while i < len(argv):
        arg = argv[i]
        if arg == "-m":
            return argv[i + 2:] if argv[i + 1:i + 2] == ["pip"] else None
        if arg.startswith("-m"):  # -mpip
            return argv[i + 1:] if arg[2:] == "pip" else None
        if arg == "-c" or arg.startswith("-c") and not arg.startswith("--"):
            return None
        if arg in _PY_VALUE_OPTIONS:
            i += 2
            continue
        if arg.startswith("-") and arg != "-":
            i += 1
            continue
        return argv[i + 1:] if _is_pip_script(arg) else None
    return None


def _is_pip_script(path):
    name = os.path.basename(path)
    return name == "pip" or (name.startswith("pip") and name[3:].replace(".", "").isdigit())


def _argv():
    orig = getattr(sys, "orig_argv", None)  # 3.10+: the command line as given
    if orig:
        return list(orig)
    argv = list(getattr(sys, "argv", None) or [])
    if argv and _is_pip_script(argv[0]):
        return [sys.executable] + argv
    if argv[:1] == ["-m"]:  # older Pythons, while runpy is still finding the module
        return [sys.executable, "-m", "pip"] + argv[1:]
    return []


def _subcommand(args):
    it = iter(args)
    for arg in it:
        if arg in _PIP_VALUE_OPTIONS:
            next(it, None)
            continue
        if arg.startswith("-"):
            continue
        return arg, list(it)
    return None, []


def refuse():
    """True if this process is a pip install that must be refused."""
    args = _pip_args(_argv())
    if args is None:
        return False
    command, rest = _subcommand(args)
    if command != "install" or "--dry-run" in rest:
        return False
    site = os.path.dirname(os.path.abspath(__file__))
    return not os.access(site, os.W_OK)


def _main():
    try:
        refused = refuse()
    except Exception:  # never break a process over the guard itself
        return
    if refused:
        try:
            sys.stderr.write(MESSAGE + "\n")
            sys.stderr.flush()
        finally:
            os._exit(1)  # site.py would swallow SystemExit from a .pth import


_main()
