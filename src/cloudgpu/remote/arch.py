"""Instance architecture, and which architecture built a venv. Stdlib-only.

The filesystem is shared by arm64 (GH200) and x64 (A100/H100) instances, so each architecture
gets its own venvs (``venvs/<arch>/<app>``) and Node (``apps/node-<arch>``). Plan item 4.1.
"""

from __future__ import annotations

import glob
import os
import platform
import struct

ARM64 = "arm64"
X64 = "x64"

# ELF e_machine values.
_ELF_MACHINES = {183: ARM64, 62: X64}

# How many extension modules venv_arch reads at most.
_SAMPLE = 50


def current_arch() -> str:
    """This instance's architecture: "arm64" or "x64"."""
    return ARM64 if platform.machine() in ("aarch64", "arm64") else X64


def elf_arch(path: str) -> str | None:
    """The architecture an ELF file was built for, or None if it isn't a known ELF file."""
    try:
        with open(path, "rb") as f:
            header = f.read(20)
    except OSError:
        return None
    if len(header) < 20 or header[:4] != b"\x7fELF" or header[5] not in (1, 2):
        return None
    (machine,) = struct.unpack("<H" if header[5] == 1 else ">H", header[18:20])
    return _ELF_MACHINES.get(machine)


def venv_arch(venv_dir: str) -> str | None:
    """Which architecture built ``venv_dir``, from its own binaries, or None if that can't be told.

    The venv's bin/python is usually a symlink to the instance's own python3 (not on the
    shared filesystem), so its compiled extension modules decide; a regular-file python is
    used only when there are none. Binaries of both architectures mean None: never a guess.
    """
    found: set[str] = set()
    seen = 0
    pattern = os.path.join(venv_dir, "lib", "python*", "site-packages", "**", "*.so")
    for so in glob.iglob(pattern, recursive=True):
        arch = elf_arch(so)
        if arch:
            found.add(arch)
        if len(found) > 1:
            return None
        seen += 1
        if seen >= _SAMPLE:  # a torch venv has thousands; a sample is enough, NFS is slow
            break
    if not found:
        python = os.path.join(venv_dir, "bin", "python")
        if os.path.isfile(python) and not os.path.islink(python):
            arch = elf_arch(python)
            if arch:
                found.add(arch)
    return found.pop() if len(found) == 1 else None


def arch_venv_dir(venvs_dir: str, app: str, arch: str | None = None) -> str:
    """Where ``app``'s venv for ``arch`` (this instance's by default) lives."""
    return os.path.join(venvs_dir, arch or current_arch(), app)


def _names_path(venv_dir: str, flat: str) -> bool:
    """Whether the venv's scripts were written for ``flat`` (pip's shebang names it)."""
    try:
        with open(os.path.join(venv_dir, "bin", "pip"), "rb") as f:
            return f.readline().startswith(f"#!{flat}/bin/".encode())
    except OSError:
        return False


def _link_moved(venvs_dir: str, app: str, log) -> None:
    """Leave ``venvs/<app>`` as a symlink to the slot a flat venv was moved to.

    A venv's scripts (bin/pip and every console script) name its python by absolute path in
    their shebang, so after the move they would name a path that's gone. The symlink keeps them
    working without rewriting files in the venv. Found from the moved venv itself, so a move
    killed before the link was made is finished on the next call.
    """
    flat = os.path.join(venvs_dir, app)
    if os.path.lexists(flat):
        return
    for arch in (ARM64, X64):
        if _names_path(arch_venv_dir(venvs_dir, app, arch), flat):
            os.symlink(os.path.join(arch, app), flat)
            log(f"Linked {flat} to {arch}/{app}, for the scripts in it that name the old path")
            return


def migrate_flat_venv(venvs_dir: str, app: str, log) -> str | None:
    """Move a flat ``venvs/<app>`` (from before 4.1) to ``venvs/<arch>/<app>`` for the
    architecture that built it, by a rename on the same filesystem (no copy, no rebuild), and
    leave a symlink at the old path for the scripts that name it (_link_moved).

    Safe to repeat and to die part way: the rename is atomic, so the venv is at one path or the
    other; the link is made from what the moved venv names; a symlink at the flat path is not
    moved again. A venv whose architecture can't be told from its own binaries, or whose slot is
    already taken, is reported and left where it is. Returns the architecture it was moved
    under, or None.
    """
    flat = os.path.join(venvs_dir, app)
    if os.path.islink(flat):
        return None
    if not os.path.isdir(flat):
        _link_moved(venvs_dir, app, log)
        return None
    arch = venv_arch(flat)
    if arch is None:
        log(f"Can't tell which architecture built {flat} (no arm64 or x64 binaries found); "
            "leaving it where it is", "warn")
        return None
    dest = arch_venv_dir(venvs_dir, app, arch)
    if os.path.lexists(dest):
        log(f"{flat} was built on {arch}, but {dest} already exists; leaving both", "warn")
        return None
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    os.rename(flat, dest)
    log(f"Moved {flat} to {dest} (built on {arch})")
    _link_moved(venvs_dir, app, log)
    return arch
