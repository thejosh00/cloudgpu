"""Rsync remote scripts to instance.

Every ssh here, and the one rsync starts (``-e``), uses ssh.SSH_OPTIONS.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from cloudgpu.local.ssh import SSH_OPTIONS, rsync_remote_shell
from cloudgpu.remote import instance


def get_remote_dir() -> Path:
    """Get the path to the local remote/ scripts directory."""
    return Path(__file__).resolve().parent.parent / "remote"


def sync_remote(host: str, persistent_dir: str) -> None:
    """Rsync the remote scripts to the instance's persistent directory.

    Copies src/cloudgpu/remote/ -> <persistent>//cloudgpu/remote/
    """
    local_dir = str(get_remote_dir()) + "/"
    remote_path = f"{persistent_dir}/cloudgpu/remote/"

    # Mark the host as a cloudgpu instance (the installers refuse to run without it; see
    # cloudgpu.remote.instance), then ensure the target directory exists. Every command that
    # runs the remote tool syncs first, so a fresh instance is marked before any installer.
    subprocess.run(
        ["ssh", *SSH_OPTIONS, host,
         f"{instance.write_marker_command()} && mkdir -p {remote_path}"],
        check=True,
        timeout=15,
    )

    subprocess.run(
        [
            "rsync",
            "-az",
            "--delete",
            "-e", rsync_remote_shell(),
            local_dir,
            f"{host}:{remote_path}",
        ],
        check=True,
        timeout=60,
    )


def copy_file(local_path: str, host: str, remote_path: str) -> None:
    """Rsync a single local file to ``remote_path`` (home-relative if it has no dir part).

    The file content travels over the rsync/ssh stream, never as a command-line argument,
    so it's safe for secrets.
    """
    if "/" in remote_path:
        remote_dir = remote_path.rsplit("/", 1)[0]
        subprocess.run(
            ["ssh", *SSH_OPTIONS, host, f"mkdir -p {remote_dir}"],
            check=True,
            timeout=15,
        )
    subprocess.run(
        ["rsync", "-az", "-e", rsync_remote_shell(), local_path, f"{host}:{remote_path}"],
        check=True,
        timeout=60,
    )


def copy_dir(local_dir: str, host: str, remote_dir: str, exclude: list[str] | None = None) -> None:
    """Mirror a local directory's contents to ``remote_dir`` on the instance (rsync).

    ``exclude`` is a list of rsync patterns to omit (e.g. tool state, secrets, VCS).
    """
    subprocess.run(
        ["ssh", *SSH_OPTIONS, host, f"mkdir -p {remote_dir}"],
        check=True,
        timeout=15,
    )
    cmd = ["rsync", "-az", "--delete", "-e", rsync_remote_shell()]
    for pat in exclude or []:
        cmd += ["--exclude", pat]
    cmd += [local_dir.rstrip("/") + "/", f"{host}:{remote_dir}/"]
    subprocess.run(cmd, check=True, timeout=300)
