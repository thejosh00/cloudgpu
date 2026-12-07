"""cloudgpu cli._lock: moved from cli.py (item 8.5)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import NoReturn

import click
from rich.console import Console
from rich.markup import escape

from cloudgpu.local import display, locks, ssh, sync
from cloudgpu.cli._group import cli
from cloudgpu.local.targets import SSH_CONNECT_FAILED, _remote_run, _resolve_target, _unreachable

console = Console()


@cli.group(name="lock")
def lock_group() -> None:
    """Show the per-architecture package locks in the repo (remote/locks/), or pull one an
    instance recorded into the repo, for you to review and commit."""
    pass


def _shown(path: str) -> str:
    """A path relative to here when it is under here, else absolute."""
    rel = os.path.relpath(path)
    return path if rel.startswith("..") else rel


def _lock_fail(e: Exception | str) -> NoReturn:
    display.error(escape(str(e)))
    sys.exit(1)


@lock_group.command(name="show")
def lock_show() -> None:
    """Print each architecture's lock for each app, and whether it was made for the current pins."""
    try:
        rows = locks.show()
    except locks.LockError as e:
        _lock_fail(e)
    for row in rows:
        where = _shown(row.path)
        if row.state == "no lock":
            click.echo(f"{row.arch}  {row.app}  no lock  ({where}; `cloudgpu lock pull` copies one an instance recorded)")
        elif row.state == "no header":
            click.echo(f"{row.arch}  {row.app}  no pins header, never installed  ({where})")
        elif row.state == "current":
            click.echo(f"{row.arch}  {row.app}  current  {locks.remote_locks.format_pins(row.made_for)}  "
                       f"{row.packages} packages  ({where})")
        else:
            click.echo(f"{row.arch}  {row.app}  STALE  made for {locks.remote_locks.format_pins(row.made_for)}, "
                       f"pins are now {locks.remote_locks.format_pins(row.wanted)}; never installed  ({where})")


@lock_group.command(name="pull")
@click.argument("config_name", metavar="CONFIG")
@click.argument("app")
def lock_pull(config_name: str, app: str) -> None:
    """Copy the lock CONFIG's running instance recorded for APP on its architecture into the repo
    lock path (that one file only), for you to review and commit. Never starts an instance."""
    try:
        locks.wanted_pins(app)  # an unknown app or unreadable pins stop before any ssh
    except locks.LockError as e:
        _lock_fail(e)
    host, persistent_dir = _resolve_target(None, config_name)
    try:
        with console.status("Syncing remote tool..."):
            sync.sync_remote(host, persistent_dir)
    except subprocess.CalledProcessError as e:
        if e.returncode != SSH_CONNECT_FAILED:
            raise
        _unreachable(host)
    except subprocess.TimeoutExpired:
        _unreachable(host)
    try:
        answer = json.loads(_remote_run(host, persistent_dir, "lock-read", ["--app", app]))
        arch, remote_path, text = answer["arch"], answer["path"], answer["text"]
    except ssh.SSHError as e:
        _lock_fail(f"Couldn't read the recorded lock from {host}: {e}")
    except (ValueError, KeyError, TypeError) as e:
        _lock_fail(f"The instance's answer about its recorded lock couldn't be read: {e}")
    if text is None:
        _lock_fail(f"No lock is recorded for {app} on {arch} ({remote_path} on {host}). One is recorded "
                   f"after a fresh venv or a rebuild installs unlocked; nothing was written.")
    try:
        result = locks.pull(app, arch, text)
    except (locks.LockError, OSError) as e:
        _lock_fail(e)
    fmt = locks.remote_locks.format_pins
    where = _shown(result.path)
    if not result.changed:
        click.echo(f"{arch} {app}: the repo lock {where} already matches the recorded one; nothing written.")
        return
    click.echo(f"{arch} {app}: pulled {host}:{remote_path}")
    if result.old_pins is None:
        click.echo(f"  new lock for {fmt(result.new_pins)}, {result.packages} packages")
    else:
        was = fmt(result.old_pins) if result.old_pins else "no pins header"
        click.echo(f"  pins: {was} -> {fmt(result.new_pins)}")
        click.echo(f"  packages: {len(result.changes)} changed/added/removed, {result.packages} in the lock")
        for line in result.changes:
            click.echo(f"    {line}")
    click.echo(f"Wrote {where} (only that file); review it with `git diff` and commit it. "
               f"The next fresh venv or rebuild of {app} on {arch} installs it.")
