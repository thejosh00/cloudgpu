"""cloudgpu cli._check: moved from cli.py (item 8.5)."""

from __future__ import annotations

import sys

import click

from cloudgpu.cli._group import cli


@cli.command(name="check")
@click.argument("session_file", type=click.Path(dir_okay=False))
@click.option("--dry-run", is_flag=True, help="Check the session (allowlist, commands, flags, bash -n); launch nothing")
@click.option("--out", type=click.Path(file_okay=False), default=None,
              help="Where to write transcripts and verdict.json (default check-runs/<name>-<UTC>/)")
def check(session_file: str, dry_run: bool, out: str | None) -> None:
    """Run a session file's steps on one instance, always tear down, and leave a verdict.

    Exits 0 only if every non-manual step passed and teardown succeeded.
    """
    from cloudgpu.check import runner  # the logic lives in cloudgpu.check (plans/v2 item 8.5)

    sys.exit(runner.main(session_file, dry=dry_run, out=out))
