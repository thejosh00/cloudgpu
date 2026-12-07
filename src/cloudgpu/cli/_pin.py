"""cloudgpu cli._pin: moved from cli.py (item 8.5)."""

from __future__ import annotations

import sys

import click
from rich.markup import escape

from cloudgpu.local import display, pins
from cloudgpu.cli._group import cli


@cli.group(name="pin")
def pin_group() -> None:
    """Show or move the commits ComfyUI, ComfyUI-Manager and ai-toolkit install at (remote/pins.json)."""
    pass


@pin_group.command(name="show")
def pin_show() -> None:
    """Print each app's repo and pinned commit."""
    try:
        current = pins.show()
    except pins.PinError as e:
        display.error(escape(str(e)))
        sys.exit(1)
    for pin in current:
        click.echo(f"{pin.app}  {pin.repo}  {pin.commit}")


@pin_group.command(name="upgrade")
@click.argument("app")
def pin_upgrade(app: str) -> None:
    """Move APP's pin to upstream's current head (git ls-remote only) and write it to the local
    pins file, for you to review and commit; the next `up` installs it."""
    try:
        old, new = pins.upgrade(app)
    except pins.PinError as e:
        display.error(escape(str(e)))
        sys.exit(1)
    if old == new:
        click.echo(f"{app}: {old} (already at upstream's head, pin unchanged)")
    else:
        click.echo(f"{app}: {old} -> {new}")
        click.echo(f"Wrote {pins.PINS_FILE}; review and commit it, then the next `up` installs it.")
