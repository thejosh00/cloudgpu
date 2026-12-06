"""Hold an SSH tunnel open, reconnecting when ssh ends on its own (plan item 8.3).

`cloudgpu forward` runs ``ssh -L ... -N``. SSH_OPTIONS' ServerAlive settings end a dead
connection after about a minute, so a laptop that sleeps or changes network would lose the
tunnel for good. This loop starts ssh again with the same forwards, backing off between
attempts, and gives up only when attempts keep failing at once (a busy local port, a refused
key, a terminated instance), so it never retries forever.

The numbers, and why:
  * QUICK_SECONDS = 30: an attempt that ends sooner counts as a failure to connect. It sits
    above ssh's ConnectTimeout (10 s), so an unreachable host counts as quick, and below the
    ~60 s ServerAlive takes to end a dead connection, so a tunnel that was up and then dropped
    counts as a real connection and resets the backoff.
  * FIRST_DELAY = 1, MAX_DELAY = 30: back off 1, 2, 4, 8, 16, 30, 30 s.
  * MAX_QUICK_ATTEMPTS = 8: after a drop, retries ride out about 90 s of no network (a laptop
    waking and rejoining wifi) before giving up. Something that can't recover ends in about
    1.5 min (fails at once: busy port, refused key) to about 3 min (8 x 10 s connect timeouts
    plus the waits), well under five.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from datetime import datetime

from rich.markup import escape

from cloudgpu.local import display, ssh

QUICK_SECONDS = 30.0
FIRST_DELAY = 1.0
MAX_DELAY = 30.0
MAX_QUICK_ATTEMPTS = 8

# Looked up at call time, so tests can swap in instant ones.
_sleep = time.sleep
_clock = time.monotonic

# ssh exits at once if a local port can't be bound, instead of holding a tunnel that forwards nothing.
FORWARD_OPTIONS = ["-o", "ExitOnForwardFailure=yes"]


class TunnelStop(Exception):
    """The target is gone (e.g. the config's state has no host): stop, don't retry."""


def _say(msg: str) -> None:
    display.error_console.print(f"[yellow]{escape(msg)}[/yellow]")


def hold(
    resolve_host: Callable[[], str],
    ssh_args: Sequence[str],
    *,
    sleep: Callable[[float], None] | None = None,
    clock: Callable[[], float] | None = None,
) -> int:
    """Run ``ssh <ssh_args> <host>`` until Ctrl-C, reconnecting when it ends.

    ``resolve_host`` is called before every attempt, so a config whose instance was replaced
    is followed; it raises TunnelStop when there is nothing to connect to. Returns the exit
    code for the command: 130 on Ctrl-C, 1 on giving up or TunnelStop.
    """
    sleep = sleep or _sleep
    clock = clock or _clock
    quick = 0
    delay = FIRST_DELAY
    attempts = 0
    try:
        while True:
            try:
                host = resolve_host()
            except TunnelStop as e:
                display.error(escape(f"Tunnel closed: {e}"))
                return 1
            attempts += 1
            started = clock()
            code = ssh.ssh_interactive(host, ssh_args=list(ssh_args))
            lasted = clock() - started
            if lasted >= QUICK_SECONDS:
                quick, delay = 0, FIRST_DELAY
            else:
                quick += 1
            if quick >= MAX_QUICK_ATTEMPTS:
                display.error(escape(
                    f"Giving up: ssh to {host} exited with code {code} {quick} times in a row, each "
                    f"within {QUICK_SECONDS:.0f}s ({attempts} attempts in all). Check the instance is "
                    "running and the local port is free, then run 'cloudgpu forward' again."
                ))
                return 1
            now = datetime.now().strftime("%H:%M:%S")
            _say(
                f"[{now}] Tunnel to {host} ended (ssh exit {code}); reconnecting in "
                f"{delay:g}s (Ctrl-C to stop)."
            )
            sleep(delay)
            delay = min(delay * 2, MAX_DELAY)
    except KeyboardInterrupt:
        display.info("\nTunnel closed.")
        return 130
