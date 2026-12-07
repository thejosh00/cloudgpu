"""cloudgpu cli._connect: moved from cli.py (item 8.5)."""

from __future__ import annotations


import click

from cloudgpu.local.forwarding import run_ssh_cmd, run_forward
from cloudgpu.cli._group import cli



@cli.command(name="ssh", context_settings={"ignore_unknown_options": True})
@click.option("--host", "-H", default=None, help="SSH host (uses saved host if omitted)")
@click.option("--config", "-C", "config_name", default=None, help="Config name (resolves the instance to act on)")
@click.argument("command", nargs=-1, type=click.UNPROCESSED)
def ssh_cmd(host: str | None, config_name: str | None, command: tuple[str, ...]) -> None:
    """Open SSH to instance, optionally running a command.

    Examples:
        cloudgpu ssh -C qwen-image
        cloudgpu ssh -C qwen-image -- comfyui
        cloudgpu ssh -H my-host -- nvidia-smi
    """
    return run_ssh_cmd(host=host, config_name=config_name, command=command)


@cli.command(name="forward")
@click.option("--host", "-H", default=None, help="SSH host (bypasses the config; requires --port)")
@click.option("--port", "-p", "port", default=None, type=int, help="Forward a specific remote port (default: the config's app ports)")
@click.option("--local-port", "local_port", default=None, type=int, help="Local port (single-port mode; defaults to --port)")
@click.option(
    "--run", "run_cmd", default=None,
    help="Run a command on the instance over the tunnel (single port). Tunnel lives as "
         "long as the command; Ctrl-C stops both. Runs once: it doesn't reconnect.",
)
@click.option("--config", "-C", "config_name", default=None, help="Config name (resolves the instance + app ports)")
@click.option(
    "--no-reconnect", "no_reconnect", is_flag=True, default=False,
    help="Exit when ssh does instead of reconnecting.",
)
def forward(
    host: str | None, port: int | None, local_port: int | None, run_cmd: str | None,
    config_name: str | None, no_reconnect: bool,
) -> None:
    """Forward the config's app port(s) to localhost over SSH.

    With no --port, the ports come from the apps provisioned onto the config's instance
    (services run on the instance, so just `cloudgpu forward -C <config>` then open the
    URL). Use --port for an explicit port, or --run to start a command over the tunnel.

    The tunnel reconnects when ssh drops (a laptop sleeping or changing network), with
    -C following the config's current instance, until Ctrl-C. It gives up when attempts
    keep failing at once (a busy local port, a refused key, a terminated instance).
    --run is not reconnected: its command runs once.

    Examples:
        cloudgpu forward -C qwen-image      # forward the config's app ports
        cloudgpu forward -C qwen-image -p 8888
        cloudgpu forward -C qwen-image --run nvidia-smi
    """
    return run_forward(host=host, port=port, local_port=local_port, run_cmd=run_cmd, config_name=config_name, no_reconnect=no_reconnect)


