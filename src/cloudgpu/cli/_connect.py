"""cloudgpu cli._connect: moved from cli.py (item 8.5)."""

from __future__ import annotations

import sys
from typing import NoReturn

import click

from cloudgpu.local import apps, display, ssh, tunnel
from cloudgpu.cli._group import cli
from cloudgpu.local.provisioning import _config_ports
from cloudgpu.local.targets import _load_state, _resolve_target

# Installable apps come from the app registry (cloudgpu.local.apps); core stays generic.
AVAILABLE_APPS = apps.AVAILABLE_APPS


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
    host, persistent_dir = _resolve_target(host, config_name)

    cmd = None
    if command:
        # Prepend the cloudgpu/bin to PATH so launch scripts are available
        bin_dir = f"{persistent_dir}/cloudgpu/bin"
        cmd = f"export PATH={bin_dir}:$PATH && " + " ".join(command)

    exit_code = ssh.ssh_interactive(host, cmd)
    sys.exit(exit_code)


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
    explicit_host = host
    host, persistent_dir = _resolve_target(host, config_name)

    # Single-port mode: explicit --port, or --run (a command needs one port).
    if port is not None or run_cmd:
        if port is None:
            derived = _config_ports(config_name, warn=True)
            if not derived:
                raise click.UsageError("Pass --port <n> (no app port to infer from this config).")
            port = derived[0]
        local_port = local_port or port
        spec = f"{local_port}:localhost:{port}"
        display.info(f"Forwarding http://localhost:{local_port} -> {host} port {port}")
        if run_cmd:
            bin_dir = f"{persistent_dir}/cloudgpu/bin"
            command = f"export PATH={bin_dir}:$PATH && {run_cmd}"
            display.info(f"Starting '{run_cmd}' (Ctrl-C stops it and closes the tunnel)...")
            sys.exit(ssh.ssh_interactive(host, command, ssh_args=["-L", spec]))
        _hold_tunnel(host, explicit_host, config_name, ["-L", spec, "-N"], no_reconnect)

    # Config mode: forward every app port in one tunnel.
    ports = _config_ports(config_name, warn=True)
    if not ports:
        raise click.UsageError(
            "No ports to forward for this config. Pass --port <n>, provision a profile "
            f"with a known-port app ({', '.join(AVAILABLE_APPS)}) via 'cloudgpu up', or "
            "declare 'ports' in the profile's cloudgpu.toml."
        )
    ssh_args: list[str] = []
    for p in ports:
        ssh_args += ["-L", f"{p}:localhost:{p}"]
        display.info(f"Forwarding http://localhost:{p} -> {host} port {p}")
    ssh_args.append("-N")
    _hold_tunnel(host, explicit_host, config_name, ssh_args, no_reconnect)


def _hold_tunnel(
    host: str, explicit_host: str | None, config_name: str | None, ssh_args: list[str], no_reconnect: bool,
) -> NoReturn:
    """Hold a tunnel-only ssh (-N), reconnecting unless --no-reconnect (plan item 8.3).

    With -C (and no --host) the host is re-read from the config's state before each
    attempt, so an instance `up` replaced is followed; state with no host stops it.
    """
    args = [*tunnel.FORWARD_OPTIONS, *ssh_args]
    if no_reconnect:
        display.info("Holding the tunnel; press Ctrl-C to close it.")
        try:
            sys.exit(ssh.ssh_interactive(host, ssh_args=args))
        except KeyboardInterrupt:
            sys.exit(130)

    def resolve() -> str:
        if explicit_host or not config_name:
            return host
        current = _load_state(config_name).get("host")
        if not current:
            raise tunnel.TunnelStop(
                f"config '{config_name}' has no instance any more (its state has no host). "
                f"Run 'cloudgpu up -C {config_name}' to start one."
            )
        return current

    display.info("Holding the tunnel (reconnects if it drops); press Ctrl-C to close it.")
    sys.exit(tunnel.hold(resolve, args))
