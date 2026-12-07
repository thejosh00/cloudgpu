"""cloudgpu cli._init: moved from cli.py (item 8.5)."""

from __future__ import annotations


import click

from cloudgpu.local import apps, config, configs, display, profiles
from cloudgpu.cli._group import cli

# Installable apps come from the app registry (cloudgpu.local.apps); core stays generic.
AVAILABLE_APPS = apps.AVAILABLE_APPS


@cli.command()
@click.argument("name")
@click.option("--config", "as_config", is_flag=True, help="Scaffold a hardware config (configs/<name>.toml) instead of a profile")
@click.option("--ssh-key", "ssh_key", default=None, help="[config] Lambda SSH key name (a matching private key must be in ~/.ssh)")
@click.option("--gpu", default="gh200,a100", help="[config] GPU preference order, comma-separated (e.g. gh200,a100)")
@click.option("--filesystem", default=None, help="[config] Persistent filesystem name (default: the config name)")
@click.option("--apps", "apps_csv", default="", help=f"[profile] Comma-separated apps to install. Known: {', '.join(AVAILABLE_APPS)}")
@click.option("--force", is_flag=True, help="Overwrite an existing file")
def init(name: str, as_config: bool, ssh_key: str | None, gpu: str, filesystem: str | None,
         apps_csv: str, force: bool) -> None:
    """Scaffold a config (hardware) or a profile (provisioning).

    \b
    Config:   cloudgpu init --config qwen-image --ssh-key mini --gpu gh200,a100
    Profile:  cloudgpu init generate --apps comfyui

    A config writes configs/<name>.toml (the machine to launch). A profile writes
    profiles/<name>/cloudgpu.toml (+ vendored app files, e.g. comfyui's comfylib.py).
    Then: cloudgpu up --config <config> --profile <profile>.
    """
    if as_config:
        if not ssh_key:
            raise click.UsageError("--ssh-key is required for --config.")
        gpu_list = [g.strip() for g in gpu.split(",") if g.strip()]
        try:
            toml_path = configs.scaffold(
                name, ssh_key=ssh_key, gpu=gpu_list, filesystem=filesystem, force=force,
            )
        except config.ConfigError as e:
            raise click.UsageError(str(e)) from e
        display.success(f"Initialized cloudgpu config: {toml_path}")
        display.info(
            f"Billing cap: instances self-terminate {configs.DEFAULT_AUTO_TERMINATE_HOURS:g}h "
            "after each 'up' (auto_terminate_hours; 0 turns it off)"
        )
        display.info(f"Next: cloudgpu up --config {name} --profile <profile>")
        return

    apps_list = [a.strip() for a in apps_csv.split(",") if a.strip()]
    unknown = [a for a in apps_list if a not in AVAILABLE_APPS]
    if unknown:
        raise click.UsageError(
            f"Unknown app(s): {', '.join(unknown)}. Known: {', '.join(AVAILABLE_APPS)}"
        )
    d = profiles.profile_dir(name)
    try:
        profiles.scaffold(d, apps=apps_list, force=force)
    except config.ConfigError as e:
        raise click.UsageError(str(e)) from e

    vendored = apps.scaffold_apps(d, apps_list)
    display.success(f"Initialized cloudgpu profile in {d}")
    written = ["cloudgpu.toml", ".gitignore", *vendored]
    display.info("  " + ", ".join(written))
    if not apps_list:
        display.info("  (no apps; edit cloudgpu.toml to add some)")
    display.info(f"Next: cloudgpu up --config <config> --profile {name}")
