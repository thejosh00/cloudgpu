"""cloudgpu cli._lambda: moved from cli.py (item 8.5)."""

from __future__ import annotations


import click

from cloudgpu.local.lambda_cmds import run_lambda_instances, run_lambda_instance_types, run_lambda_launch, run_lambda_restart, run_lambda_terminate, run_lambda_filesystems, run_lambda_create_filesystem, run_lambda_delete_filesystem
from cloudgpu.cli._group import JSON_OPTION_HELP, cli


@cli.group(name="lambda")
def lambda_group() -> None:
    """Manage Lambda Cloud resources via the API (needs LAMBDA_API_KEY)."""
    pass


@lambda_group.command(name="instances")
@click.option("--json", "as_json", is_flag=True, help=JSON_OPTION_HELP)
def lambda_instances(as_json: bool) -> None:
    """List running instances.

    With --json: Lambda's own list of instances (GET /instances "data"), unformatted.
    """
    return run_lambda_instances(as_json=as_json)


@lambda_group.command(name="instance-types")
@click.option("--available", is_flag=True, help="Only show types with capacity available.")
def lambda_instance_types(available: bool) -> None:
    """List available instance types and their pricing/capacity."""
    return run_lambda_instance_types(available=available)


@lambda_group.command(name="launch")
@click.option("--region", "region_name", required=True, help="Region, e.g. us-tx-1")
@click.option("--type", "instance_type_name", required=True, help="Instance type, e.g. gpu_1x_a10")
@click.option("--ssh-key", "ssh_keys", multiple=True, required=True, help="SSH key name (repeatable)")
@click.option("--filesystem", "filesystems", multiple=True, help="Filesystem to mount (repeatable)")
@click.option("--name", "name", default=None, help="Instance name")
def lambda_launch(
    region_name: str,
    instance_type_name: str,
    ssh_keys: tuple[str, ...],
    filesystems: tuple[str, ...],
    name: str | None,
) -> None:
    """Launch a new instance."""
    return run_lambda_launch(region_name=region_name, instance_type_name=instance_type_name, ssh_keys=ssh_keys, filesystems=filesystems, name=name)


@lambda_group.command(name="restart")
@click.argument("instance_ids", nargs=-1, required=True)
def lambda_restart(instance_ids: tuple[str, ...]) -> None:
    """Restart one or more instances by id."""
    return run_lambda_restart(instance_ids=instance_ids)


@lambda_group.command(name="terminate")
@click.argument("instance_ids", nargs=-1, required=True)
@click.option("--yes", "-y", is_flag=True, help="Skip the confirmation prompt.")
def lambda_terminate(instance_ids: tuple[str, ...], yes: bool) -> None:
    """Terminate one or more instances by id."""
    return run_lambda_terminate(instance_ids=instance_ids, yes=yes)


@lambda_group.command(name="filesystems")
@click.option("--json", "as_json", is_flag=True, help=JSON_OPTION_HELP)
def lambda_filesystems(as_json: bool) -> None:
    """List filesystems.

    With --json: Lambda's own list of filesystems (GET /file-systems "data"), unformatted.
    """
    return run_lambda_filesystems(as_json=as_json)


@lambda_group.command(name="create-filesystem")
@click.argument("name")
@click.option("--region", "region", required=True, help="Region, e.g. us-tx-1")
def lambda_create_filesystem(name: str, region: str) -> None:
    """Create a filesystem named NAME in REGION."""
    return run_lambda_create_filesystem(name=name, region=region)


@lambda_group.command(name="delete-filesystem")
@click.argument("filesystem_id")
@click.option("--yes", "-y", is_flag=True, help="Skip the confirmation prompt.")
def lambda_delete_filesystem(filesystem_id: str, yes: bool) -> None:
    """Delete a filesystem by FILESYSTEM_ID."""
    return run_lambda_delete_filesystem(filesystem_id=filesystem_id, yes=yes)


