"""cloudgpu local.lambda_cmds: the logic behind `cloudgpu lambda` (moved from cli/ in item 8.5)."""

from __future__ import annotations

import json
import click
from cloudgpu.local import display, lambda_api
from cloudgpu.local.status_view import _print_json
from cloudgpu.local.targets import _api_call


def _extract_instance_ids(launch_result) -> list[str]:
    """Pull instance ids out of a launch response (shape varies by API version)."""
    if isinstance(launch_result, dict):
        if isinstance(launch_result.get("instance_ids"), list):
            return [str(i) for i in launch_result["instance_ids"]]
        if launch_result.get("id"):
            return [str(launch_result["id"])]
    elif isinstance(launch_result, list):
        return [str(i.get("id")) for i in launch_result if isinstance(i, dict) and i.get("id")]
    return []


def run_lambda_instances(as_json: bool) -> None:
    instances = _api_call(lambda_api.list_instances)
    if as_json:
        _print_json(instances)
    else:
        display.show_instances(instances)


def run_lambda_instance_types(available: bool) -> None:
    display.show_instance_types(_api_call(lambda_api.list_instance_types), available_only=available)


def run_lambda_launch(
    region_name: str,
    instance_type_name: str,
    ssh_keys: tuple[str, ...],
    filesystems: tuple[str, ...],
    name: str | None,
) -> None:
    result = _api_call(
        lambda_api.launch_instance,
        region_name=region_name,
        instance_type_name=instance_type_name,
        ssh_key_names=list(ssh_keys),
        file_system_names=list(filesystems) or None,
        name=name,
    )
    ids = _extract_instance_ids(result)
    if ids:
        display.success("Launched instance(s): " + ", ".join(ids))
    else:
        display.success("Launch request accepted.")
        display.info(json.dumps(result, indent=2))


def run_lambda_restart(instance_ids: tuple[str, ...]) -> None:
    _api_call(lambda_api.restart_instances, list(instance_ids))
    display.success("Restart requested for: " + ", ".join(instance_ids))


def run_lambda_terminate(instance_ids: tuple[str, ...], yes: bool) -> None:
    if not yes:
        click.confirm(
            f"Terminate {len(instance_ids)} instance(s): {', '.join(instance_ids)}?",
            abort=True,
        )
    _api_call(lambda_api.terminate_instances, list(instance_ids))
    display.success("Termination requested for: " + ", ".join(instance_ids))


def run_lambda_filesystems(as_json: bool) -> None:
    filesystems = _api_call(lambda_api.list_filesystems)
    if as_json:
        _print_json(filesystems)
    else:
        display.show_filesystems(filesystems)


def run_lambda_create_filesystem(name: str, region: str) -> None:
    fs = _api_call(lambda_api.create_filesystem, name, region)
    fs_id = fs.get("id") if isinstance(fs, dict) else None
    display.success(f"Created filesystem '{name}'" + (f" (id: {fs_id})" if fs_id else ""))


def run_lambda_delete_filesystem(filesystem_id: str, yes: bool) -> None:
    if not yes:
        click.confirm(f"Delete filesystem {filesystem_id}?", abort=True)
    _api_call(lambda_api.delete_filesystem, filesystem_id)
    display.success(f"Deleted filesystem {filesystem_id}")
