"""cloudgpu cli._group: moved from cli.py (item 8.5)."""

from __future__ import annotations


import click

from cloudgpu.local import lambda_api


# The read-only commands an agent asks take --json (8.2); the field names are an interface.
JSON_OPTION_HELP = "Print one JSON document on stdout instead of the table (messages go to stderr)."


@click.group()
def cli() -> None:
    """CloudGPU - Install GPU Python apps on Lambda Labs instances."""
    # Refuse a bad test override here, before any command can read its refusal as a failed
    # API call (`up` would take that to mean its tracked instance is gone).
    try:
        lambda_api.api_base_override()
    except lambda_api.LambdaAPIError as e:
        raise click.UsageError(str(e)) from e
