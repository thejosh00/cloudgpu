"""The local cloudgpu directory (~/.config/cloudgpu: the app cache, secrets.env, rclone.conf) and
ConfigError, raised for a missing or invalid config, profile or state file.

Every instance is driven through a config (``configs/<name>.toml`` and its state file,
``cloudgpu.local.configs``); there is no global single-host record any more (plan item 8.6b).
"""

from __future__ import annotations

from pathlib import Path

CONFIG_DIR = Path.home() / ".config" / "cloudgpu"


class ConfigError(Exception):
    """Raised when required configuration is missing or invalid."""
