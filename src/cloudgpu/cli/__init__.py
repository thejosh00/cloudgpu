"""Click CLI: init, up, provision, down, forget, install, status, ls, ssh, forward, autoterminate, pin, lock.

A run is composed of a *config* (hardware — which machine to launch; ``configs/<name>.toml``,
loaded via ``cloudgpu.local.configs``) and zero or more *profiles* (provisioning — what to
install; ``profiles/<name>/``, loaded via ``cloudgpu.local.profiles``). The config owns the
instance and its state; profiles are provisioned onto it.

Layout: the click group lives in ``cli/_group.py``; each command (or command group) has a thin
module here (``_host``, ``_status``, ``_connect``, ``_up``, ``_down``, ``_forget``, ``_init``, ``_capacity``,
``_pin``, ``_lock``, ``_check``, ``_lambda``); the logic they drive lives in ``cloudgpu.local``
(``targets``, ``status_view``, ``provisioning``, ``sync_steps``, ``up_flow``, ``down_flow``,
``forget``).
Importing the command modules registers their commands on the group.
"""

from cloudgpu.cli._group import cli
from cloudgpu.cli._host import install
from cloudgpu.cli._status import ls, status
from cloudgpu.cli._connect import forward, ssh_cmd
from cloudgpu.cli._up import autoterminate, provision, up
from cloudgpu.cli._down import down
from cloudgpu.cli._forget import forget
from cloudgpu.cli._init import init
from cloudgpu.cli import _capacity  # noqa: F401  (registers the capacity group)
from cloudgpu.cli import _pin  # noqa: F401  (registers the pin group)
from cloudgpu.cli import _lock  # noqa: F401  (registers the lock group)
from cloudgpu.cli import _check  # noqa: F401  (registers check)
from cloudgpu.cli import _lambda  # noqa: F401  (registers the lambda group)

__all__ = ["cli", "install", "ls", "status", "forward", "ssh_cmd",
           "autoterminate", "provision", "up", "down", "forget", "init"]
