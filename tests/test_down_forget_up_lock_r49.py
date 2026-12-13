"""R49: `down` and `forget` refuse while an `up` holds the config's lock.

`up` holds `configs.hold_up_lock` for its whole run (it may poll for capacity for hours). `down` or
`forget` clearing the state under it let it launch, or keep, an instance nothing tracks. Here another
process holds the real lock, and the real CLI runs in a subprocess against the fake Lambda.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from tests.fake_lambda import FakeLambda, run_cloudgpu

PACE = 30
STATE = {
    "instance_id": "fake-instance-1",
    "ip": "192.0.2.1",
    "host": "ubuntu@192.0.2.1",
    "filesystem": "box-fs",
    "persistent_dir": "/lambda/nfs/box-fs",
}

HOLDER = (
    "import sys; from cloudgpu.local import configs; "
    "h = configs.hold_up_lock('box'); print('held', flush=True); sys.stdin.read()"
)


@pytest.fixture
def held_lock(tmp_path):
    """Another process holding configs/box.up.lock, as a running `up` does; yields its pid."""
    (tmp_path / "configs").mkdir()
    holder = subprocess.Popen([sys.executable, "-c", HOLDER], cwd=tmp_path, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        yield holder.pid
    finally:
        holder.stdin.close()
        holder.wait(timeout=10)


def _flat(output: str) -> str:
    return " ".join(output.split())


def _assert_refused(fake, tmp_path, result, holder_pid, before):
    assert result.returncode == 1, result.output
    assert f"pid {holder_pid}" in _flat(result.output), result.output
    assert "Traceback" not in result.output, result.output
    assert (tmp_path / "configs" / "box.state.json").read_bytes() == before, result.output
    assert fake.requests == [], result.output  # refused before asking Lambda anything


@pytest.mark.parametrize("args", [["down", "-C", "box", "--yes"], ["down", "-C", "box"]], ids=["yes", "prompt"])
def test_down_refuses_while_an_up_holds_the_lock(tmp_path, held_lock, args):
    """Catches: `down` clearing the state (or terminating) under a running `up`, which then launches untracked."""
    # Lambda says the tracked instance is gone, so without the lock `down` clears the state and exits 0.
    with FakeLambda(instance_reads_then="not_found") as fake:
        result = run_cloudgpu(fake, tmp_path, args, state=STATE, pace=PACE, input="y\n")
    _assert_refused(fake, tmp_path, result, held_lock, json.dumps(STATE).encode())


def test_forget_refuses_while_an_up_holds_the_lock(tmp_path, held_lock):
    """Catches: `forget` clearing the saved instance under a running `up`."""
    with FakeLambda(instance_reads_then="200_stale_active") as fake:
        result = run_cloudgpu(fake, tmp_path, ["forget", "-C", "box", "--yes"], state=STATE, pace=PACE)
    _assert_refused(fake, tmp_path, result, held_lock, json.dumps(STATE).encode())

