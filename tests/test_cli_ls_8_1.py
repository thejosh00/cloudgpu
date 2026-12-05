"""`cloudgpu ls`: every config, what it has running, and what that costs (plans/v2.md 8.1).

No real API, instance or key. Each test runs the real CLI in a subprocess against the fake
Lambda, in a temporary directory whose configs/ holds the configs and their state files.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from tests.fake_lambda import FakeLambda, run_cloudgpu

LS = ["ls"]
PACE = 30
KEY = "dummy-key-not-real-8f3a1c"  # distinctive, so a leak would be found in the output


def add_config(workdir: Path, name: str, state: dict | str | None = None) -> None:
    """configs/<name>.toml, and its state file if given (a str is written as it is)."""
    configs = workdir / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    (configs / f"{name}.toml").write_text(f'filesystem = "{name}-fs"\ngpu = ["a10"]\nssh_key = "fake-key"\n')
    if state is not None:
        text = state if isinstance(state, str) else json.dumps(state)
        (configs / f"{name}.state.json").write_text(text)


def recorded(instance_id: str, *, hours_ago: float = 0, minutes_ago: float = 0, **extra) -> dict:
    return {
        "instance_id": instance_id,
        "ip": "192.0.2.1",
        "host": "ubuntu@192.0.2.1",
        "instance_type": "gpu_1x_a10",
        "region": "us-fake-1",
        "price_cents_per_hour": 75,
        "launched_at": int(time.time() - hours_ago * 3600 - minutes_ago * 60),
        **extra,
    }


def row(output: str, first_cell: str) -> list[str]:
    """The cells of the table row whose first cell is this."""
    for line in output.splitlines():
        cells = [c.strip() for c in line.split("│")][1:-1]  # the table's outer borders
        if len(cells) > 1 and cells[0] == first_cell:
            return cells
    raise AssertionError(f"no row for {first_cell!r} in:\n{output}")


def total_line(output: str) -> str:
    lines = [line for line in output.splitlines() if line.startswith("Total")]
    assert len(lines) == 1, output
    return lines[0]


def run_ls(fake: FakeLambda, workdir: Path, **kwargs):
    kwargs.setdefault("api_key", KEY)
    return run_cloudgpu(fake, workdir, LS, pace=PACE, **kwargs)


# --- Lambda reachable ------------------------------------------------------------------------------


def test_recorded_active_instance_shows_price_uptime_and_estimated_cost(tmp_path):
    """Catches: `ls` showing a running instance without what it costs, or costing it from the wrong
    start time (uptime must come from the state's launched_at)."""
    with FakeLambda() as fake:
        inst = fake.add_instance(status="active")
        result = run_ls(fake, tmp_path, state=recorded(inst, hours_ago=4, minutes_ago=1))

    assert "Traceback" not in result.output, result.output
    assert result.returncode == 0, result.output
    cells = row(result.output, "box")
    assert inst in cells, cells
    assert "active" in cells, cells
    assert "gpu_1x_a10" in cells and "us-fake-1" in cells, cells
    assert "$0.75/hr" in cells, cells
    assert "4h 01m" in cells, cells
    assert "~$3.01" in cells, cells  # 4h01m x $0.75/hr, marked as an estimate
    assert "estimate" in result.output.lower(), result.output
    assert "$0.75/hr" in total_line(result.output), result.output


def test_lambdas_price_wins_over_the_recorded_one(tmp_path):
    """Catches: pricing from the state file (written at launch) when Lambda says what it costs now."""
    with FakeLambda() as fake:
        inst = fake.add_instance(status="active")
        result = run_ls(fake, tmp_path, state=recorded(inst, hours_ago=1, price_cents_per_hour=999))

    assert result.returncode == 0, result.output
    cells = row(result.output, "box")
    assert "$0.75/hr" in cells and "$9.99/hr" not in result.output, result.output


def test_recorded_instance_lambda_no_longer_lists_shows_gone_and_costs_nothing(tmp_path):
    """Catches: trusting the state file, so a terminated machine reads as active and inflates the total."""
    with FakeLambda() as fake:
        live = fake.add_instance(status="active")
        add_config(tmp_path, "old", recorded("fake-instance-99", hours_ago=30, price_cents_per_hour=999))
        result = run_ls(fake, tmp_path, state=recorded(live, hours_ago=1))

    assert result.returncode == 0, result.output
    cells = row(result.output, "old")
    assert "fake-instance-99" in cells and "gone" in cells, cells
    assert "active" not in cells, cells
    assert "$9.99/hr" not in result.output, result.output
    total = total_line(result.output)
    assert "$0.75/hr" in total, total  # only the live one


def test_a_terminated_instance_lambda_still_lists_is_gone(tmp_path):
    """Catches: a listed-but-terminated instance being shown alive or counted in the total."""
    with FakeLambda() as fake:
        inst = fake.add_instance(status="terminated", ip=False)
        result = run_ls(fake, tmp_path, state=recorded(inst, hours_ago=1))

    assert result.returncode == 0, result.output
    assert "gone" in row(result.output, "box"), result.output
    assert "$0.00/hr" in total_line(result.output), result.output


def test_config_with_no_instance_shows_a_dash(tmp_path):
    """Catches: a config with nothing recorded missing from the list, or shown with a made-up instance."""
    with FakeLambda() as fake:
        result = run_ls(fake, tmp_path)  # box.toml, no state file

    assert result.returncode == 0, result.output
    cells = row(result.output, "box")
    assert cells[1] == "-", cells
    assert "$0.00/hr" in total_line(result.output), result.output


def test_unrecorded_instance_is_listed_as_from_no_config_and_counted(tmp_path):
    """Catches: the forgotten machine (one no config tracks) left out of the list or the total."""
    with FakeLambda() as fake:
        mine = fake.add_instance(status="active")
        stray = fake.add_instance(name="forgotten", status="active")
        result = run_ls(fake, tmp_path, state=recorded(mine, hours_ago=1))

    assert result.returncode == 0, result.output
    cells = row(result.output, "(no config)")
    assert stray in cells and "active" in cells and "$0.75/hr" in cells, cells
    assert "not from any config" in result.output, result.output
    assert "not given by Lambda" in " ".join(cells), cells  # the fake gives no creation time
    assert "$1.50/hr" in total_line(result.output), result.output


def test_unrecorded_instance_uptime_from_lambdas_creation_time(tmp_path):
    """Catches: ignoring a creation time Lambda does give, so a forgotten machine shows no cost."""
    with FakeLambda() as fake:
        stray = fake.add_instance(name="forgotten", status="active")
        fake.instances[-1]["created_at"] = time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 2 * 3600 - 30 * 60))
        result = run_ls(fake, tmp_path)

    assert result.returncode == 0, result.output
    cells = row(result.output, "(no config)")
    assert stray in cells and "2h 30m" in cells and "~$1.88" in cells, cells


def test_overdue_auto_terminate_shows_overdue(tmp_path):
    """Catches: an instance billing past its cap shown with a plain deadline, as if it were fine."""
    with FakeLambda() as fake:
        inst = fake.add_instance(status="active")
        state = recorded(inst, hours_ago=6, auto_terminate_at=int(time.time() - 2 * 3600 - 5 * 60 - 20))
        result = run_ls(fake, tmp_path, state=state)

    cells = row(result.output, "box")
    assert any(c.startswith("OVERDUE") for c in cells), cells
    assert "cloudgpu down -C box" in " ".join(result.output.split()), result.output


def test_future_auto_terminate_shows_the_deadline(tmp_path):
    """Catches: hiding the billing-guard deadline, or crying OVERDUE before it has passed."""
    deadline = int(time.time() + 3 * 3600)
    with FakeLambda() as fake:
        inst = fake.add_instance(status="active")
        result = run_ls(fake, tmp_path, state=recorded(inst, hours_ago=1, auto_terminate_at=deadline))

    assert result.returncode == 0, result.output
    assert "OVERDUE" not in result.output, result.output
    assert time.strftime("%Y-%m-%d %H:%M", time.localtime(deadline)) in row(result.output, "box"), result.output


def test_corrupt_state_file_is_reported_on_its_row_and_the_rest_still_show(tmp_path):
    """Catches: one bad state file hiding every config, or reading as "no instance"."""
    with FakeLambda() as fake:
        inst = fake.add_instance(status="active")
        add_config(tmp_path, "broken", "{not json")
        result = run_ls(fake, tmp_path, state=recorded(inst, hours_ago=1))

    assert "Traceback" not in result.output, result.output
    broken = row(result.output, "broken")
    assert any("state file" in c for c in broken), broken
    assert broken[1] != "-", broken  # never "no instance"
    assert "broken.state.json" in result.output, result.output
    assert inst in row(result.output, "box"), result.output


def test_exactly_one_list_call_and_no_ssh(tmp_path):
    """Catches: a Lambda read per config (slow, rate-limited) or reaching for ssh."""
    with FakeLambda() as fake:
        a = fake.add_instance(status="active")
        b = fake.add_instance(status="booting", ip=False)
        add_config(tmp_path, "two", recorded(b, hours_ago=1))
        add_config(tmp_path, "three", recorded("fake-instance-99"))
        add_config(tmp_path, "four")
        result = run_ls(fake, tmp_path, state=recorded(a, hours_ago=1))
        requests = list(fake.requests)

    assert result.returncode == 0, result.output
    assert requests == [("GET", "/api/v1/instances")], requests
    assert result.shim_calls == [], result.shim_calls
    assert "booting" in row(result.output, "two"), result.output


# --- Lambda can't be asked -------------------------------------------------------------------------


def test_lambda_unreachable_still_lists_configs_and_exits_nonzero(tmp_path):
    """Catches: `ls` dying with nothing shown (or exiting 0) when Lambda can't be reached."""
    with FakeLambda() as fake:
        add_config(tmp_path, "other")
        result = run_ls(fake, tmp_path, state=recorded("fake-instance-7", hours_ago=1),
                        base_url="http://127.0.0.1:9/api/v1")

    assert "Traceback" not in result.output, result.output
    assert result.returncode != 0, result.output
    cells = row(result.output, "box")
    assert "fake-instance-7" in cells and "unknown" in cells, cells
    assert row(result.output, "other")[1] == "-", result.output
    why = [line for line in result.output.splitlines() if "couldn't ask Lambda" in line.lower()
           or "lambda couldn't be asked" in line.lower()]
    assert len(why) == 1, result.output
    assert "reach" in why[0].lower(), why
    assert KEY not in result.output


def test_lambda_error_reply_still_lists_configs_and_exits_nonzero(tmp_path):
    """Catches: an error reply from Lambda read as "nothing running" (every row gone, exit 0)."""
    with FakeLambda(list_reads_then="http_500") as fake:
        fake.add_instance(status="active")
        result = run_ls(fake, tmp_path, state=recorded("fake-instance-1", hours_ago=1))

    assert result.returncode != 0, result.output
    cells = row(result.output, "box")
    assert "unknown" in cells and "gone" not in cells, cells
    assert fake.count("GET", "/instances") == 1  # no retry loop: ls stays fast
    assert KEY not in result.output


def test_no_api_key_still_lists_configs_says_why_and_never_prints_a_key(tmp_path):
    """Catches: a missing key crashing `ls` or hiding local state."""
    with FakeLambda() as fake:
        result = run_ls(fake, tmp_path, state=recorded("fake-instance-3", hours_ago=1), api_key=None)

    assert "Traceback" not in result.output, result.output
    assert result.returncode != 0, result.output
    assert "fake-instance-3" in row(result.output, "box"), result.output
    assert "LAMBDA_API_KEY" in result.output, result.output
    assert "secret_" not in result.output, result.output  # not even the example from the hint
    assert fake.requests == []
