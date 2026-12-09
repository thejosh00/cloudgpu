"""0.3-fix2: `cloudgpu forget -C <config>` clears a tracked instance Lambda won't settle.

Lambda was seen (2026-12-09) answering the per-id read `active` with an ip for an instance it no longer
lists; `up` and `down` then stop on UNKNOWN for ever (I37). `forget` shows both reads, refuses while the
listing has the id or can't be read, and otherwise clears the config's state once confirmed. It never asks
Lambda to change anything. Everything here runs the real CLI in a subprocess against the fake Lambda.
"""

from __future__ import annotations

import json

import pytest

from tests.fake_lambda import FakeLambda, run_cloudgpu

PACE = 30
TRACKED_ID = "fake-instance-1"
FORGET = ["forget", "-C", "box"]


def tracked_state(instance_id=TRACKED_ID):
    return {
        "instance_id": instance_id,
        "ip": "192.0.2.1",
        "host": "ubuntu@192.0.2.1",
        "filesystem": "box-fs",
        "provisioned_profiles": ["alpha", "beta"],
    }


def flat(output: str) -> str:
    return " ".join(output.split())


def assert_no_lambda_write(fake, result):
    """No terminate, no filesystem delete, no launch: only reads."""
    assert fake.launches == [], result.output
    assert fake.count("POST", "/terminate") == 0, result.output
    assert fake.deleted_filesystems == [], result.output
    assert [r for r in fake.requests if r[0] != "GET"] == [], result.output
    assert "Traceback" not in result.output, result.output


def assert_each_read_once(fake):
    assert fake.count("GET", f"/instances/{TRACKED_ID}") == 1
    assert fake.count("GET", "/api/v1/instances") == 1


def test_forget_shows_both_reads_and_the_warning(tmp_path):
    """Catches: forget acting on one read alone, or without saying what Lambda said and what forgetting risks."""
    state = tracked_state()
    with FakeLambda(instance_reads_then="200_stale_active") as fake:
        result = run_cloudgpu(fake, tmp_path, FORGET, state=state, pace=PACE, input="n\n")

    out = flat(result.output)
    assert "'active'" in out and "192.0.2.1" in out, result.output  # the per-id read
    assert "instance list doesn't have it" in out, result.output  # the listing
    assert "keep billing" in out, result.output
    assert_each_read_once(fake)
    assert_no_lambda_write(fake, result)


def test_forget_yes_clears_the_state(tmp_path):
    """Catches: forget never clearing the stale id, so `up` and `down` stay stuck on UNKNOWN."""
    with FakeLambda(instance_reads_then="200_stale_active") as fake:
        result = run_cloudgpu(fake, tmp_path, [*FORGET, "--yes"], state=tracked_state(), pace=PACE)

    assert result.returncode == 0, result.output
    assert result.state_bytes is None, result.output  # the same end state `down` leaves for a gone instance
    assert TRACKED_ID in result.output
    assert_each_read_once(fake)
    assert_no_lambda_write(fake, result)


def test_forget_confirmed_at_the_prompt_clears_the_state(tmp_path):
    """Catches: a prompt whose yes doesn't clear, so only --yes works."""
    with FakeLambda(instance_reads_then="200_stale_active") as fake:
        result = run_cloudgpu(fake, tmp_path, FORGET, state=tracked_state(), pace=PACE, input="y\n")

    assert result.returncode == 0, result.output
    assert result.state_bytes is None, result.output
    assert_no_lambda_write(fake, result)


def test_forget_declined_leaves_the_state_bytes_identical(tmp_path):
    """Catches: clearing (or rewriting) the state when the person said no."""
    state = tracked_state()
    with FakeLambda(instance_reads_then="200_stale_active") as fake:
        result = run_cloudgpu(fake, tmp_path, FORGET, state=state, pace=PACE, input="n\n")

    assert result.returncode != 0, result.output
    assert result.state_bytes == json.dumps(state).encode()
    assert "Nothing was changed" in result.output, result.output
    assert_no_lambda_write(fake, result)


@pytest.mark.parametrize("per_id", ["ok", "200_stale_active"])
def test_forget_refuses_while_the_listing_has_the_id(tmp_path, per_id):
    """Catches: forgetting an instance Lambda still lists, leaving it billing with no config that knows it."""
    state = tracked_state()
    with FakeLambda(instance_reads_then=per_id) as fake:
        fake.add_instance()  # fake-instance-1, active, listed
        result = run_cloudgpu(fake, tmp_path, [*FORGET, "--yes"], state=state, pace=PACE)

    assert result.returncode != 0, result.output
    assert result.state_bytes == json.dumps(state).encode()
    assert "cloudgpu down -C box" in flat(result.output), result.output
    assert fake.alive() == [TRACKED_ID]
    assert_each_read_once(fake)
    assert_no_lambda_write(fake, result)


@pytest.mark.parametrize("mode", ["http_503", "drop", "200_html", "200_not_a_list", "http_401"])
def test_forget_refuses_when_the_listing_cant_be_read(tmp_path, mode):
    """Catches: a failed listing read taken as "not listed", which would forget a live instance."""
    state = tracked_state()
    with FakeLambda(instance_reads_then="200_stale_active", list_reads_then=mode) as fake:
        result = run_cloudgpu(fake, tmp_path, [*FORGET, "--yes"], state=state, pace=PACE)

    assert result.returncode != 0, result.output
    assert result.state_bytes == json.dumps(state).encode()
    assert "couldn't be read" in flat(result.output), result.output
    assert_no_lambda_write(fake, result)


def test_forget_shows_a_per_id_read_error_and_still_goes_by_the_listing(tmp_path):
    """Catches: a per-id read error crashing forget, or not being shown to the person."""
    with FakeLambda(instance_reads_then="http_503") as fake:
        result = run_cloudgpu(fake, tmp_path, [*FORGET, "--yes"], state=tracked_state(), pace=PACE)

    assert result.returncode == 0, result.output
    assert "Unavailable" in result.output, result.output
    assert result.state_bytes is None
    assert_each_read_once(fake)
    assert_no_lambda_write(fake, result)


@pytest.mark.parametrize("state", [None, {"provisioned_profiles": ["alpha"]}])
def test_forget_with_no_saved_instance_changes_nothing(tmp_path, state):
    """Catches: forget failing, reading Lambda or touching the state when there is nothing to forget."""
    with FakeLambda(instance_reads_then="200_stale_active") as fake:
        result = run_cloudgpu(fake, tmp_path, [*FORGET, "--yes"], state=state, pace=PACE)

    assert result.returncode == 0, result.output
    assert "no saved instance" in result.output.lower(), result.output
    assert result.state_bytes == (None if state is None else json.dumps(state).encode())
    assert fake.requests == []
    assert_no_lambda_write(fake, result)


@pytest.mark.parametrize("text", ["", "{not json", "[1, 2]"])
def test_forget_reports_an_unusable_state_file_and_leaves_it(tmp_path, text):
    """Catches: an unusable state file read as "no instance" (exit 0) or overwritten."""
    (tmp_path / "configs").mkdir()
    state_file = tmp_path / "configs" / "box.state.json"
    state_file.write_text(text)
    with FakeLambda(instance_reads_then="200_stale_active") as fake:
        result = run_cloudgpu(fake, tmp_path, [*FORGET, "--yes"], pace=PACE)

    assert result.returncode != 0, result.output
    assert "can't be used" in flat(result.output), result.output
    assert state_file.read_bytes() == text.encode()
    assert fake.requests == []
    assert_no_lambda_write(fake, result)


def test_forget_refuses_while_the_listing_has_the_id_as_terminated(tmp_path):
    """Catches: forgetting an id Lambda still lists at all; the spec refuses whenever the list has it, even
    `terminated`, and forget goes ahead only once Lambda drops it from the list."""
    state = tracked_state()
    with FakeLambda(instance_reads_then="200_stale_active") as fake:
        fake.add_instance(status="terminated", ip=False)  # fake-instance-1, listed as terminated
        result = run_cloudgpu(fake, tmp_path, [*FORGET, "--yes"], state=state, pace=PACE)

    assert result.returncode != 0, result.output
    assert result.state_bytes == json.dumps(state).encode()
    assert "'terminated'" in result.output, result.output
    assert_each_read_once(fake)
    assert_no_lambda_write(fake, result)
