"""An `up` that stops once its instance exists says that instance is still running and billing
(plan item 2.3-fix, a follow-up to 2.3).

On a real instance an `up` stopped in step 4 (a broken ComfyUI unit: recovery failed) and never
said the machine it had just set up was still billing. Every stop after step 1 has found or launched
the instance now ends with the same sentence the sync and verify stops already used, exactly once;
a stop before any instance exists claims nothing.

No real API, instance or key: the real CLI runs in a subprocess against the fake Lambda, with ssh
and rsync shimmed (tests/fake_lambda).
"""

from __future__ import annotations

import json
import time

import pytest

from tests.fake_lambda import FakeLambda, run_cloudgpu

BILLING = "is still running and billing"
RECORDED = {"comfyui": {"status": "installed", "version": "1", "app_dir": "/lambda/nfs/box-fs/apps/comfyui"}}


def _sentence(instance_id: str) -> str:
    return (f"Instance {instance_id} is still running and billing. "
            "'cloudgpu down -C box' stops it; 'cloudgpu up -C box' tries again.")


def _flat(result) -> str:
    """The output with rich's line wrapping undone."""
    return " ".join(result.output.split())


def _steps(result) -> list[str]:
    return [line.split(": ", 1)[1].strip() for line in result.output.splitlines()
            if line.startswith("Step ") and ": " in line]


def _profile(workdir, name, apps=(), provision=True):
    d = workdir / "profiles" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "cloudgpu.toml").write_text(f"apps = {json.dumps(list(apps))}\n")
    if provision:
        (d / "provision.py").write_text("print('provisioned')\n")


def _up(fake, workdir, way="fresh", **kwargs):
    """One `up -C box`; `way` makes it launch ("fresh"), reuse ("reused") or adopt ("adopted")."""
    state = kwargs.pop("state", None)
    if way == "reused":
        state = {**(state or {}), "instance_id": fake.add_instance()}
    elif way == "adopted":
        fake.add_instance()
    result = run_cloudgpu(fake, workdir, ["up", "--config", "box"], state=state, **kwargs)
    assert "Traceback" not in result.output, result.output
    return result


def _assert_says_billing_once(result, fake, stopped_in: str):
    """Stopped non-zero in `stopped_in`, and the output ends by naming the instance that bills."""
    [instance_id] = fake.alive()
    out = _flat(result)
    assert result.returncode == 1, result.output
    assert _steps(result)[-1] == stopped_in, result.output
    assert out.count(BILLING) == 1, result.output
    assert _sentence(instance_id) in out, result.output
    # stdout then stderr: the sentence is the last thing `up` says.
    assert out.endswith(_sentence(instance_id)), result.output


# --- stops that said nothing about billing before 2.3-fix ----------------------------------------


def test_step_2_ssh_never_answering_says_the_instance_is_billing(tmp_path):
    """Catches: `up` giving up on ssh after launching, with no word that the machine is billing."""
    with FakeLambda() as fake:
        result = _up(fake, tmp_path, pace=100, shim_env={"FAKE_SHIM_SSH_DOWN_TRIES": "always"})
        _assert_says_billing_once(result, fake, "set up the instance")
    assert "Cannot connect to ubuntu@" in result.output, result.output


def test_step_3_cap_failing_says_the_instance_is_billing(tmp_path):
    """Catches: a cap that couldn't be set leaving a running instance unmentioned."""
    with FakeLambda() as fake:
        result = _up(fake, tmp_path, "adopted", shim_env={"FAKE_SHIM_FAIL_ON": " autoterminate "})
        _assert_says_billing_once(result, fake, "arm the cap")
    assert "Could not configure auto-terminate" in result.output, result.output


@pytest.mark.parametrize("way", ["fresh", "reused"])
def test_step_4_recovery_failing_says_the_instance_is_billing(tmp_path, way):
    """Catches: the on-instance failure itself (a broken unit: "Recovery failed", then silence)."""
    with FakeLambda() as fake:
        result = _up(fake, tmp_path, way, shim_env={"FAKE_SHIM_APPS": json.dumps(RECORDED),
                                                    "FAKE_SHIM_RECOVER_EXIT": "1"})
        _assert_says_billing_once(result, fake, "make apps match")
    assert "Recovery failed (exit code 1)" in result.output, result.output


def test_step_4_an_app_install_failing_says_the_instance_is_billing(tmp_path):
    """Catches: an app install that fails in step 4 leaving the running instance unmentioned."""
    _profile(tmp_path, "gen", ["comfyui"], provision=False)
    with FakeLambda() as fake:
        result = _up(fake, tmp_path, config_extra='profiles = ["gen"]\n',
                     shim_env={"FAKE_SHIM_FAIL_ON": " install --app comfyui"})
        _assert_says_billing_once(result, fake, "make apps match")
    assert "Installing comfyui failed" in result.output, result.output


def test_step_5_a_provision_script_failing_says_the_instance_is_billing(tmp_path):
    """Catches: a profile's provisioning failing in step 5 with no word that the machine bills."""
    _profile(tmp_path, "nodes")
    with FakeLambda() as fake:
        result = _up(fake, tmp_path, "adopted", config_extra='profiles = ["nodes"]\n',
                     shim_env={"FAKE_SHIM_PROVISION_EXIT": "1"})
        _assert_says_billing_once(result, fake, "provision")
    assert "Provision failed (exit code 1)" in result.output, result.output


def test_ctrl_c_after_step_1_says_the_instance_is_billing(tmp_path):
    """Catches: a Ctrl-C during step 2 leaving the launched, billing instance unmentioned."""
    log = tmp_path / "shim-calls.jsonl"

    def waiting():
        return log.exists() and log.read_text().count('"echo ok"') >= 2

    with FakeLambda() as fake:
        result = run_cloudgpu(fake, tmp_path, ["up", "--config", "box"], timeout=60,
                              shim_env={"FAKE_SHIM_SSH_DOWN_TRIES": "always"}, interrupt_when=waiting)
        [instance_id] = fake.alive()
    out = _flat(result)
    assert result.returncode != 0, result.output
    assert _steps(result)[-1] == "set up the instance", result.output
    assert out.count(BILLING) == 1 and _sentence(instance_id) in out, result.output


# --- stops that already said it: still exactly once ----------------------------------------------


def test_a_sync_stop_says_it_exactly_once(tmp_path):
    """Catches: the sync stop's own sentence and the general one both printed."""
    with FakeLambda() as fake:
        result = _up(fake, tmp_path, "reused", shim_env={"FAKE_SHIM_FAIL_ON": " datasync remove"})
        _assert_says_billing_once(result, fake, "arm the cap")
    assert "Could not remove the bucket sync" in result.output, result.output


def test_a_verify_stop_says_it_exactly_once(tmp_path):
    """Catches: the verify stop's own sentence and the general one both printed."""
    dead = {"name": "comfyui", "ok": False, "active": "failed", "sub": "failed", "restarts": "3", "journal": "boom"}
    with FakeLambda() as fake:
        result = _up(fake, tmp_path, shim_env={"FAKE_SHIM_APPS": json.dumps(RECORDED),
                                               "FAKE_SHIM_VERIFY": json.dumps({"services": [dead]})})
        _assert_says_billing_once(result, fake, "verify")
    assert "Service 'comfyui' is not running" in _flat(result), result.output


# --- no instance, no claim; success unchanged ----------------------------------------------------


def test_an_unusable_state_file_claims_nothing_is_billing(tmp_path):
    """Catches: a stop before any instance exists claiming one is billing."""
    with FakeLambda() as fake:
        result = _up(fake, tmp_path, state=[])
        assert fake.launches == [] and fake.alive() == []
    assert result.returncode == 1, result.output
    assert BILLING not in _flat(result), result.output


def test_no_capacity_claims_nothing_is_billing(tmp_path):
    """Catches: a step-1 stop with nothing launched claiming an instance is billing."""
    with FakeLambda(then="insufficient_capacity") as fake:
        result = _up(fake, tmp_path, max_hours=0.0001, pace=1000)
        assert fake.alive() == []
    assert result.returncode == 1, result.output
    assert "Timed out" in result.output, result.output
    assert BILLING not in _flat(result), result.output


def test_a_successful_up_is_unchanged(tmp_path):
    """Catches: the stop sentence printed by an `up` that succeeded."""
    with FakeLambda() as fake:
        result = _up(fake, tmp_path)
    assert result.returncode == 0, result.output
    assert _steps(result)[-1] == "report" and "Config 'box' is up" in result.output, result.output
    assert BILLING not in _flat(result), result.output
