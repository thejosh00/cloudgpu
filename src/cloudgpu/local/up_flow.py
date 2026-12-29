"""cloudgpu local.up_flow: moved from cli.py (item 8.5)."""

from __future__ import annotations

import sys
import time

from rich.markup import escape

from cloudgpu.local import apps, configs, display, lambda_api, liveness, orchestration, profiles
from cloudgpu.local.provisioning import _app_union, _apps_for_config, _clear_reprovision, _configure_auto_terminate, _forget_gone_launch, _install_missing, _recorded_profiles, _recover_recorded, _reprovision, _restart_services, _run_provision, _runtime_from_instance, _stop_launched, _stop_not_ready, _stop_unchanged
from cloudgpu.local.sync_steps import _install_sync, _plan_sync, _remove_sync, _report_up, _restore_from_bucket, _start_sync_timer, _verify_services
from cloudgpu.local.targets import _load_state, _report_overdue, _setup_host


def _waits_for_boot(inst: dict) -> bool:
    """Still coming up: booting, or active with no ip yet. Worth waiting on, not launching beside."""
    return inst.get("status") == "booting" or (inst.get("status") == "active" and not inst.get("ip"))


def _wait_for_booting(config_name: str, cfg: dict, inst: dict) -> dict:
    """Wait, bounded by the config's boot_minutes, for an instance on this filesystem to boot.

    Never launches. On timeout or failure stop, and say what is still billing.
    """
    inst_id = inst.get("id")
    poll = int(cfg.get("poll_seconds", 20))
    minutes = float(cfg.get("boot_minutes", 20))
    display.info(
        f"Instance {inst_id} on '{escape(cfg['filesystem'])}' is {liveness.describe(inst)}; "
        f"waiting up to {minutes:g} minutes for it rather than launching another..."
    )
    try:
        return {"id": inst_id, **orchestration.wait_active(inst_id, poll=poll, max_minutes=minutes)}
    except orchestration.BootFailed as e:
        if e.gone:
            _stop_unchanged(f"Instance {inst_id} {e}, so it is no longer billing. Run 'cloudgpu up -C {config_name}' to launch.")
        why = str(e)
    except (lambda_api.LambdaAPIError, lambda_api.LambdaReplyLost) as e:
        why = f"couldn't keep checking it: {e}"
    _stop_unchanged(
        f"Waiting for instance {inst_id} ({liveness.describe(inst)}) to boot: {why}. Not launching another.\n"
        f"Instance {inst_id} may still be running and billing. 'cloudgpu up -C {config_name}' waits for it "
        f"again; 'cloudgpu down -C {config_name}' terminates it."
    )


# The steps every `up` runs, in this order, whichever way it found its machine (plans/v2.md,
# Phase 2). Each is safe to run again, so an `up` stopped anywhere is finished by running it
# again.
UP_STEPS = (
    "find or launch the instance",
    "set up the instance",
    "arm the cap",
    "make apps match",
    "provision",
    "restart services",
    "verify",
    "report",
)


# The step of the running `up` and when it started (time.monotonic), so each says how long it took.
_current_step: dict = {"name": None, "started": 0.0}


def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 60}m{seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s"


def _step_done(*, stopped: bool = False) -> None:
    """Say how long the step that is running took (once), so an `up` shows where its time goes."""
    name = _current_step["name"]
    if name is None:
        return
    _current_step["name"] = None
    took = _duration(time.monotonic() - _current_step["started"])
    number = f"{UP_STEPS.index(name) + 1}/{len(UP_STEPS)}"
    display.info(f"Step {number} {'stopped after' if stopped else 'done in'} {took}.")


# The instance this `up`'s step 1 found or launched (None until then), so a stop after it can say
# what is still billing (item 2.3-fix). A stop in or before step 1 says its own thing or has no instance.
_up_instance: dict = {"found": False, "id": None}


def _still_billing(config_name: str, instance_id: str | None) -> str:
    return (f"Instance {instance_id or '?'} is still running and billing. "
            f"'cloudgpu down -C {config_name}' stops it; 'cloudgpu up -C {config_name}' tries again.")


def _up_stopped(config_name: str, stop: BaseException) -> None:
    """Every way `_up_locked` ends other than success comes through here (run_up), once.

    Says how long the step that stopped took, then, if step 1 had found or launched the instance and
    the stop is not a clean exit, which instance is still running and billing and what to run. This is
    the one place that sentence is said for a stopped `up`, so it is said exactly once, and last.
    """
    _step_done(stopped=True)
    code = stop.code if isinstance(stop, SystemExit) else 1
    if code in (0, None) or not _up_instance["found"]:
        return
    display.error(escape(_still_billing(config_name, _up_instance["id"])))


def _step(name: str) -> None:
    """Say which of UP_STEPS starts now, after how long the one before it took."""
    _step_done()
    display.info(f"[bold]Step {UP_STEPS.index(name) + 1}/{len(UP_STEPS)}: {name}[/bold]")
    _current_step.update(name=name, started=time.monotonic())


def _up_locked(config_name: str, cfg: dict, profile_list: list[dict]) -> None:
    filesystem = cfg["filesystem"]
    _up_instance.update(found=False, id=None)
    # Read before anything else: a state file that can't be used stops `up` here.
    state = _load_state(config_name)
    _report_overdue(config_name, state)  # reports only; this `up` is about to set a new deadline
    _recorded_profiles(state, warn=True)  # named once here; later steps leave them out quietly
    # Local only, and before any launch or ssh: a missing bucket key stops `up` here.
    sync_plan = _plan_sync(cfg, state, profile_list)

    _step("find or launch the instance")
    state = _find_or_launch(config_name, cfg, state)
    _up_instance.update(found=True, id=state.get("instance_id"))
    host = state["host"]

    # The config's filesystem must back the persistent dir, never whatever else is mounted.
    _step("set up the instance")
    persistent_dir, _ = _setup_host(host, filesystem)
    state["persistent_dir"] = persistent_dir
    configs.save_state(config_name, state)

    # Before the slow steps, so the cap holds even if an install or provisioning hangs.
    _step("arm the cap")
    deadline = _configure_auto_terminate(cfg, host, state.get("instance_id"), persistent_dir)
    if deadline is not None:
        state["auto_terminate_at"] = deadline
    else:
        state.pop("auto_terminate_at", None)
    configs.save_state(config_name, state)
    # Same step, after the cap: like it, the sync lives on the instance's own disk, so every
    # `up` puts it back (or takes it away). The restore goes between install and start: no
    # upload runs while files arrive, and no service has started yet (recovery is the next step).
    if sync_plan:
        _install_sync(config_name, state, persistent_dir, sync_plan)
        _restore_from_bucket(config_name, state, persistent_dir, sync_plan)
        _start_sync_timer(config_name, state, persistent_dir)
    else:
        _remove_sync(config_name, state, persistent_dir)

    # Recover what the filesystem records (once per `up`; the remote confirms each recorded
    # service, restarting only one that needs it), then install what this `up`'s profiles need and it lacks. This `up`'s
    # profiles are the requested ones plus the recorded ones a venv rebuild emptied.
    _step("make apps match")
    known = _recover_recorded(host, persistent_dir)
    redo, marked = _reprovision(config_name, state, known, profile_list)
    to_provision = profile_list + redo
    app_union = _app_union(to_provision)
    _install_missing(host, persistent_dir, app_union, known)

    # The only step that may have nothing to do. Each profile is recorded as soon as its own
    # provisioning succeeded, so an `up` stopped later still knows it is on the filesystem.
    _step("provision")
    if not to_provision:
        display.info("Nothing to provision.")
    for prof in to_provision:
        _run_provision(prof, host, persistent_dir)
        record = profiles.record_of(prof)
        if record not in (state.get("provisioned_profiles") or []):
            state["provisioned_profiles"] = [*(state.get("provisioned_profiles") or []), record]
        configs.save_state(config_name, state)

    # Everything on the machine (the recorded apps and this `up`'s) is compared with what it was
    # started from, and only what changed is restarted (2.4). Only when something was provisioned:
    # otherwise recovery did just that a moment ago. A re-provision mark goes only after this.
    _step("restart services")
    services = apps.service_apps(list(dict.fromkeys([*known, *app_union])))
    settled = not to_provision
    if not services:
        display.info("No service apps on this machine, so nothing to restart.")
    elif to_provision:
        settled = _restart_services(host, persistent_dir, services)
    else:
        display.info(
            f"Nothing was provisioned, so not restarting {', '.join(services)} again: "
            "recovery just confirmed them."
        )
    _clear_reprovision(host, persistent_dir, marked)

    # Success is what systemd says now, not what the restart's exit code said. The settle wait is
    # skipped only when the remote just waited it for every service, restarted or left running:
    # in recovery if nothing was provisioned, else in the step above. If that failed, wait it here.
    _step("verify")
    _verify_services(config_name, state, persistent_dir, services, settled=settled)

    _step("report")
    _report_up(config_name, state, persistent_dir, _apps_for_config(config_name))


def _find_or_launch(config_name: str, cfg: dict, state: dict) -> dict:
    """The config's instance, as the state to carry on with: reused, adopted or launched.

    Reuse a live instance if one is tracked for this config. The state file stays as it is until
    something replaces it: every way of stopping here keeps it, and what it records. Run again
    after an `up` that stopped later, this finds the instance that `up` recorded and launches
    nothing.
    """
    filesystem = cfg["filesystem"]
    tracked = state.get("instance_id")
    read = liveness.read_instance(tracked) if tracked else None
    if read and read.kind is liveness.Kind.UNKNOWN:
        _stop_unchanged(read.detail)
    if read and read.kind is liveness.Kind.ALIVE:
        inst = {"id": tracked, **read.instance}
        if not liveness.usable(inst):
            if not _waits_for_boot(inst):
                _stop_not_ready(config_name, inst)
            inst = _wait_for_booting(config_name, cfg, inst)
        ip = inst.get("ip")
        display.info(f"Reusing running instance {tracked} ({ip}).")
        state["host"] = f"ubuntu@{ip}"
        state["ip"] = ip
    else:
        provisioned = state.get("provisioned_profiles")
        if tracked:
            display.info("Tracked instance is gone; reconciling...")
        # Adopt an instance already mounting this filesystem (recovery / lost state).
        # The filesystem is the config's identity, so it's ours.
        mounting = liveness.find_mounting(filesystem)
        if mounting.kind is liveness.Kind.UNKNOWN:
            _stop_unchanged(mounting.detail)
        if mounting.kind is liveness.Kind.ALIVE:
            existing = mounting.instance
            if not liveness.usable(existing):
                if not _waits_for_boot(existing):
                    _stop_not_ready(config_name, existing)
                existing = _wait_for_booting(config_name, cfg, existing)
            display.info(
                f"Adopting running instance {existing.get('id')} ({existing.get('ip')}) "
                f"already mounting '{filesystem}'."
            )
            state = _runtime_from_instance(existing, filesystem)
        else:
            launched: dict = {}

            def save_launched(runtime: dict) -> None:
                # Written down before the boot wait, so nothing can leave it billing untracked.
                launched.update(runtime)
                early = dict(runtime)
                if provisioned:
                    early["provisioned_profiles"] = provisioned
                configs.save_state(config_name, early)

            try:
                state = orchestration.acquire_instance(cfg, on_launched=save_launched)
            except KeyboardInterrupt:
                if launched:
                    _stop_launched(config_name, launched, "Interrupted while waiting for the instance to boot.", 130)
                raise
            except orchestration.BootFailed as e:
                if e.gone:
                    _forget_gone_launch(config_name, state, launched, str(e))
                _stop_launched(config_name, launched, str(e))
            except lambda_api.LambdaReplyLost as e:
                if launched:
                    _stop_launched(config_name, launched, str(e))
                display.error(
                    f"{escape(str(e))}\nNot trying again: if that was a launch, it may have gone through, and "
                    f"an instance may be running and billing on filesystem '{escape(filesystem)}'. Check with "
                    f"'cloudgpu lambda instances'. Once it shows, 'cloudgpu up -C {config_name}' adopts it and "
                    f"'cloudgpu down -C {config_name}' terminates it."
                )
                sys.exit(1)
            except (orchestration.OrchestrationError, lambda_api.LambdaAPIError) as e:
                if launched:
                    _stop_launched(config_name, launched, str(e))
                display.error(str(e))
                sys.exit(1)
            if state.get("created_filesystem"):
                display.success(f"Created filesystem '{filesystem}' in {state['region']}.")
            display.success(
                f"Launched {state['instance_type']} in {state['region']} at {state['ip']} "
                f"({display.price(state.get('price_cents_per_hour'))})."
            )
        # Carry forward the set of profiles provisioned onto this filesystem.
        if provisioned:
            state["provisioned_profiles"] = provisioned
        configs.save_state(config_name, state)

    return state
