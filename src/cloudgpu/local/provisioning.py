"""cloudgpu local.provisioning: moved from cli.py (item 8.5)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from typing import NoReturn

import click
from rich.markup import escape

from cloudgpu.local import apps, config, configs, display, lambda_api, liveness, profiles, ssh, sync
from cloudgpu.local.targets import INSTALL_SSH_TIMEOUT, SSH_CONNECT_FAILED, _load_state, _marked_apps, _remote_cmd, _remote_run

# Installable apps come from the app registry (cloudgpu.local.apps); core stays generic.
AVAILABLE_APPS = apps.AVAILABLE_APPS


def _recorded_profiles(state: dict, *, warn: bool, unloadable: list | None = None) -> list[dict]:
    """The profiles the state file records as provisioned, loaded from what was recorded (a name
    under ./profiles, or a path). One that won't load is left out, and with ``warn`` named in a
    warning (and appended to ``unloadable``, if given); it stays recorded, so putting its folder
    back brings it back."""
    loaded: list[dict] = []
    for record in state.get("provisioned_profiles") or []:
        try:
            loaded.append(profiles.load_profile(record))
        except config.ConfigError as e:
            if unloadable is not None:
                unloadable.append(record)
            if warn:
                display.warn(escape(
                    f"Recorded profile '{record}' can't be loaded, so it is left out (its apps' ports, "
                    f"sync paths and re-provisioning): {e}"))
    return loaded


def _provisioned_profiles(config_name: str | None, *, warn: bool = False) -> list[dict]:
    """The profiles provisioned onto this config's instance (unloadable ones left out, and
    named in a warning with ``warn``)."""
    if not config_name:
        return []
    return _recorded_profiles(_load_state(config_name), warn=warn)


def _apps_for_config(config_name: str | None) -> list[str]:
    """Union of apps across the profiles provisioned onto this config's instance."""
    result: list[str] = []
    for profile in _provisioned_profiles(config_name):
        for a in profile.get("apps", []):
            if a not in result:
                result.append(a)
    return result


def _config_ports(config_name: str | None, *, warn: bool = False) -> list[int]:
    """Ports to forward for the config: its apps' ports, plus profile-declared ones.

    A profile can serve something its provision script installed rather than an app
    (imgv, say), so its 'ports' are forwarded alongside the app ports. With ``warn``, a
    recorded profile that won't load is named.
    """
    provisioned = _provisioned_profiles(config_name, warn=warn)
    ports = apps.app_ports([a for p in provisioned for a in p.get("apps", [])])
    for profile in provisioned:
        for port in profile.get("ports", []):
            if port not in ports:
                ports.append(port)
    return ports


# --- profile-driven machine management ------------------------------------


def _stop_unchanged(message: str) -> NoReturn:
    """Stop without touching anything, and say where to look."""
    display.error(
        f"{escape(message)}\nNothing was changed. Look with 'cloudgpu lambda instances'."
    )
    sys.exit(1)


def _stop_not_ready(config_name: str, inst: dict) -> NoReturn:
    """An instance exists but can't be used yet: another launch would bill twice."""
    status = liveness.describe(inst)
    _stop_unchanged(
        f"Instance {inst.get('id')} is {status}, so not launching another. It may still be billing.\n"
        f"'cloudgpu up -C {config_name}' uses it once it's active; 'cloudgpu down -C {config_name}' terminates it."
    )


def _stop_launched(config_name: str, runtime: dict, why: str, code: int = 1) -> NoReturn:
    """A launch went through and `up` can't go on: say what's running and billed, and what to run."""
    display.error(
        f"{escape(why)}\nInstance {runtime.get('instance_id')} ({runtime.get('instance_type')}, "
        f"{runtime.get('region')}) is still running and billed, and is saved for this config. "
        f"'cloudgpu up -C {config_name}' picks it up again; 'cloudgpu down -C {config_name}' terminates it."
    )
    sys.exit(code)


def _forget_gone_launch(config_name: str, before: dict, runtime: dict, why: str) -> NoReturn:
    """The launched instance terminated while booting: put the state back as it was before the launch.

    Lambda said terminated, so nothing bills and there's nothing for `down` to do; keeping the id
    would only make the next `up` read it to learn the same thing.
    """
    if before:
        configs.save_state(config_name, before)
    else:
        configs.clear_state(config_name)
    display.error(
        f"{escape(why)}\nInstance {runtime.get('instance_id')} ({runtime.get('instance_type')}, "
        f"{runtime.get('region')}) is terminated, so nothing is left running from this launch. "
        f"Run 'cloudgpu up -C {config_name}' to try again."
    )
    sys.exit(1)


def _runtime_from_instance(inst: dict, filesystem: str) -> dict:
    """Build a runtime dict from a Lambda instance object (used when adopting)."""
    itype = inst.get("instance_type") or {}
    region = inst.get("region") or {}
    ip = inst.get("ip")
    return {
        "instance_id": inst.get("id"),
        "ip": ip,
        "host": f"ubuntu@{ip}",
        "filesystem": filesystem,
        "instance_type": itype.get("name") if isinstance(itype, dict) else None,
        "region": region.get("name") if isinstance(region, dict) else region,
        "ssh_key": (inst.get("ssh_key_names") or [None])[0],
        "price_cents_per_hour": itype.get("price_cents_per_hour") if isinstance(itype, dict) else None,
    }


def _recover_recorded(host: str, persistent_dir: str, restart_later: list[str] | None = None) -> dict:
    """Recover every app the filesystem's state.json records; return what it records.

    Recover restores the recorded apps (no re-download). Nothing recorded: no recover.
    A failed recover fails the command. What's returned is read after the recover, so it carries
    the re-provision marks a venv rebuild left (see _reprovision). ``restart_later``: apps the
    caller restarts itself afterwards, so recover doesn't restart them as well.
    """
    output = _remote_run(host, persistent_dir, "status")
    known = json.loads(output).get("apps", {})
    if known:
        display.info("Recovering existing apps from persistent storage...")
        later = [f"--restart-later {a}" for a in restart_later or [] if a in known]
        result = ssh.ssh_run(host, _remote_cmd(persistent_dir, "recover", later), capture=False, timeout=3600)
        if not result.ok:
            display.error(f"Recovery failed (exit code {result.returncode})")
            sys.exit(1)
        known = json.loads(_remote_run(host, persistent_dir, "status")).get("apps", {})
    return known


def _reprovision(config_name: str, state: dict, known: dict,
                 profile_list: list[dict]) -> tuple[list[dict], list[str]]:
    """The recorded profiles to provision again because recovery rebuilt an app's venv.

    A rebuild loses what provisioning put into the venv (custom nodes' requirements), so the
    remote records ``reprovision`` on the app until it's cleared. Returns (the recorded profiles
    using a marked app that aren't in ``profile_list`` already, the marked apps whose marks can be
    cleared once those are provisioned). A recorded profile that won't load might use a marked
    app, so then nothing is cleared, and the warning says what to fix.
    """
    marked = _marked_apps(known)
    if not marked:
        return [], []
    requested = {p["dir"] for p in profile_list}
    redo: list[dict] = []
    unloadable: list[str] = []
    for record in state.get("provisioned_profiles") or []:
        try:
            prof = profiles.load_profile(record)
        except config.ConfigError:
            unloadable.append(record)  # named, with the reason, by `up` and `provision` already
            continue
        if prof["dir"] not in requested and any(a in marked for a in prof.get("apps", [])):
            requested.add(prof["dir"])
            redo.append(prof)
    apps_list = ", ".join(marked)
    if redo:
        display.warn(f"Recovery rebuilt the venv of {apps_list}; provisioning "
                     f"{', '.join(p['name'] for p in redo)} again to put back what it installed.")
    if unloadable:
        display.warn(
            f"Recovery rebuilt the venv of {apps_list}, and recorded profile(s) "
            f"{escape(', '.join(unloadable))} can't be loaded, so they can't be provisioned again. "
            f"Fix them and run 'cloudgpu up -C {config_name} -P {escape(','.join(unloadable))}'; "
            "until then every 'up' asks again.")
        return redo, []
    return redo, marked


def _clear_reprovision(host: str, persistent_dir: str, marked: list[str]) -> None:
    """Drop the marks, now the profiles using those apps were provisioned again."""
    for app in marked:
        result = ssh.ssh_run(host, _remote_cmd(persistent_dir, "clear-reprovision", [f"--app {app}"]),
                             timeout=120)
        if not result.ok:
            display.warn(f"Couldn't clear {app}'s re-provision mark (exit {result.returncode}); "
                         "the next 'up' provisions its profiles again.")


def _ensure_apps(host: str, persistent_dir: str, app_list: list[str], known: dict | None = None) -> None:
    """Converge installed apps to the profile: recover what exists, install what's missing.

    ``known`` is what an earlier ``_recover_recorded`` returned this run (``up`` recovers on
    every run); given it, recovery isn't repeated.
    """
    if not app_list:
        return
    if known is None:
        known = _recover_recorded(host, persistent_dir)
    _install_missing(host, persistent_dir, app_list, known)


def _install_missing(host: str, persistent_dir: str, app_list: list[str], known: dict) -> None:
    """Install each app in ``app_list`` that the filesystem (``known``) doesn't record yet.

    Safe to run again: an app whose install finished is recorded, so it isn't installed twice.
    """
    for app in [a for a in app_list if a not in known]:
        if app not in AVAILABLE_APPS:
            display.warn(f"Unknown app '{app}' in profile; skipping. Known: {', '.join(AVAILABLE_APPS)}")
            continue
        display.info(f"Installing {app}...")
        # The filesystem records an app only when its installer finishes, so an install stopped
        # here (any way) isn't recorded and the next `up` installs it again.
        not_recorded = f"{app} isn't recorded as installed; run 'up' again to carry on from there."
        try:
            result = ssh.ssh_run(
                host, _remote_cmd(persistent_dir, "install", [f"--app {app}"]),
                capture=False, timeout=INSTALL_SSH_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            display.error(f"Installing {app} timed out after {INSTALL_SSH_TIMEOUT // 60} minutes "
                          f"on {escape(host)}; {not_recorded}")
            sys.exit(1)
        if result.returncode == SSH_CONNECT_FAILED:
            # ssh's own 255: the connection was lost (keepalive unanswered) or never made.
            display.error(f"Lost the ssh connection to {escape(host)} while installing {app} "
                          f"(ssh exit {SSH_CONNECT_FAILED}); {not_recorded}")
            sys.exit(1)
        if not result.ok:
            display.error(f"Installing {app} failed (exit code {result.returncode})")
            sys.exit(1)


def _run_provision(profile: dict, host: str, persistent_dir: str) -> bool:
    """Run the profile's provisioning (if any) on the instance.

    The profile folder itself is the payload: it's rsynced to the instance (excluding
    tool state / secrets / VCS) and its entry point (``provision.py`` preferred, else
    ``provision.sh``) runs from inside it on every `up`, with the persistent-dir paths +
    CLOUDGPU_PROVISION_DIR in the environment and cloudgpu/bin on PATH. Output streams
    live; a non-zero exit fails `up`. A profile with no entry point skips provisioning.

    The entry point stays ubuntu, with every secret: it's the person's own script. Anything
    it runs from a venv or app dir must go through CLOUDGPU_RUN_AS_APP (remote/run_as_app.py).
    """
    pdir = profile["dir"]
    if (pdir / "provision.py").exists():
        entry = "python3 provision.py"
    elif (pdir / "provision.sh").exists():
        entry = "chmod +x provision.sh && bash provision.sh"
    else:
        return False  # no provisioning in this profile

    display.info(f"Provisioning '{profile['name']}'...")
    bin_dir = f"{persistent_dir}/cloudgpu/bin"
    # Per-profile remote dir so multiple profiles on one instance don't collide.
    remote_dir = f"{persistent_dir}/cloudgpu/provision/{profile['name']}"
    sync.copy_dir(str(pdir), host, remote_dir, exclude=profiles.PROVISION_EXCLUDES)

    # Secrets (e.g. CIVITAI_TOKEN): transfer the file as content (never on the command
    # line), source it into the environment on the instance, and delete it right after
    # sourcing — before the provision entry point runs (and so before it, or the
    # service restart that follows, can start any app service). The EXIT trap is only
    # a backstop if sourcing itself fails. It goes to an ephemeral home path (not the
    # persistent filesystem) so it doesn't linger on shared storage.
    secrets_prefix = ""
    if profiles.secrets_file().exists():
        sync.copy_file(str(profiles.secrets_file()), host, ".cloudgpu-secrets.env")
        secrets_prefix = (
            'S="$HOME/.cloudgpu-secrets.env"; chmod 600 "$S"; '
            'trap \'rm -f "$S"\' EXIT; set -a; . "$S"; set +a; rm -f "$S"; '
        )
        display.info("Loaded secrets for provisioning.")

    env = (
        f"CLOUDGPU_PERSISTENT_DIR={persistent_dir} "
        f"CLOUDGPU_APPS_DIR={persistent_dir}/apps "
        f"CLOUDGPU_VENVS_DIR={persistent_dir}/venvs "
        f"CLOUDGPU_BIN_DIR={bin_dir} "
        f"CLOUDGPU_PROVISION_DIR={remote_dir} "
        f"CLOUDGPU_RUN_AS_APP={persistent_dir}/cloudgpu/remote/run_as_app.py "
        f"PATH={bin_dir}:$PATH"
    )
    # umask 002: files provisioning creates in the (setgid, cloudgpu-app group) app dirs
    # stay group-writable, so the unprivileged app services can still write them.
    command = f"{secrets_prefix}umask 002 && cd {remote_dir} && export {env} && {entry}"
    result = ssh.ssh_run(host, command, capture=False, timeout=int(profile.get("provision_timeout", 3600)))
    if not result.ok:
        display.error(f"Provision failed (exit code {result.returncode})")
        sys.exit(1)
    display.success("Provision complete.")
    return True


def _configure_auto_terminate(cfg: dict, host: str, instance_id: str | None, persistent_dir: str) -> int | None:
    """Converge the instance's self-terminate timer to the config's auto_terminate_hours.

    With hours > 0 the instance gets a root-only systemd timer that terminates it via
    the Lambda API once the deadline passes — a billing cap that holds even if this
    machine never runs 'cloudgpu down'. Each 'up' re-arms, so the deadline is always
    auto_terminate_hours after the latest 'up'; hours <= 0 disarms. idle_terminate_minutes
    > 0 also terminates it after that long with no activity (re-arming without it turns
    that off; the hours stay a hard ceiling either way). Returns the deadline
    epoch when armed, else None. A failure fails 'up' loudly: a cap the user asked for
    must never be silently absent.
    """
    hours = float(cfg.get("auto_terminate_hours") or 0)
    idle = float(cfg.get("idle_terminate_minutes") or 0)
    try:
        if hours <= 0:
            _remote_run(host, persistent_dir, "autoterminate", ["--hours 0"])
            return None
        if not instance_id:
            display.warn(
                "auto_terminate_hours is set but this instance's id is unknown; "
                "skipping the auto-terminate guard."
            )
            return None
        api_key = os.environ.get(lambda_api.API_KEY_ENV)
        if not api_key:
            display.warn(
                f"auto_terminate_hours is set but {lambda_api.API_KEY_ENV} is not; "
                "skipping the auto-terminate guard."
            )
            return None
        # The key travels as file content (over the rsync stream), never on a command
        # line; the remote side moves it to root-only storage and deletes this copy.
        fd, tmp = tempfile.mkstemp(prefix="cloudgpu-lambda-", suffix=".env")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(f"LAMBDA_API_KEY={api_key}\n")
            sync.copy_file(tmp, host, ".cloudgpu-lambda.env")
        finally:
            os.remove(tmp)
        idle_note = f", or after {idle:g} minutes idle" if idle > 0 else ""
        display.info(f"Arming auto-terminate ({hours:g}h{idle_note})...")
        _remote_run(
            host, persistent_dir, "autoterminate",
            [f"--hours {hours:g}", f"--instance-id {instance_id}",
             "--key-file .cloudgpu-lambda.env"]
            + ([f"--idle-minutes {idle:g}"] if idle > 0 else []),
        )
        return int(time.time() + hours * 3600)
    except ssh.SSHError as e:
        display.error(f"Could not configure auto-terminate: {e}")
        sys.exit(1)


def _restart_services(host: str, persistent_dir: str, app_list: list[str], *,
                      always: bool = False) -> bool:
    """After provisioning: restart the service apps that need it, or with ``always`` all of them.

    The remote compares, says what it restarts and why, and waits for each to stay up. True if
    every one did; a failure is a warning here, and the caller decides what it means.
    """
    services = apps.service_apps(app_list)
    if not services:
        return True
    display.info(f"Restarting {', '.join(services)}..." if always
                 else f"Checking whether to restart {', '.join(services)}...")
    args = [f"--app {s}" for s in services] + (["--always"] if always else [])
    result = ssh.ssh_run(host, _remote_cmd(persistent_dir, "restart-services", args),
                         capture=False, timeout=900)
    if not result.ok:
        display.warn(f"Could not restart services (exit {result.returncode}); they may still be starting.")
    return result.ok


def _parse_profiles(profile_csv: str | None) -> list[dict]:
    """Load each profile in a comma-separated list; UsageError on any bad name."""
    names = [p.strip() for p in (profile_csv or "").split(",") if p.strip()]
    loaded = []
    for n in names:
        try:
            loaded.append(profiles.load_profile(n))
        except config.ConfigError as e:
            raise click.UsageError(str(e)) from e
    return loaded


def _config_profiles(cfg: dict) -> list[dict]:
    """Load each profile the config lists; UsageError naming the profile and the config file."""
    loaded = []
    for n in cfg.get("profiles") or []:
        try:
            loaded.append(profiles.load_profile(n))
        except config.ConfigError as e:
            raise click.UsageError(
                f"{cfg['path']}: can't load profile '{n}' listed in 'profiles': {e}"
            ) from e
    return loaded


def _each_once(profile_list: list[dict]) -> list[dict]:
    """The profiles in order, without a later one that is the same folder as an earlier one."""
    seen: set = set()
    once = []
    for prof in profile_list:
        if prof["dir"] not in seen:
            seen.add(prof["dir"])
            once.append(prof)
    return once


def _app_union(profile_list: list[dict]) -> list[str]:
    """Every app the profiles name, each once, in the order first named."""
    app_union: list[str] = []
    for prof in profile_list:
        for a in prof.get("apps", []):
            if a not in app_union:
                app_union.append(a)
    return app_union


def _provision_profiles(config_name: str, state: dict, host: str, persistent_dir: str,
                        profile_list: list[dict], known: dict | None = None) -> list[str]:
    """Ensure apps + run provisioning for each profile, record them in state.

    Returns the union of the profiles' apps (for reporting / port forwarding). The union
    is installed once (so `recover` runs a single time), then each profile's payload is
    provisioned into its own remote dir. Each profile's record (its name, or its resolved path
    when given by a path outside ./profiles) is merged into state['provisioned_profiles']. ``known``: the apps already recovered this run, if any.
    """
    app_union = _app_union(profile_list)

    _ensure_apps(host, persistent_dir, app_union, known)
    for prof in profile_list:
        _run_provision(prof, host, persistent_dir)
    # Always, for a change the comparison `up` makes can't see (2.4).
    restarted = _restart_services(host, persistent_dir, app_union, always=True)

    provisioned = list(state.get("provisioned_profiles") or [])
    for prof in profile_list:
        if profiles.record_of(prof) not in provisioned:
            provisioned.append(profiles.record_of(prof))
    state["provisioned_profiles"] = provisioned
    configs.save_state(config_name, state)
    if restarted is False:
        display.error(f"Provisioned, but not every service of {', '.join(app_union)} is confirmed running; "
                      "see above for why.")
        sys.exit(1)
    return app_union
