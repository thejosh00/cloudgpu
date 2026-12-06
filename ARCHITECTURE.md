# cloudgpu — architecture

Last checked against: `bb0d13a` on 2026-12-05 (gpu-check-runner M2 added wait/poll/interrupt/probe steps, rebased on 6.2 idle window and 6.3 default cap)

## Purpose and boundaries

A Python CLI that declaratively manages GPU machines on Lambda Cloud for one person: a config
(the hardware, and the profiles it should carry) plus profiles (what to install) go in, and
`cloudgpu up` finds capacity, launches, sets the machine up and installs or recovers the apps. Machines are disposable; the persistent
filesystem is what lasts, so a terminated instance is routine.

**Out of scope:** other cloud providers, a control-plane service or web UI, containers
(`plans/v2.md` "Non-goals"); anything needing pip on the instance (the remote side is stdlib-only).

## Components and data flow

```mermaid
flowchart LR
  you[You, CLI] --> cli[cloudgpu CLI, local]
  cli -->|HTTPS, LAMBDA_API_KEY| lambda[(Lambda Cloud API)]
  cli -->|ssh + rsync| inst[Instance: remote tool, python3]
  inst --> fs[(Persistent filesystem)]
  inst --> svc[App services as cloudgpu-app]
  svc --> fs
  timer[Root autoterminate timer, on instance] -->|own key copy| lambda
  fs -->|read only, through the cloudgpu-app group| dsync[Sync timer as cloudgpu-sync, on instance]
  dsync -->|rclone copy, bucket key as a systemd credential| bucket[(Your bucket)]
```

| Component | Where | Does |
|---|---|---|
| CLI | `src/cloudgpu/cli.py` | Click commands: `up`, `down`, `provision`, `install`, `recover`, `status`, `ls` (every config's state plus one `lambda_api.list_instances` read via `liveness.list_once`, no ssh; table in `display.show_ls`), `ssh`, `forward`, `autoterminate`, `pin show` / `pin upgrade <app>` (`local/pins.py`: print the app pins, or move one to upstream's head with `git ls-remote` only and rewrite that commit in `remote/pins.json`; `status` shows pinned vs installed), `capacity`, `lambda`, `setup` (one existing host: detect its filesystem, save it as the default host), `init` (scaffold a config or a profile) |
| Check runner | `src/cloudgpu/check/` (`session.py`, `runner.py`, `transcript.py`), `check` in `src/cloudgpu/cli.py` (registration only), `sessions/*.toml` | `cloudgpu check <session.toml>`: parses a TOML session (steps `local`, `remote`, `manual`, `wait` (sleeps on an injectable `runner.Clock`, runs nothing), `poll` (repeats a local or remote step every N until `poll.until` holds, fails at `within` with the last output), `interrupt` (an allowlisted local step sent SIGINT after N seconds), `probe` (stdlib HTTP GET to 127.0.0.1 through `cloudgpu forward -p <port> --local-port <free>` started in its own process group and always killed with it); `want` exit/output/absent/file_absent (remote paths, checked by a second transport call), or `timed_out = true` alone (local/remote steps only: passes only if the runner ended the step at its timeout, within `runner.TIMEOUT_OVERRUN_LIMIT` (60 s) of it, by real time; fails if it finished on its own); `{instance_id}`, `{host}`, `{persistent_dir}` filled per step from the config's state file, keeping the last known value, regex-escaped inside `want`; timeout; stop_on_fail) and refuses, before anything runs, a local step off the allowlist (`session.ALLOWED_LOCAL`; never `down`, `setup`, `init`, `lambda launch/terminate/create-filesystem/delete-filesystem`) or one whose `-C` names another config. Local steps run the real CLI as a subprocess from an argv list (never a shell) with `-C <session config>` added; remote steps go through `ssh.ssh_run` as `bash -c` with `set +H; set -o pipefail` and `[vars]` exported. Teardown (`down -C <config> -y --skip-sync [--delete-filesystem]`, then `liveness.read_instance`/`find_mounting` to confirm) runs in a `finally`, with SIGINT ignored while it runs; a failed teardown exits 3 naming what may still bill. Writes `check-runs/<name>-<UTC>/` (gitignored) or `--out`: `transcripts/<nn>-<id>.txt`, `teardown.txt` and `verdict.json`, with values of LAMBDA_API_KEY and any env/var name ending KEY, TOKEN or SECRET redacted. `--dry-run` checks against the click tree and `bash -n` and launches nothing. Tests only: CLOUDGPU_TEST_CHECK_TRANSPORT=local-bash runs remote steps in local bash in a sandbox dir; CLOUDGPU_TEST_CHECK_RAISE_AFTER makes the runner raise after a step |
| Lambda client | `src/cloudgpu/local/lambda_api.py` | stdlib urllib; key from LAMBDA_API_KEY; test-only loopback override |
| Launch and liveness | `src/cloudgpu/local/orchestration.py`, `src/cloudgpu/local/liveness.py` | Poll capacity in the filesystem's region, classify launch outcomes, gone/alive/unknown |
| Configs and profiles | `src/cloudgpu/local/configs.py`, `src/cloudgpu/local/profiles.py` | configs/<name>.toml (hardware, owns the instance, and may list `profiles` that every `up` provisions, before any `-P` ones) and profiles/<name>/ folders |
| Transport | `src/cloudgpu/local/ssh.py`, `src/cloudgpu/local/sync.py` | ssh via subprocess; rsync the remote tool and write the instance marker. Every ssh cloudgpu starts (`ssh_run`, `ssh_interactive`, sync.py's own ssh and the ssh under its rsync via `-e`, `rsync_remote_shell`) uses the one `ssh.SSH_OPTIONS`: `BatchMode=yes` (never prompts), `ConnectTimeout=10`, `StrictHostKeyChecking=accept-new`, `ServerAliveInterval=15` + `ServerAliveCountMax=4` (a dead or wedged connection ends with exit 255 in about a minute); no `IdentitiesOnly`/`-i`, so the person's own ssh config and agent decide the key. `up`'s app install (`_install_missing`) turns ssh's 255 or its 60-minute timeout into one error naming the app; the app is recorded only by a finished installer, so the next `up` installs it again. The remote installers stamp each phase line (`utils.phase`: `>>> [HH:MM:SSZ +elapsed] ...`) |
| Capacity log | `src/cloudgpu/local/capacity.py` | One JSONL sample per run, for the v2 failover go/no-go |
| App registry | `src/cloudgpu/remote/apps/registry.py`, `src/cloudgpu/local/apps.py` | The one list of apps (8.4): per app its installer, ports, service-or-not, files `init` vendors, default sync paths, the pins its install record and venv lock answer for, and its activity reader. `local/apps.py` `APPS`/`AVAILABLE_APPS`, `remote/__main__.py` `APP_INSTALLERS`, `local/pins.py` `RECORD_COMMITS` and `remote/locks.py` `LOCK_APPS` are read-only views (`remote/apps/__init__.py` `View`/`Names`) rebuilt from it on every read. The guard can't import it (its /etc copy is standalone), so `autoterminate.arm` writes the app readers into its config (`activity`) and `read_activity` reads them from there |
| Remote entry | `src/cloudgpu/remote/__main__.py` | Runs on the instance over ssh; dispatches to installers |
| Installers | `src/cloudgpu/remote/installer.py`, `src/cloudgpu/remote/apps/` | `AppInstaller` per app (ComfyUI, AI Toolkit). An app directory holding only the names a restore from the bucket creates (its sync paths) is not an install (`needs_clone`); `clone_repo` then clones beside it and moves the checkout in, keeping every file already there. ComfyUI, ComfyUI-Manager and ai-toolkit install at the commit pinned in `src/cloudgpu/remote/pins.json` (`remote/pins.py`; it travels with remote/): install and recover never `git pull`; as `cloudgpu-app`, after `trust_repo_as_app`, they fetch the pinned commit from the pinned repo only if the checkout lacks it and `git checkout --detach` it (`checkout_pin_as_app` in `remote/utils.py`, not forced, so restored files stay). A pin upstream doesn't have fails the install naming app, repo and commit. The app record keeps the installed `commit` (and ComfyUI's `manager_commit`) |
| Instance guard | `src/cloudgpu/remote/instance.py` | Installers refuse to run without the root-owned marker |
| Records | `src/cloudgpu/remote/state.py`, `src/cloudgpu/remote/recovery.py` | state.json on the filesystem: installed apps, re-provision marks, and the record of a finished restore from the bucket (`get_restore`, `needs_restore`) |
| Services | `src/cloudgpu/remote/service.py` | systemd units, sandboxed, run as `cloudgpu-app` |
| Run-as-app helper | `src/cloudgpu/remote/run_as_app.py` | Provisioning steps run as `cloudgpu-app` with only named env vars |
| Auto-terminate | `src/cloudgpu/remote/autoterminate.py` | Root-only timer that terminates the instance past its deadline (the hard ceiling, always applied) or, with `idle_terminate_minutes`, after a reading of idle with no active reading for that long, after one final bucket sync limited to 10 minutes when sync is installed; each run reads and logs activity (GPU via nvidia-smi, ComfyUI /queue, running ai-toolkit jobs from its SQLite db opened read-only: active / idle / unknown) and keeps when it was last active; unknown never counts as idle |
| Sync runner | `src/cloudgpu/remote/datasync.py` | Standalone: one run uploads the declared paths with `rclone copy` (never deletes, never follows symlinks) and records the last good run. Run by the timer that `up` sets up. Its `restore` entry is the other direction, once per filesystem: `rclone copy --ignore-existing` down per path first one `rclone lsf --max-depth 1 <name>:<bucket>`, and any failure of it (wrong key, missing bucket, no network) fails the restore as "the remote could not be reached" before anything is copied or recorded; then the copies (never replaces or deletes a local file, nothing through a symlink; a path missing from the bucket, rclone exit 3, is nothing to restore; after a copy that exits 0, one `rclone lsf --files-only --recursive` of that path counts it as restored only if it lists a file, otherwise as nothing in the bucket, since B2 and S3 copy an empty prefix with exit 0; a failed listing, or any other failure, fails the path), then a record (remote, UTC time) in state.json; with a record for the same remote it downloads nothing. With `--no-record` (the restricted run) it neither reads nor writes state.json |
| Sync setup | `src/cloudgpu/remote/datasync_setup.py` | Remote command `datasync setup/start/restore/final/remove`: creates the `cloudgpu-sync` user, moves the transferred bucket key to a root-only file, installs a pinned, checksum-verified rclone (fetched with cloudgpu's own User-Agent, since downloads.rclone.org refuses Python's default), a root-owned copy of the runner, its spec, and a oneshot service and timer; `start` enables the timer; `remove` takes timer, units, key, spec and runner away. Every `up` calls setup, start or remove (below). `restore` (called by every `up` with `[sync]`, between setup and start) restores a filesystem with no restore record: stops the timer and any upload in progress if running, creates missing declared directories as the provisioning user, runs the runner's `restore --no-record` in a one-off `systemd-run` unit as `cloudgpu-sync` with the upload's restrictions plus write access to the declared directories only, gives what arrived the `cloudgpu-app` group, group write and setgid, writes the restore record itself, and starts the timer again only if it had been running and the restore succeeded and was recorded; after any failed restore the timer and its service are left stopped, even if they had been running (setup may already point them at a remote this filesystem was never restored from), and the error says whether the timer was stopped or was already off. `final` (called by `down` with `[sync]`, after its confirmation and before terminate; a failure stops `down` unless the person answers yes, and with `-y` only `--skip-sync` goes on) is the last upload before termination: fails in a sentence if spec, service unit or timer unit is missing; stops the timer; polls `systemctl show --property=ActiveState` until a run in progress has ended; then one blocking `systemctl start` of the service, a success only if that exits 0, the unit's `Result` is `success` and the last-success time is at or after the start; after any failure it starts the timer again and names the last successful sync time; after a success the timer stays stopped. `sync_status` (read by the remote `status`, so by `cloudgpu status`) reports, only when spec and timer unit are both there, the remote, the interval from the installed timer, whether the timer is active (`sudo systemctl is-active`) and the last-success time (`sudo cat`) with its age on the instance's clock; with no sync installed it runs nothing and `status` prints nothing about sync, even when `remove` left a last-success file. `cloudgpu status` warns when the last success is older than three intervals or 15 minutes, whichever is longer, when the timer is not active, or when there has been no success yet; it starts, stops and restarts nothing |
| Sync on `up` | `src/cloudgpu/cli.py` (`_plan_sync`, `_install_sync`, `_restore_from_bucket`, `_start_sync_timer`, `_remove_sync`), `src/cloudgpu/local/profiles.py` (`rclone_remote_section`) | With `[sync]` in the config: before any launch or ssh, checks ~/.config/cloudgpu/rclone.conf has the remote's section and works out the paths (`apps.sync_paths` for this `up`'s profiles plus the ones the state file records); then, inside the "arm the cap" step of every `up`, sends that one section and the path list as files, runs remote `datasync setup`, then `datasync restore` (the instance restores only a filesystem with no restore record for this remote; `up` says where from and shows what the instance said, including "already restored"), then `datasync start`. The restore is after the cap is armed and before the timer and before recovery, installs or restarts start any service. Without `[sync]`: runs `datasync remove`, and nothing about restore. A failure of any of these, a failed restore included, stops `up` before the slow steps, with the instance still tracked and the billing reminder |
| Package locks | `src/cloudgpu/remote/locks.py`, `src/cloudgpu/remote/locks/<arch>/<app>.txt`, `src/cloudgpu/local/locks.py` | Per-architecture `pip freeze` locks for the `comfyui` and `ai-toolkit` venvs (4.3), headed with the app pins they were made for. A fresh venv or `_rebuild_venv` picks (`find_lock`/`choose_lock`) the repo lock if its pins match `pins.json`, else the lock recorded on the filesystem if they match, else none; a lock for other pins is never installed (warned as stale). Locked: `pip install --no-deps -r <lock> --extra-index-url <torch index>` as `ubuntu` into the sealed venv (4.4), then the CUDA check; unlocked: as before, then `pip freeze` (as `cloudgpu-app`) written by the installer as the recorded lock. Existing venvs are never touched. `cloudgpu lock show` reads the repo locks only; `cloudgpu lock pull <config> <app>` reads the recorded lock over ssh (remote `lock-read`) and writes only that one repo lock, refusing another arch or other pins. `node_constraints` turns the ComfyUI lock in effect into a pip constraint file for custom nodes' requirements (name==version lines only), 0644 in the temp dir, deleted after pip |
| Profile templates | `src/cloudgpu/templates/comfyui/` | provision.py and comfylib.py, vendored into profiles. `comfylib.custom_node(url, rev=...)` installs a node at the profile's revision: a full clone (`--no-checkout`, since a `--depth 1` clone can't reach an arbitrary commit) then `git checkout --detach <rev>`; an existing checkout already at the rev is left alone with no git run, otherwise it is trusted (`safe.directory`), fetched (`--unshallow` if an older shallow clone) and checked out. Never `git pull`. With no rev the first install clones the default head (`--depth 1`) and later runs leave the checkout where it is, printing that it is unpinned and the commit to pin. Every git and pip step runs as `cloudgpu-app` through `run_as_app.py`. Profiles keep the copy vendored when they were made; older copies have no `rev=` and still pull |

## Where state lives

| State | Where | Survives a terminated instance? | Backed up? |
|---|---|---|---|
| Tracked instance (id, host, and the provisioned profiles: a name for one under profiles/, else its resolved path; one that won't load is named in a warning by `up`, `forward` and `status`) | configs/<name>.state.json beside the config (`src/cloudgpu/local/configs.py`), plus a configs/<name>.up.lock flock | yes (local) | no; gitignored |
| Bucket key (rclone config; you write it once, a section per remote) | ~/.config/cloudgpu/rclone.conf (`profiles.rclone_config_file`); needed by `up` only when the config has `[sync]`, never by `down` or `status` | yes (local) | no; nothing checks its mode |
| Manual-flow host | ~/.config/cloudgpu/config.json (`src/cloudgpu/local/config.py`) | yes (local) | no |
| Capacity samples | ~/.local/state/cloudgpu/capacity.jsonl, append-only | yes (local) | no |
| App records, re-provision marks, restore record | cloudgpu/state.json on the persistent filesystem | yes | no |
| Guard log: one line per billing-guard termination (when, instance, final sync outcome) | cloudgpu/guard.log on the persistent filesystem, appended by the root guard (no symlink followed, regular files only) | yes | no |
| Remote tool, launch scripts, apps, venvs, models | cloudgpu/remote, cloudgpu/bin, apps/, venvs/<arch>/<app> (arch `arm64` or `x64`, `src/cloudgpu/remote/arch.py`) on the filesystem | yes | only the declared sync paths, and only with `[sync]` in the config: the timer uploads them to your bucket (`src/cloudgpu/remote/datasync.py`; by default ComfyUI's output, input and user, and AI Toolkit's datasets and output). The rest, models and venvs included, is not |
| Package locks recorded after an unlocked install | cloudgpu/locks/<arch>/<app>.txt on the filesystem, written by the installer as `ubuntu` (0644 in 0755 dirs; `cloudgpu-app` reads, never writes) | yes | no; the reviewed copy is the repo's `src/cloudgpu/remote/locks/<arch>/<app>.txt`, brought there by `cloudgpu lock pull` |
| Instance marker, autoterminate config with key, final-sync attempt (and rule) for the current arming, idle clock | /var/lib/cloudgpu/instance, /etc/cloudgpu/ (autoterminate.json, autoterminate-final.json, autoterminate-idle.json; instance disk) | no | no |
| Bucket key (rclone config), sync spec, runner copy | /etc/cloudgpu/rclone.conf (root, 600), /etc/cloudgpu/datasync.json, /etc/cloudgpu/datasync.py (instance disk) | no | no; the key's original is ~/.config/cloudgpu/rclone.conf on your machine, and `up` sends the remote's section again each time |
| Pinned rclone | /usr/local/lib/cloudgpu/rclone-v<version>/rclone (root-owned, instance disk) | no | no; downloaded again and checked against the pinned SHA-256 |
| Time of the last complete sync | /var/lib/cloudgpu-sync/last-success (instance disk; directory owned by `cloudgpu-sync`, mode 750, so reading it over ssh needs sudo) | no | no |

There are no migrations. The local state file is written atomically (a temporary file beside
it, synced, then renamed over it). One that exists but can't be read, or isn't a JSON object, is
never read as "no instance": every command that reads it stops and names the file. The README's layout shows .cloudgpu/ on the filesystem; the code uses cloudgpu/.

## Trust boundaries

| Actor | Gets in by | Can | Can't |
|---|---|---|---|
| You (local) | LAMBDA_API_KEY in your environment; your ssh keys | Launch, terminate, delete filesystems; everything below | — |
| `ubuntu` on the instance | ssh from the CLI | Run setup and provision scripts with every provisioning secret; passwordless sudo | — |
| App code, custom nodes (`cloudgpu-app`) | systemd service, or `src/cloudgpu/remote/run_as_app.py` | Write its own app dirs, its HOME and /tmp; read and run (not write) the sealed app venvs | Read the root-only Lambda key, see /home, write the OS, get tokens it wasn't named |
| Autoterminate timer (root) | systemd timer | Terminate this instance via the API | — |
| Sync run (`cloudgpu-sync`) | systemd timer; the bucket key handed to each run by systemd `LoadCredential=` (systemd 247 or newer) | Read what the `cloudgpu-app` group can read; upload to the bucket; write /var/lib/cloudgpu-sync | Write anything on the persistent filesystem or the OS, use sudo, log in. `cloudgpu-app` can't read the key or /var/lib/cloudgpu-sync, or change rclone, the runner or its spec (all root-owned on the instance disk) |
| Tests | CLOUDGPU_TEST_LAMBDA_API_BASE (and CLOUDGPU_TEST_CHECK_TRANSPORT for `check`) | Point the client at a fake | Point it anywhere but a loopback IP |

Secrets on disk: provisioning tokens in ~/.config/cloudgpu/secrets.env (the README asks for mode
600; nothing checks it). It is copied to the instance as content, sourced, and deleted before
the provision entry point runs; profile rsyncs exclude it. The Lambda key goes to the instance
only for autoterminate, as content, into a root-only 600 file under /etc/cloudgpu. The bucket key
(an rclone config) is installed the same way at /etc/cloudgpu/rclone.conf by `datasync setup`,
which never opens it and deletes the transferred copy whether or not the install worked; a sync
run, which is not root, gets a per-run copy from systemd and never the file itself. The restore
run gets the key the same way, runs as the same user, and can write only the declared paths. On your
machine the bucket key lives in ~/.config/cloudgpu/rclone.conf, apart from secrets.env (which is
exported whole to provision scripts). `up` reads it with a plain ini parser (rclone is never run
locally), never prints a value or a parser error from it, and sends only the section named by
`[sync] remote`, as file content from a mode-600 file in a private temp dir that is removed
whatever happens; other remotes in the file stay behind.

## Invariants

| # | Invariant | Enforced by |
|---|---|---|
| I1 | A launch in doubt (502, dropped reply, timeout) ends with exactly one tracked instance | `tests/test_launch_in_doubt.py`: "test_502_on_launch_ends_with_exactly_one_tracked_instance" |
| I2 | The instance id is saved before the first boot poll | `tests/test_launch_tracking.py`: "test_state_holds_the_id_and_profiles_before_the_first_boot_poll" |
| I3 | Two concurrent `up`s on one config send one launch | `tests/test_launch_in_doubt.py`: "test_two_concurrent_ups_send_one_launch_and_one_refuses" |
| I4 | An unclear liveness read makes `up` stop with state unchanged | `tests/test_instance_liveness.py`: "test_up_stops_unchanged_when_the_tracked_read_is_unclear" |
| I5 | Installers refuse to run off a cloudgpu instance | `tests/test_instance_guard.py`: "test_refuses_without_marker_and_runs_nothing" |
| I6 | A failed reinstall of a recorded app stays recorded; a failed provision keeps the mark | `tests/test_records_marks_0_13.py`: "test_failed_reinstall_of_a_recorded_app_is_installed_again_by_the_next_recover", "test_failed_provision_keeps_the_mark" |
| I7 | Every app service runs sandboxed as `cloudgpu-app` | `tests/test_service.py`: "TestSandboxedAppUnit::test_comfyui_runs_as_unprivileged_user", "TestSandboxedAppUnit::test_every_installed_app_gets_the_sandbox" |
| I8 | A provisioning step gets only the tokens it names | `tests/test_provision_as_app.py`: "TestHelper::test_unnamed_token_does_not_reach_step" |
| I9 | secrets.env is gone from the instance before the provision entry point runs | `tests/test_cli_provision.py`: "test_secrets_file_deleted_before_provision_entry_runs" |
| I10 | The Lambda key goes to the instance as content, never on a command line | `tests/test_cli_autoterminate.py`: "test_arm_transfers_key_as_content_and_runs_remote" |
| I11 | The API override accepts loopback only, refused before any request | `tests/test_lambda_api_override.py`: "test_non_loopback_override_is_refused_before_any_request" |
| I12 | A failed capacity sample records nothing | `tests/test_capacity.py`: "test_api_error_exits_nonzero_and_leaves_the_file_unchanged" |
| I13 | Remote code is stdlib-only | **unenforced:** module docstrings say so; no import check (candidate) |
| I14 | A failed or interrupted save of the local state file leaves the previous file as it was, and no temporary file | `tests/test_state_file_2_2.py`: "TestSaveState::test_a_write_that_fails_partway_keeps_the_old_file", "TestSaveState::test_a_failed_replace_keeps_the_old_file" |
| I15 | No test reaches the real Lambda API | **unenforced:** tests monkeypatch or use the fake; nothing fails a test that would go to cloud.lambda.ai |
| I16 | secrets.env is mode 600 | **unenforced:** asked for in the README; the code never checks or sets it locally |
| I17 | (4.4) App venvs are sealed: owned by `ubuntu`, nothing in them writable by `cloudgpu-app`, marked by an ubuntu-owned `.cloudgpu-sealed` that only counts with those modes; a venv not sealed (an earlier version's shared one, a 4.1-migrated one) is rebuilt, not chmod'ed. Every pip install into a venv runs as `ubuntu` (`utils.pip_install`), only in a sealed venv and only from files only `ubuntu` can write (a package lock, or a `frozen.write_frozen` list), never a path under `apps/`, a VCS/local reference or `-e` — except (4.4-vcs, gate 027) an app's own requirement from git over https at an exact 40-hex commit of a repository its installer allowlists in code (AI Toolkit: `github.com/huggingface/diffusers`), frozen to `name @ git+https://<repo>.git@<commit>`; custom nodes never get an allowlist; requirements with no lock and custom nodes' requirements are resolved as `cloudgpu-app` (`--dry-run --report`) and installed frozen with `--no-deps`. Venv checks and `pip freeze` run as `cloudgpu-app`. The seal includes a pip guard in each site-packages (`_cloudgpu_pip_guard.py` + `cloudgpu-pip-guard.pth`, `ubuntu`-owned 0644, from `remote/pip_guard.py`; a venv sealed without it isn't sealed, so it is rebuilt): `pip install` (not `--dry-run`) by a user who can't write site-packages, `--user`/`--target`/`--prefix` included, exits 1 with the provisioning message before pip writes anything, so ComfyUI-Manager's runtime installs fail clearly; services run with `PYTHONNOUSERSITE=1`. Limit: a node Manager cloned stays in `custom_nodes` when its requirements are refused, and nodes with no new requirements still install through Manager (`security_level=strong` deliberately not used: it also blocks model installs and doesn't name provisioning). Known gap: the *names* in a frozen list come from a `cloudgpu-app`-writable requirements file, so a package it names can carry a `.pth` (or replace pip) that runs as `ubuntu` on the next install (chosen at gate 4.4-package-choice) | `tests/test_seal_venv_4_4.py`, `tests/test_manager_refusal_4_4.py`, `tests/test_frozen_vcs_4_4.py` |
| I18 | A config's listed profile that can't be loaded stops `up` before the lock, any Lambda call or any state write | `tests/test_config_profiles_2_1.py`: "test_a_missing_config_profile_stops_up_before_anything_happens" |
| I19 | A local state file that can't be used stops every command that reads it, before any Lambda call, with the file unchanged | `tests/test_state_file_2_2.py`: "test_a_corrupt_state_file_stops_the_command" |
| I20 | `up` reports success and exits 0 only if every service app on the machine (recorded apps plus this `up`'s) is running as systemd on the instance reports it, after a settle when `up` restarted them; a check that can't be made is a failure, and a failed verify changes nothing | `tests/test_up_verify_2_3.py`: "test_up_fails_when_a_service_is_not_running_after_the_restart", "test_up_fails_in_a_sentence_when_the_check_cannot_be_made" |
| I21 | Only the config's own remote section of rclone.conf goes to the instance, as file content; the bucket key is in no ssh or rsync command line, no ssh environment and no output | `tests/test_datasync_up_3_2.py`: "test_only_the_remotes_section_travels_and_the_key_is_in_no_command" |
| I22 | With `[sync]` and no usable key section, `up` stops before any Lambda call or ssh; a failed sync setup, restore, start or removal fails `up` with the instance still tracked, and after a failed restore `up` runs nothing more on the instance | `tests/test_datasync_up_3_2.py`: "test_up_with_sync_stops_before_any_launch_or_ssh_without_the_key", "test_a_failed_remote_sync_step_fails_up_in_a_sentence_and_keeps_the_instance" (setup, start, removal); `tests/test_up_restore_3_3.py`: "test_a_failed_restore_fails_up_in_a_sentence_and_starts_nothing" (restore) |
| I23 | A restore never replaces a file that is already on the filesystem: every restore copy is `rclone copy --ignore-existing` | `tests/test_datasync_restore_3_3.py`: "test_existing_local_file_is_left_byte_for_byte" (a fake rclone that honours the flag; no real rclone has run) |
| I24 | A filesystem with a restore record for the same remote is not restored again: nothing is copied, so a file deleted on the instance stays deleted | `tests/test_datasync_restore_3_3.py`: "test_second_run_makes_no_rclone_call_and_says_already_restored" (the runner); `tests/test_datasync_restore_setup_3_3.py`: "test_an_already_restored_filesystem_runs_nothing_and_says_when" (the `datasync restore` command that `up` calls) |
| I25 | `up` calls the restore after the cap is armed, and before the sync timer and before recovery, installs or restarts start any service | `tests/test_up_restore_3_3.py`: "test_restore_runs_after_install_and_cap_before_timer_and_any_service" |
| I26 | A passed auto-terminate deadline with an instance Lambda still shows alive and not terminating is reported on stderr by `up`, `autoterminate`, `down` and `status -C` (not `install`, `recover`, `ssh`, `forward` or `provision`, which also read the state), and fails `status`; the check only reports, and makes no Lambda call unless the saved deadline has passed | `tests/test_overdue_and_down_confirms.py`: "test_status_exits_1_and_names_the_overdue_instance", "test_other_commands_print_the_overdue_error_and_keep_their_exit_code", "test_a_future_deadline_makes_no_lambda_read" |
| I27 | `down` clears the local state only once the API shows the instance terminating, terminated or gone; a termination not confirmed within 60 seconds exits 1 with the state file unchanged and no filesystem step | `tests/test_overdue_and_down_confirms.py`: "test_down_keeps_the_state_when_the_termination_does_not_take", "test_down_gives_up_after_60_seconds_and_keeps_the_state", "test_down_delete_filesystem_stops_before_the_filesystem_when_unconfirmed" |
| I28 | Past its deadline the billing guard requests termination within 10 minutes of deciding to sync, whatever the final sync does (in progress, hung, failed), and syncs at most once per arming, an idle termination included | `tests/test_autoterminate_final_3_5.py`: "test_a_run_in_progress_past_the_limit_is_cut_off", "test_a_fresh_run_still_going_at_the_limit_is_cut_off", "test_a_retried_request_does_not_sync_again_until_rearmed"; `tests/test_autoterminate_idle_6_2.py`: "test_a_retried_request_after_an_idle_termination_does_not_sync_again" |
| I29 | After a failed restore the sync timer and its service are stopped, whether or not the timer was running before, and `up` says so; only a restore that succeeds and is recorded puts a running timer back | `tests/test_restore_fail_timer_off_3_11.py`: "test_a_running_timer_is_left_stopped_after_a_failed_restore", "test_a_timer_that_was_off_stays_off_after_a_failed_restore", "test_up_on_a_running_instance_says_the_timer_is_off_when_the_restore_fails" |
| I30 | Each architecture has its own app venvs (`venvs/<arch>/<app>`); a flat `venvs/<app>` is moved by a rename under the architecture its own binaries (ELF machine of its extension modules) name, or left and reported when they can't tell; moving between architectures rebuilds no venv that exists for the instance's | `tests/test_per_arch_venvs_4_1.py`: "test_b_flat_arm64_venv_moves_in_place_on_arm64_with_no_rebuild", "test_d_back_on_arm64_with_both_venvs_rebuilds_nothing", "test_g_an_undeterminable_flat_venv_is_reported_and_left" |
| I31 | A lock made for other pins, or for the other architecture, is never installed into a venv nor used as a custom node's constraint | `tests/test_package_locks_4_3.py` (criteria c, d), `tests/test_node_locks_4_3.py`: "test_stale_lock_is_never_a_constraint_and_says_so", "test_other_arch_lock_is_never_a_constraint" |
| I32 | `cloudgpu check` always tears down (step failure, stop_on_fail, Ctrl-C, runner crash), and exits non-zero naming what may still bill when the teardown can't be confirmed | `tests/test_check_runner.py`: "test_teardown_runs_after_a_failed_step", "test_teardown_runs_when_stop_on_fail_stops_the_run", "test_teardown_runs_on_sigint_mid_step", "test_teardown_runs_when_the_runner_raises", "test_failed_teardown_exits_nonzero_naming_what_may_still_bill" |
| I33 | A session's local step (including a `poll`'s or `interrupt`'s) off the allowlist, or naming another config, is refused at parse time before any Lambda call; no check transcript or verdict holds a secret's value | `tests/test_check_runner.py`: "test_local_step_outside_the_allowlist_is_refused_before_anything_launches", "test_local_step_naming_another_config_is_refused", "test_interrupt_steps_are_held_to_the_allowlist", "test_malformed_m2_steps_are_refused", "test_transcripts_never_contain_the_key_value" |
| I34 | The billing guard terminates for idleness only on an idle reading with no active reading for `idle_terminate_minutes` (counted from the latest arming); an unknown reading, or a missing or unreadable idle clock, never terminates for idleness, and the deadline terminates whatever activity reads; `idle_terminate_minutes` without `auto_terminate_hours` fails config load | `tests/test_autoterminate_idle_6_2.py`: "test_idle_past_the_window_terminates_after_the_final_sync", "test_an_active_reading_restarts_the_window", "test_constant_activity_still_terminates_at_the_ceiling", "test_constant_unknown_waits_for_the_ceiling_and_terminates_at_it", "test_a_missing_or_bad_idle_state_never_terminates_for_idleness", "test_config_rejects_an_idle_window_without_a_ceiling" |
| I35 | A config written by `cloudgpu init --config` loads with `auto_terminate_hours` = `configs.DEFAULT_AUTO_TERMINATE_HOURS` (> 0) and no idle window; a config that omits the key loads with 0 | `tests/test_default_cap_6_3.py`: "test_scaffolded_config_loads_with_the_default_cap_and_no_idle", "test_config_without_the_key_still_loads_with_no_cap", "test_scaffolded_config_arms_the_guard_with_the_cap" |

## Decisions

The plan record is `plans/v2.md` (phases, build items, decisions needed); it isn't repeated here.

- 2026-05-24 · A profile is a folder; hardware configs separate from profiles · one machine, many provisioning sets · ff6fbbf
- early · ssh/rsync via subprocess, stdlib-only remote, JSON state, stdlib urllib for Lambda · zero extra deps on either side · `README.md` "Design Decisions"
- 2026-10-24 · App services run as unprivileged, sandboxed `cloudgpu-app` (R3) · keep third-party nodes away from the Lambda key · 89ed274, e3bba60
- 2026-11-06 · v2 plan: incremental, disposable machines plus persistent storage stay · capacity waits · aad3aa8
- 2026-11-07 · Fake Lambda and loopback-only API override · run real `up` with no GPU or money · 8ecfb0f
- 2026-11-08 · Classify launch outcomes, look before relaunching, per-config up lock (R7) · never a second billed instance · 8d7d2bd
- 2026-11-08 · Installers need the instance marker (0.11); records and marks stay true (0.13) · d805b15, 0797120
- 2026-11-26 · `down` syncs to the bucket last; a failed sync asks, `-y` goes on only with `--skip-sync`; `status` warns on a stale sync (3.4) · lose no work on a planned stop · `plans/v2.md` Phase 3; 71abe20, 5815cd1, f0b072a
- 2026-11-26 · The billing guard syncs once per deadline, cut off after 10 minutes (3.5) · stopping the bill wins over the last sync · `plans/v2.md` Phase 3; 3c7d65e
- 2026-11-27 · A profile given by path is recorded by its resolved path; one that won't load is a warning, never a silent skip (3.6) · a later `up` keeps it · `plans/v2.md` Phase 3; fac745a
- 2026-12-01 · The rclone download sends cloudgpu's User-Agent (3.7) · downloads.rclone.org answers Python's default with 403 · 80ce085 (not in `plans/v2.md`)
- 2026-12-03 · Per-architecture venvs `venvs/<arch>/<app>`, flat venvs migrated in place by the ELF machine of their own binaries, never guessed (4.1) · GH200 and A100 share a filesystem without rebuilding each other's venvs · `plans/v2.md` Phase 4
- 2026-12-04 · Per-architecture package locks in the repo (reviewed) and recorded on the filesystem (written by `ubuntu`, read-only to `cloudgpu-app`); a lock for other pins is never installed; locks move forward only by `cloudgpu lock pull`; custom nodes' requirements install under the lock as a pip constraint (4.3) · two fresh installs from the same pins get the same packages · `plans/v2.md` Phase 4; 3eaaca1, 4e4ac3e
- 2026-12-06 · One app registry, `remote/apps/registry.py`; every other app list is a view of it, and the guard gets the app readers through its config (8.4) · an app is added in one place · `plans/v2.md` Phase 8

## Family

Not a Bun-family app; the family design in ~/workspace/architect/FAMILY.md doesn't apply.

## How to verify a change

Rung 2 on the verifiability ladder (~/workspace/architect/VISION.md), for the local half only:
`tests/fake_lambda` starts a fake Lambda API on an ephemeral loopback port, in a temp directory,
with `ssh`/`rsync` shims, and drives the real `cloudgpu up` in a subprocess. The one-command
scripted run below drives `up` and then `down`, and reports that the fake has no live instance
left. The fake can also accept a terminate and keep the instance (`terminate_takes=False`), which
is how I27 is tested. The ssh shim parses ssh's options properly (it used to skip two words at a time and lose the host after `-L spec -N`) and serves each `-L lport:localhost:rport` as a forward to this machine's rport, so `forward` and the check runner's `probe` run against a local HTTP server. `tests/test_check_runner.py::test_phase3_v6_runs_against_the_fake` runs the real `sessions/phase3-v6.toml` this way, in-process on a fake clock, with test-only stand-ins for `sudo`/`systemctl`/`journalctl`/`ls` first on PATH (the `sudo` stub runs nothing that names a path outside the sandbox). Nothing runs the remote half against a real instance,
and there's no evidence script (rung 3).

```bash
uv run --frozen --extra dev pytest                     # whole suite, about 7 minutes (7:08 on 2026-12-01: 1235 passed, 1 skipped)
uv run --frozen --extra dev python -m tests.fake_lambda   # one scripted `up`, then `down`, against the fake
```

## Unverified

- Per-architecture venvs (4.1) on real instances: that `up` on a GH200 with the old flat venvs
  moves them with no venv or torch step and the apps start; that `up` on an A100 then builds x64
  venvs and leaves the arm64 ones; that back on a GH200 nothing is rebuilt; that a real torch venv's
  extension modules tell its architecture. Tested only with fixture ELF headers in a temp dir.
- Package locks (4.3) on real instances: that a GH200 fresh install records an arm64 lock and an
  A100 an x64 one; that a venv rebuilt from a lock gives identical `pip freeze`; that `cloudgpu-app`
  can read both lock locations; that locked torch installs from the CUDA index; that `lock pull`
  works over real ssh; that real pip accepts the filtered constraint file and a node's requirements
  install under it. Tested with pip and sudo faked, in temp dirs.
- Sealed venvs (4.4) on real instances: that `sudo -u cloudgpu-app touch <venv>/lib/python3*/site-packages/x.pth`
  is refused on both venvs; that a fresh venv's upgraded pip has `install --dry-run --report`;
  that a ComfyUI-Manager install of a node with requirements shows the pip guard's message in the
  service log, under Ubuntu's Python (guard tested with real pip in a macOS temp venv);
  that the profiles' custom nodes install through the frozen path and load. Tested with run/sudo
  stubbed and real modes in a temp dir.
- Everything on a real instance: systemd sandbox behaviour, `sudo`, the marker, ComfyUI and AI
  Toolkit installs, the autoterminate timer firing (tests use fakes and recorded commands).
- Sync and restore on a real instance: that systemd there has `LoadCredential=` (247 or newer),
  that `cloudgpu-sync` can read the synced dirs and `cloudgpu-app` can't read the key, that the
  pinned rclone downloads and runs, that the timer fires, and that a real rclone restores without
  replacing a file (I23 to I25 are proven against a fake rclone and an ssh shim). `up`'s calls are
  tested only against ssh shims: no real `datasync setup` or restore has ever run.
- The overdue report and `down`'s confirmation (I26, I27) on a real instance: no real cap has
  failed with a rotated key, and no real Lambda termination has been seen not to take; that Lambda
  ever answers 200 to a terminate that doesn't happen is the fake's ASSUMPTION. The on-instance
  timer is unchanged: when its call fails it still only logs there and retries. The overdue report
  is only seen when you run a command for that config; nothing notifies you otherwise.
- `datasync final` on real systemd: that a oneshot run in progress shows `ActiveState` "activating",
  that `systemctl start` of it blocks until the run ends and exits non-zero when it failed, and
  that `Result` reads `success` after a good run. Written from memory, tested against a recorder.
- `down`'s final sync against a real instance: that a file written just before `down` is in the
  bucket afterwards, how long a final sync with nothing new takes (added to every `down` with
  `[sync]`), and that after a refused `down` the timer is active again (the instance restarts it
  when it reports a failure; after Ctrl-C or ssh's own 12 h 20 min limit nothing restarts it until
  the next `up`). Tested only with ssh and Lambda monkeypatched (`tests/test_down_final_sync_3_4.py`).
- `status`'s sync lines on a real instance: that the time shown matches `sudo cat
  /var/lib/cloudgpu-sync/last-success`, that `sudo systemctl is-active --quiet` on the timer answers 0 when
  it runs and non-zero after `systemctl stop`, and that the warning appears past the threshold. Tested only
  with ssh and sudo faked in process (`tests/test_status_sync_3_4.py`).
- Lambda's real API shapes where the fake marks an ASSUMPTION (`tests/fake_lambda/__init__.py`).
- The user's machine: whether secrets.env and rclone.conf exist and their modes, which configs and profiles exist.
- That the persistent filesystem survives termination as Lambda documents (not testable here).
- `workflows/` (cloudgpu-build loop scripts) was not read beyond its file names.
