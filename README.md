<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark-488.png">
    <img src="assets/logo-488.png" alt="CloudGPU" width="360">
  </picture>
</p>

Declaratively manage GPU machines on Lambda Cloud. Describe the machine you want in a config — GPU preference order and a persistent filesystem — and what to install on it in profiles, and `cloudgpu up` finds capacity, launches it, sets it up, and installs (or recovers) your apps. Because data lives on the persistent filesystem, a terminated instance is routine: re-run `cloudgpu up` and everything comes back on a fresh GPU. With a `[sync]` table, your outputs and datasets are also copied to your own bucket (Backblaze B2 or any rclone remote), so they outlive the filesystem too.

## Install

```bash
uv tool install -e .
```

This makes `cloudgpu` available globally. Requires Python 3.10+ locally. No dependencies needed on the instance (remote scripts use stdlib only).

## Quick Start

The machine is a **config** (`configs/<name>.toml`: hardware) and what goes on it is one or more
**profiles** (`profiles/<name>/`: a folder with a `cloudgpu.toml`, and its provisioning). Run
`cloudgpu` from the directory that holds `configs/` and `profiles/` (names resolve under it; `-P`
also takes a path to a profile folder anywhere on disk).

```bash
# 0. Export your Lambda Cloud API key (create one at https://cloud.lambda.ai/api-keys)
export LAMBDA_API_KEY=secret_...

# 1. Scaffold a config (hardware) and a profile (what to install).
cloudgpu init --config my-box --ssh-key my-key --gpu gh200,a100   # configs/my-box.toml
cloudgpu init my-comfy --apps comfyui                             # profiles/my-comfy/

# 2. Bring it up: poll for a GH200 (fallback A100), create the filesystem if needed,
#    launch, set up, install/recover comfyui, run the profile's provisioning.
#    Idempotent — re-run after a termination to recover onto a fresh instance.
cloudgpu up --config my-box --profile my-comfy

# 3. Reach the UI. ComfyUI runs as a service on the instance, so just open a tunnel:
cloudgpu forward -C my-box     # forwards the config's app ports (8188 for comfyui)
#   the tunnel reconnects by itself if it drops (laptop sleep, network change); Ctrl-C closes it
# then open http://localhost:8188

# 4. Add another profile to the running box later (or re-run provisioning):
cloudgpu provision -C my-box -P my-other-profile

# 5. Done for now? Terminate the instance (data is kept on the filesystem):
cloudgpu down -C my-box
#    ...or tear down everything including the filesystem and its data:
cloudgpu down -C my-box --delete-filesystem
```

A run is composed of a **config** (hardware — which machine to launch; `configs/<name>.toml`)
and zero or more **profiles** (provisioning — what to install; `profiles/<name>/`). `up`
requires `--config` and takes an optional comma-separated `--profile` list (none = a bare
instance). The config owns the instance; runtime state lives beside it in
`configs/<name>.state.json` (gitignored). Each config uses its own filesystem (a filesystem
backs one instance at a time), so different configs can run at once.

`cloudgpu` manages the persistent filesystem for you: on the first `up` it creates one
(named after the config, in whichever region first has GPU capacity) and reuses it on every
later `up`. Set `filesystem` in the config to name it yourself or reuse an existing one.

Apps can run as **systemd services** on the instance. ComfyUI does: it binds `127.0.0.1:8188`,
auto-starts on boot, and restarts on crash — no need to launch it by hand. `cloudgpu forward
-C <config>` opens a tunnel to each provisioned app's port; `cloudgpu status -C <config>` shows
whether services are active. Access a terminal with `cloudgpu ssh -C <config>`.

**`up` leaves a running app alone unless it has to restart it**, so running `up` again doesn't
stop a training job or an image being generated. It restarts an app when it isn't staying up, or
when something it was started from changed: its systemd unit, its launch script, the app's commit,
a package in its venv, or (ComfyUI) a custom node. It first says which app and why, e.g.
`Restarting comfyui: custom node X changed`. One app's profile never restarts another app. Updating
a custom node from ComfyUI-Manager counts as a change, so the next `up` restarts ComfyUI once.
`up` can't see other files a profile writes, such as a config file or a model: use `cloudgpu
provision`, which always restarts its profiles' apps.

App services (and so every ComfyUI custom node) run as the unprivileged `cloudgpu-app`
user — no login shell, no sudo — in a systemd sandbox: the OS is read-only, `/home` is
hidden, and only the app's own dirs on the persistent filesystem (plus its private HOME
in `/var/lib/cloudgpu-app` and `/tmp`) are writable. That keeps third-party code away
from the root-only Lambda key used by auto-terminate. Setup and provisioning still run
as `ubuntu`, which shares the app dirs through the `cloudgpu-app` group; existing
filesystems are migrated to that group automatically on install/recover, once per app dir
(a `.cloudgpu-app-shared` file at the top marks one done). App venvs are not shared: they are
sealed, owned by `ubuntu` and read-only to `cloudgpu-app` (a `.cloudgpu-sealed` file, owned by
`ubuntu` in a venv only `ubuntu` can write, marks one done); a venv an earlier version shared is
rebuilt on the next `up`. Packages go into a venv as `ubuntu`, only from the package lock or from
a `name==version` list `cloudgpu-app` resolved from a requirements file without installing
(so ComfyUI-Manager can't install packages at runtime). When it tries, it fails clearly: a pip
guard sealed into the venv (`_cloudgpu_pip_guard.py` + `cloudgpu-pip-guard.pth`) stops any
`pip install` by a user who can't write the venv, `--user`/`--target`/`--prefix` included, with
"cloudgpu: this venv is read-only to cloudgpu-app. Packages go in through provisioning: add
custom_node(...) to your profile and run `cloudgpu up`." (`--dry-run` and `pip freeze` still
work), and the services run with `PYTHONNOUSERSITE=1`, so nothing installed with `--user` is ever
imported. Known limit: Manager clones a node into `custom_nodes` before installing its
requirements and leaves it there when they're refused; a node with no new requirements still
installs through Manager (Manager's `security_level=strong` would block that too, and model
installs, without naming provisioning, so it isn't used). cloudgpu's own
checks of an app venv (`status`, install, recover) run its Python as `cloudgpu-app` too, never
as `ubuntu`. Before install or recovery has created that user, `status` shows the app as
`unverified` rather than running anything.

### Provisioning (extra setup, e.g. model downloads)

Apps that need extra setup drop a `provision.py` (and helpers like `comfylib.py`) into the
profile folder at `cloudgpu init` time. On every `up` (and on `cloudgpu provision`), the
**whole profile folder** is rsynced to the instance — into its own
`<persistent dir>/cloudgpu/provision/<profile>` dir on the filesystem, excluding `*.state.json`,
`secrets.env`, `.git`, `__pycache__` and `*.pyc` — and `provision.py` (run with `python3`; else
`provision.sh`, run with `bash`) runs from inside it. Use it to download models, install
custom nodes, etc. — make it **idempotent** (download a model only if missing; `comfylib`
does this for you) and write data **under the filesystem** so it persists across
terminations. A profile with no provision script just skips this step.

```
profiles/my-comfy/
├── cloudgpu.toml         # provisioning: apps + provision_timeout
├── provision.py          # entry point (or provision.sh); runs every `up`
└── comfylib.py           # reusable helpers, vendored by `init`
configs/my-box.toml       # hardware: gpu, ssh_key, filesystem, auto_terminate
configs/my-box.state.json # tool-written state (gitignored, never rsynced)
```

The entry point runs as `ubuntu` with `umask 002`, with that synced folder as CWD and these env
vars (plus `<persistent dir>/cloudgpu/bin` on `PATH`): `CLOUDGPU_PROVISION_DIR` (where the files
landed), `CLOUDGPU_PERSISTENT_DIR`, `CLOUDGPU_APPS_DIR` (`<persistent dir>/apps`),
`CLOUDGPU_VENVS_DIR` (`<persistent dir>/venvs`), `CLOUDGPU_BIN_DIR`, `CLOUDGPU_RUN_AS_APP`
(`<persistent dir>/cloudgpu/remote/run_as_app.py`). Venvs are
per architecture: `$CLOUDGPU_VENVS_DIR/<arch>/<app>`, where `<arch>` is `arm64` (GH200) or `x64`. Raise the
time budget with `provision_timeout = 7200` (seconds) in the profile's `cloudgpu.toml`.

The entry point runs as `ubuntu` with every secret from `secrets.env`, and `cloudgpu-app` can write
the app dirs (the venvs are read-only to it, but a package in them may have been named by a file it
wrote). So never run anything from those directly. Run it as `cloudgpu-app`, naming
the variables it needs; their values stay off the command line, and a named variable that isn't set
stops the step:

```python
subprocess.run([sys.executable, os.environ["CLOUDGPU_RUN_AS_APP"], "--pass", "HF_TOKEN", "--",
                f"{venvs}/{arch}/comfyui/bin/python3", "-c", code], check=True)
```

Example `provision.py` using `comfylib` — fetch SDXL and (optionally) a Civitai model:

```python
import comfylib as cl

# HuggingFace (public): SDXL base + fp16 VAE
cl.huggingface("stabilityai/stable-diffusion-xl-base-1.0",
               "sd_xl_base_1.0.safetensors", cl.checkpoints() / "sd_xl_base_1.0.safetensors")
cl.huggingface("madebyollin/sdxl-vae-fp16-fix",
               "sdxl_vae.safetensors", cl.vae() / "sdxl_vae.safetensors")

# Civitai (needs CIVITAI_TOKEN in secrets.env): version id from the model's download URL
# cl.civitai(128713, cl.checkpoints() / "dreamshaper_xl.safetensors")

# Custom nodes (optional), pinned to a commit:
# cl.custom_node("https://github.com/ltdrdata/ComfyUI-Impact-Pack", rev="<commit sha>")
```

Custom nodes are pinned by the profile: `custom_node(url, rev="<sha>")` (a commit, or a tag)
clones the node and checks out that revision on the first `up`, and on later runs moves the
checkout to it, fetching only when it isn't already there, and never pulls past it. To upgrade a
node, change its `rev`. A node with no `rev` is unpinned: the first install clones the default
branch head, and after that it stays where it is (it is never pulled) and provisioning prints
`custom node <name> is unpinned` with the commit to put in `rev=`. A profile vendored before
`rev=` existed keeps its own older `comfylib.py`, which still pulls its nodes; copy the current
template (`src/cloudgpu/templates/comfyui/comfylib.py`) over it to get pinning, keeping any
changes you made to it.

A node's `requirements.txt` installs into ComfyUI's venv with the ComfyUI package lock in effect
for the instance's architecture (see [Package locks](#package-locks)) as a pip constraint (`-c`),
so a node can't move a package the lock pins; a node whose requirements need other versions
fails provisioning, naming the lock. With no lock in effect (none yet, or one made for other
pins) the requirements install unconstrained, and provisioning says so. Older vendored copies of
`comfylib.py` don't do this; copy the current template over them to get it.

`comfylib` downloads idempotently/resumably, resolves ComfyUI's model dirs
(`checkpoints()`, `vae()`, `loras()`, ...), and passes auth tokens to `curl` via stdin so
they never hit the process list. (A plain `provision.sh` still works for non-ComfyUI or
shell-only setups.)

#### Secrets (API tokens, e.g. Civitai)

For downloads that need a private token, **do not put it in the script**. Add it to
`~/.config/cloudgpu/secrets.env` (mode 600, `KEY=VALUE` per line):

```bash
CIVITAI_TOKEN=your_token_here
```

On `up`, cloudgpu transfers this file to the instance (as content, never on a command
line), sources it into the provision environment, and removes it afterward — so the
script references `$CIVITAI_TOKEN` and never hardcodes the value. Use a header so the
token stays out of URLs and logs:

```bash
curl -fL -C - -H "Authorization: Bearer $CIVITAI_TOKEN" \
  -o "$dest" "https://civitai.com/api/download/models/<versionId>"
```

`secrets.env` is never committed and never printed; the included `CLAUDE.md` instructs
Claude not to read it, so you can have Claude edit provision scripts without exposing the
value.

### Auto-terminate (billing safety cap)

Instances bill per hour until terminated — a forgotten `cloudgpu down` is the most
expensive mistake this tool can make. Set `auto_terminate_hours` in the config and
the instance caps itself. A config written by `cloudgpu init --config` starts with
`auto_terminate_hours = 8`, and `init` says so; a config without the key has no cap.
With it set, on every `up`, cloudgpu installs a root-only systemd timer on
the instance that terminates it via the Lambda API once the deadline passes. The guard
runs *on the instance*, so it holds even if your laptop is off. Since data lives on the
persistent filesystem, an auto-terminated instance is routine — the next `cloudgpu up`
brings everything back.

Each `up` re-arms the timer, so the deadline is always `auto_terminate_hours` after the
latest `up` (re-run `up`, or `cloudgpu autoterminate HOURS -C <config>`, to extend a
session). Setting it to `0` (or removing it) disarms on the next `up`. The API key is transferred as file content (never on a
command line) and stored root-only on the instance's ephemeral disk, not the shared
filesystem.

Set `idle_terminate_minutes` as well (it needs `auto_terminate_hours > 0`; a config with only
the idle setting fails to load) and the instance also terminates itself sooner, once it has
been idle that long. The guard checks every few minutes and counts as activity GPU utilisation
(`nvidia-smi`), ComfyUI's queue (`/queue` on loopback) and running ai-toolkit jobs (its job
database, read-only); which apps it reads comes from the app registry. Any active source makes
the instance active. With none active but one it couldn't read, the reading is unknown: that
neither counts as idle nor resets the clock, so while it can't tell only the hard cap applies.
Each `up` restarts the idle clock along with the deadline. `0` (the default) turns it off. Each
termination the guard makes, and which rule fired, is appended to
`<persistent dir>/cloudgpu/guard.log` on the filesystem.

### Bucket sync (Backblaze B2, or any rclone remote)

The persistent filesystem keeps everything between instances, but it lives in one Lambda region
and goes away with `--delete-filesystem`. Add a `[sync]` table to a config and the work you can't
rebuild (outputs, inputs, datasets, saved workflows) is also copied to a bucket of your own, every
few minutes, and copied back onto a new, empty filesystem the first time `up` runs on it. Apps,
venvs and models are not synced: `up` and provisioning rebuild or re-download them.

**What is synced**, relative to the persistent dir:

| Source | Paths |
|---|---|
| ComfyUI (when a profile in play installs it) | `apps/comfyui/output`, `apps/comfyui/input`, `apps/comfyui/user` (workflows and settings) |
| AI Toolkit (likewise) | `apps/ai-toolkit/datasets`, `apps/ai-toolkit/output` |
| `extra_paths` in the config's `[sync]` | anything else you list |
| `extra_paths` in a profile's `[sync]` | added for configs that carry that profile |

**Set it up once, for B2:**

1. In Backblaze, create a private bucket and an application key with read and write access to
   that bucket only. Limit it to the bucket, not to a prefix inside it: before restoring, the
   instance lists the bucket's top level to check the key works.
2. Put the key in `~/.config/cloudgpu/rclone.conf` (mode 600), as an rclone section. The section
   name is the part of `remote` before the `:`:

   ```ini
   [b2]
   type = b2
   account = <keyID>
   key = <applicationKey>
   ```

   You don't need rclone installed locally: cloudgpu reads this file as plain ini. It is kept
   apart from `secrets.env` so provision scripts never see it. Any other rclone backend (S3, R2,
   ...) works the same way, with its own section.
3. Add the table to the config. Keep it last, because every key below `[sync]` belongs to it.
   `cloudgpu init --config` writes it commented out:

   ```toml
   [sync]
   remote = "b2:my-cloudgpu-bucket/my-box"   # <rclone section>:<bucket>[/<prefix>]
   interval_minutes = 5                      # how often the timer uploads (default 5)
   extra_paths = ["notebooks"]               # optional; relative to the persistent dir
   ```

   A profile can add paths but can't choose the remote or the interval:

   ```toml
   # profiles/my-comfy/cloudgpu.toml
   [sync]
   extra_paths = ["apps/comfyui/custom_outputs"]
   ```

**What happens:**

- **`up`** checks that rclone.conf has the remote's section before it calls Lambda or opens ssh,
  so a missing key costs nothing. On the instance it installs a pinned rclone (checked against
  its SHA-256), sends only that one section of rclone.conf, as file content, and sets up a
  `cloudgpu-sync` user and a systemd timer that uploads every `interval_minutes`.
- **Restore, once per path.** Before any service starts, `up` copies the synced paths
  down from the bucket (`rclone copy --ignore-existing`), so a file already on the filesystem is
  never replaced. Each restored path is recorded in `cloudgpu/state.json` and isn't restored
  again, so a file you delete on the instance stays deleted; a path you declare later (another
  app, an `extra_paths` entry) is restored on the next `up`, before anything uploads it. Point `remote` somewhere new and the next `up`
  restores from there once. If the restore fails (bad key, no network), `up` stops before
  starting anything and the sync timer stays off. Nothing is recorded, so the next `up` tries
  again.
- **Uploads only add.** Each run is `rclone copy`, never `rclone sync`. Deleting or renaming a
  file on the instance leaves the bucket's copy alone, so the bucket only grows until you prune
  it yourself. When an upload would replace a bucket file (same name, different size or time),
  the bucket's copy is moved to `<prefix>-replaced/<UTC date>/<path>` first (for a remote with no
  prefix, `<bucket>/cloudgpu-replaced/...`). Replaced copies accumulate there and use bucket
  space; nothing prunes them, so delete old dates yourself. Symlinks are never followed, and a declared path that is a symlink is skipped and
  named in the sync log.
- **`down`** runs one last upload before terminating, `--delete-filesystem` included. If that
  fails, it asks before terminating; with `-y` it terminates only if you also pass `--skip-sync`
  (work since the last good sync is lost).
- **The billing guard** also does one final upload before an auto- or idle termination, but
  gives it at most 10 minutes: stopping the bill wins.
- **`cloudgpu status`** shows the remote, the interval, whether the timer is active and when the
  last sync succeeded. It warns when there has been no successful sync yet, when the timer is off,
  or when the last success is older than three intervals (15 minutes at least). `status --json`
  reports the same under `sync`.
- **Removing `[sync]`** from the config makes the next `up` stop the timer and delete the key, the
  spec and the runner from the instance. The bucket is left as it is.

On the instance the key is root-only (`/etc/cloudgpu/rclone.conf`, on the instance's own disk,
never the shared filesystem). systemd hands a copy to each sync run (`LoadCredential=`), so
`cloudgpu-sync` can read the synced paths through the `cloudgpu-app` group and upload them, but
can't write the filesystem. The apps, and every custom node, run as `cloudgpu-app` and can't
read the key.

A second machine is just another config (with its own filesystem); it runs concurrently:

```bash
cloudgpu init --config sd-box --ssh-key my-key --gpu a10
cloudgpu up --config sd-box --profile my-comfy
```

A **config** (`configs/<name>.toml`) is the hardware:

```toml
gpu = ["gh200", "a100"]       # GPU preference order (alias or full type name)
ssh_key = "my-key"            # required: Lambda SSH key name (matching key in ~/.ssh)
# filesystem = "my-box"       # optional; defaults to the config name, auto-created on first up
poll_seconds = 20             # capacity poll interval
max_hours = 12                # give up after this long
auto_terminate_hours = 8      # billing cap: self-terminate this long after the last 'up' (0 = off)
# idle_terminate_minutes = 30 # ...or sooner, after this long with no GPU, ComfyUI or ai-toolkit activity (0 = off)

# [sync]                      # optional, and last: copy outputs to your bucket (see Bucket sync)
# remote = "b2:my-cloudgpu-bucket/my-box"
# interval_minutes = 5
# extra_paths = []
```

A **profile** (`profiles/<name>/cloudgpu.toml`) is the provisioning:

```toml
apps = ["comfyui"]            # apps to install on the instance
provision_timeout = 3600      # seconds; cap on the provision script

# [sync]                      # optional, and last: more paths for the config's bucket
# extra_paths = []
```

## Lower-level commands

`up` does all of this for you; these act on the config's running instance on their own:

```bash
# Provision profile(s) onto the running instance (add one, or re-run provisioning), then restart
# their apps, always (so it stops what they are running)
cloudgpu provision -C my-box -P my-comfy

# Install one app (interactive selection if no --app; also sets up + starts its service)
cloudgpu install -C my-box --app comfyui

# Check what's installed, the services' health and the pins
cloudgpu status -C my-box

# A shell on the instance, or one command (launch scripts are on PATH)
cloudgpu ssh -C my-box
cloudgpu ssh -C my-box -- nvidia-smi

# Tunnel the config's app ports, or one port of any host with no config
cloudgpu forward -C my-box
cloudgpu forward -H ubuntu@<instance-ip> -p 8188
```

## Commands

Instance commands (`up`, `provision`, `down`, `install`, `status`, `ssh`, `forward`,
`autoterminate`) act on a **config** via `-C/--config <name>` (resolved under `./configs/`, or
a path to a `.toml`); with none they stop with a usage error. Only `forward -H HOST -p PORT`
takes a host instead.

| Command | Description |
|---|---|
| `cloudgpu init --config <name> --ssh-key <key> [--gpu gh200,a100] [--filesystem <fs>]` | Scaffold a hardware config (`configs/<name>.toml`) |
| `cloudgpu init <name> [--apps comfyui]` | Scaffold a provisioning profile (`profiles/<name>/`); each app in `--apps` also vendors its files (comfyui → comfylib.py + provision.py) |
| `cloudgpu up -C <config> [-P a,b]` | Launch/recover the config's machine, then provision the profile(s). `-P` is optional and comma-separated (none = bare instance). Idempotent — re-run to recover after a termination |
| `cloudgpu provision -C <config> -P a,b` | Provision profile(s) onto the config's already-running instance (add a profile, or re-run provisioning), then always restart their apps |
| `cloudgpu down -C <config> [--delete-filesystem] [-y] [--skip-sync]` | Terminate the config's instance (data kept); `--delete-filesystem` also deletes the filesystem and its data. With `[sync]`, a final upload to the bucket runs first; if it fails `down` asks, and with `-y` it goes on only with `--skip-sync` |
| `cloudgpu forget -C <config> [-y]` | Clear the config's saved instance when Lambda's instance list no longer has it but reading it by id still says it is alive (so `up` and `down` stop). Shows both reads; refuses while the list has it (use `down`) or can't be read; asks Lambda for nothing, so an instance that is in fact alive keeps billing |
| `cloudgpu autoterminate [HOURS] [--off] -C <config>` | Reset the billing cap without a full `up` (e.g. extend mid-training) |
| `cloudgpu install -C <config> [--app comfyui]` | Install an app on the config's running instance (interactive selection if no `--app`) |
| `cloudgpu ls [--json]` | Every config, the instance it has running, its price, uptime and estimated cost so far, the auto-terminate deadline (OVERDUE when past), plus any instance Lambda runs that no config records, and the total per hour (one Lambda call, no ssh). `--json`: an object with `rows` (each `config` (null: no config records it), `id`, `status`, `type`, `region`, `price_cents_per_hour`, `uptime_seconds`, `cost_estimate_dollars`, `auto_terminate_at` (UTC ISO), `auto_terminate_passed`, `overdue`, `state_error`), `total_cents_per_hour` (null when Lambda wasn't read), `unpriced_count`, `lambda_reachable`, `lambda_error`, `problems`, `overdue` |
| `cloudgpu status -C <config> [--json]` | Show installed apps and their health, and each app's pinned vs installed commit. `--json`: an object with `config`, `host`, `persistent_dir`, `reachable`, the instance's own `detection`, `apps` and `sync` (null when not reached or not reported), `overdue`, `auto_terminate_at` (UTC ISO), `unloadable_profiles` |
| `cloudgpu ssh -C <config> [-- command]` | SSH wrapper with launch scripts on PATH |
| `cloudgpu forward -C <config> [-p port] [--run <cmd>]` | Tunnel the config's app port(s) to localhost (e.g. 8188 for ComfyUI); `-p` forwards a specific port; `-H <host> -p <port>` instead of `-C` tunnels one port of any host; the tunnel reconnects when it drops, following the config's instance (`--no-reconnect` exits with ssh instead); `--run` runs a command over the tunnel, once (no reconnect) |
| `cloudgpu pin show` | Print the commit ComfyUI, ComfyUI-Manager and ai-toolkit install at (`src/cloudgpu/remote/pins.json`) |
| `cloudgpu pin upgrade <app>` | Move an app's pin to upstream's current head (git only, no Lambda API) and write it to `pins.json` for you to review and commit; the next `up` installs it |
| `cloudgpu lock show` | Say, per architecture and venv, whether the repo's package lock matches the current pins, is stale, or is missing |
| `cloudgpu lock pull <config> <app>` | Copy the lock the config's instance recorded for its architecture into the repo (that one file only), for you to review and commit |
| `cloudgpu lambda ...` | Manage Lambda Cloud resources via the API (see below) |

With `--json`, a command prints one JSON document on stdout and nothing else there (messages go to
stderr), and exits as it would without it. Its field names are an interface: they don't change.

## Lambda Cloud API

Provision instances and filesystems directly via the [Lambda Cloud API](https://docs-api.lambda.ai/api/cloud). Set your API key first ([create one here](https://cloud.lambda.ai/api-keys)):

```bash
export LAMBDA_API_KEY=secret_...
```

| Command | Description |
|---|---|
| `cloudgpu lambda instances [--json]` | List running instances; `--json`: Lambda's own list, unformatted |
| `cloudgpu lambda instance-types [--available]` | List instance types, pricing, and capacity |
| `cloudgpu lambda launch --region <r> --type <t> --ssh-key <k> [--filesystem <fs>] [--name <n>]` | Launch an instance |
| `cloudgpu lambda restart <id>...` | Restart instance(s) |
| `cloudgpu lambda terminate <id>... [-y]` | Terminate instance(s) |
| `cloudgpu lambda filesystems [--json]` | List filesystems; `--json`: Lambda's own list, unformatted |
| `cloudgpu lambda create-filesystem <name> --region <r>` | Create a filesystem |
| `cloudgpu lambda delete-filesystem <id> [-y]` | Delete a filesystem |

```bash
# Find an available GPU and launch it by hand with a filesystem
cloudgpu lambda instance-types --available
cloudgpu lambda launch --region us-tx-1 --type gpu_1x_a10 --ssh-key my-key --filesystem my-fs
cloudgpu lambda instances          # grab the IP once it's active
```

These are raw API calls: an instance launched this way isn't recorded by any config, so the
instance commands don't act on it (`cloudgpu ls` lists it as unrecorded). To get a managed
instance, put the GPU and filesystem in a config and run `cloudgpu up -C <config>`.

`cloudgpu capacity log` takes one sample of which instance types have capacity in which regions
and appends it to `~/.local/state/cloudgpu/capacity.jsonl`. A failed API call exits non-zero and
records nothing, so a missing sample is never mistaken for "no capacity".

## How It Works

1. `up` finds capacity and launches through the Lambda API, then reaches the instance over SSH
   using your existing keys/config
2. `rsync` copies the stdlib-only remote scripts (`src/cloudgpu/remote/`) to
   `<persistent dir>/cloudgpu/remote/` on the filesystem
3. The billing guard is armed. With `[sync]` in the config, the bucket key and sync timer are set
   up too, and on a filesystem not yet restored from that remote the synced paths are copied down
   from the bucket, before any service starts
4. SSH runs `python3` on those scripts to install or recover the profiles' apps and check status
5. `<persistent dir>/cloudgpu/state.json` on the filesystem tracks what's installed, so a fresh
   instance on the same filesystem recovers instead of reinstalling
6. Recovery verifies files, checks PyTorch/CUDA compat and regenerates the launch scripts in
   `<persistent dir>/cloudgpu/bin/`, then starts each app, or restarts it if something it was
   started from changed
7. Each profile's provisioning runs from `<persistent dir>/cloudgpu/provision/<profile>/`,
   and an app it changed is restarted

## Persistent Storage Layout

```
/lambda/nfs/<filesystem>/          # the <persistent dir>
├── cloudgpu/
│   ├── remote/          # Tool scripts (synced from local), with the repo's package locks
│   ├── bin/             # Launch scripts (on PATH in `cloudgpu ssh` and provisioning)
│   ├── provision/
│   │   └── <profile>/   # The profile folder, synced on each up/provision; provisioning runs here
│   ├── locks/<arch>/    # Package locks recorded on this filesystem (see Package locks)
│   ├── state.json       # Tracks installed apps, and the finished restore from the bucket
│   └── guard.log        # One line per auto-termination, naming the rule
├── apps/
│   └── comfyui/         # App source (git clone, checked out at its pin in src/cloudgpu/remote/pins.json)
└── venvs/
    ├── arm64/           # One venv per app per architecture (GH200)
    │   ├── comfyui/
    │   └── ai-toolkit/
    └── x64/             # (A100/H100); a flat venvs/<app> from before is moved here
        └── comfyui/     #   in place, under the architecture its binaries were built for
```

## Package locks

The app code is pinned (`src/cloudgpu/remote/pins.json`), and so are the Python packages in each
venv: a lock per architecture (`arm64` for GH200, `x64` for A100/H100, which resolve differently)
and venv (`comfyui`, `ai-toolkit`), each `pip freeze` output headed with the app pins it was made
for. A fresh venv, or a rebuild, installs exactly the locked versions (torch, torchvision and
torchaudio included, from the CUDA index), instead of whatever the requirements resolve that day.
An existing venv is left as it is.

Locks live in two places:

- `src/cloudgpu/remote/locks/<arch>/<app>.txt` in this repo: reviewed and committed like any other
  change, and synced to the instance with the remote tool. This is the lock that is meant to be
  used.
- `<persistent dir>/cloudgpu/locks/<arch>/<app>.txt`: recorded on the persistent filesystem after an
  install that had no lock, so the first good install on each architecture produces one. It
  survives the instance. The installer writes it as `ubuntu` (0644), so `cloudgpu-app`, which runs
  pip and the apps, can read it but never change what later installs read.

The installer uses the repo lock if it was made for the current pins, else the recorded one if it
was, else installs unlocked and records a lock. A lock made for other pins (after `cloudgpu pin
upgrade`, say) is never installed: the install warns that it is stale, goes unlocked, and records
a new lock for the new pins. Locks move forward deliberately: `cloudgpu lock show` lists which
repo locks match the current pins, and `cloudgpu lock pull <config> <app>` copies the instance's
recorded lock into the repo, refusing one for another architecture or other pins, and prints
what changed for you to review and commit.

Custom nodes' requirements install with the ComfyUI lock in effect as a pip constraint (see
[Provisioning](#provisioning-extra-setup-eg-model-downloads)).

## Adding New Apps

1. Write `src/cloudgpu/remote/apps/newapp.py`: an `AppInstaller` subclass (and its port and
   default sync paths, if any).
2. Add one `App` entry to `APPS` in `src/cloudgpu/remote/apps/registry.py`: name, installer,
   ports, whether it is a service, templates `init` vendors, default sync paths, the pins its
   install record and its venv lock answer for, and its activity reader in
   `src/cloudgpu/remote/autoterminate.py` (if the idle guard should read it). Everything else
   that lists apps (the CLI's choices, `forward`'s ports, the remote installers, `pin show`,
   `lock show`, the idle guard) reads this list; the local side's `AVAILABLE_APPS`
   (`src/cloudgpu/local/apps.py`) is a view of it, not a list to edit.
3. Add its pins to `src/cloudgpu/remote/pins.json` and, if it has a venv, its locks under
   `src/cloudgpu/remote/locks/<arch>/<app>.txt` (`cloudgpu lock pull` after a first install).

## Claude Code skill

`skills/launch-comfyui-instance/SKILL.md` is a Claude Code skill that wraps `cloudgpu up`,
`status`, `forward`, `ssh` and `down` for launching a ComfyUI instance; it adds no logic of its
own. Copy or symlink the folder into your skills directory to use it.

## Development

```bash
uv venv .venv --python 3.12
uv pip install -e ".[dev]"
.venv/bin/pytest tests/ -n auto
```

`-n auto` (pytest-xdist) spreads the tests over every core: about 75s, against about 8 minutes
one at a time. Leave it off to run one test, or with `-s` or `--pdb`.

`tests/fake_lambda` is a fake of Lambda's API, with `ssh` and `rsync` shims, for running the
real `cloudgpu up` with no GPU, no money and no network beyond loopback. One scripted run,
ending with the instances it left behind:

```bash
uv run --frozen --extra dev python -m tests.fake_lambda
uv run --frozen --extra dev python -m tests.fake_lambda --launch start_then_502   # see --help
```

It reaches the fake through `CLOUDGPU_TEST_LAMBDA_API_BASE`, which is for tests only. The API
key is sent to whatever that names, so anything but a loopback address is refused.

## Design Decisions

- **SSH via subprocess** (not paramiko) - uses your existing SSH config/keys, zero extra deps
- **rsync for the tool and profiles** - efficient delta transfers, available on both Mac and Ubuntu
- **rclone for the bucket, run only on the instance** - one pinned, checksum-verified binary
  talks to B2 or any other backend; `rclone copy`, never `sync`, so nothing on the instance can
  delete from the bucket
- **Remote scripts are stdlib-only** - no pip install needed on the instance
- **State in JSON** - simple, human-readable, easy to debug
- **Lambda API via stdlib `urllib`** - no `requests`/`httpx` dependency; key read from `LAMBDA_API_KEY`
