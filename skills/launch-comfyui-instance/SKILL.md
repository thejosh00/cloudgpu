---
name: launch-comfyui-instance
description: Launch a Lambda Cloud GPU instance running ComfyUI with `cloudgpu up`, which polls for capacity in the config's GPU order (e.g. GH200, then A100), launches beside the config's filesystem, installs or restores the profile's apps and arms the billing guard. Use when the user wants to launch / spin up / provision / get a GPU instance running for ComfyUI on Lambda.
---

# Launch a ComfyUI GPU instance on Lambda

`cloudgpu up` does the whole job: it polls for capacity in the config's `gpu` order, launches beside the
config's filesystem, installs or restores the apps its profiles name, starts the services and arms the
billing guard. This skill picks the config and profile, runs it, and reports.

## Prerequisites (check, don't assume)

- `LAMBDA_API_KEY` is set. Check without printing it: `echo ${LAMBDA_API_KEY:+set}`.
- `cloudgpu` is installed: `which cloudgpu`. If not, `uv tool install -e .` from the cloudgpu repo.
- Which config (hardware): one of `configs/*.toml` in the cloudgpu repo, e.g. `small` (GH200, then A100).
  `cloudgpu ls` lists them and what each has running. If it isn't clear which one, ask.
- Which ComfyUI profile: a `profiles/<name>/` whose `apps` include `comfyui` (e.g. `qwen-image`). Not needed
  if the config's `profiles = [...]` already names it. If it isn't clear, ask.

## Cost

Launching bills per hour until the instance is terminated. The user invoking this skill is the
authorization to launch: don't ask again, but **report the GPU type and hourly price** once it is up. `up`
prints them when it launches; `cloudgpu ls` (or `cloudgpu ls --json`) shows them for every running instance.

## Launch

Run it in the background: it can poll for capacity for a long time (up to the config's `max_hours`).

```bash
cloudgpu up -C <config> -P <profile>
```

Leave out `-P <profile>` to provision only the profiles the config already records. `up` is idempotent: if
the config's instance is already running it is reused, and after a termination it brings the machine back
from the filesystem. If it exits non-zero, report why.

## Check and reach it

```bash
cloudgpu status -C <config>     # what's installed and its health; --json for one JSON document
cloudgpu forward -C <config>    # tunnel the app ports (ComfyUI's UI) to localhost; Ctrl-C to stop
cloudgpu ssh -C <config>        # a shell on the instance
```

Report the type, region and price, and the URL `forward` prints for the UI.

## Finish

```bash
cloudgpu down -C <config>
```

This runs a final sync (when the config has `[sync]`) and terminates the instance. The filesystem stays, so
`cloudgpu up -C <config>` brings it all back later. Remind the user it bills until then: the billing guard
terminates it anyway `auto_terminate_hours` after the last `up`.
