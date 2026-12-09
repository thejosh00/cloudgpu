"""comfylib — helpers for ComfyUI cloudgpu provision scripts.

`cloudgpu init` vendors this file into your profile folder next to ``provision.py``; import
it from there:

    import comfylib as cl

    # HuggingFace (public) — base SDXL + fp16 VAE
    cl.huggingface("stabilityai/stable-diffusion-xl-base-1.0",
                   "sd_xl_base_1.0.safetensors", cl.checkpoints() / "sd_xl_base_1.0.safetensors")

    # Civitai (needs CIVITAI_TOKEN from secrets.env)
    cl.civitai(128713, cl.checkpoints() / "dreamshaper_xl.safetensors")

Design notes:
- Stdlib only; downloads shell out to ``curl`` (resume + redirects), which is on the box.
- Idempotent: a file that already exists is skipped; partial downloads resume (.part).
- Secret-safe: auth tokens are passed to curl via a stdin config, never on argv (so they
  don't show up in the instance's process list).
- Custom nodes install at the ``rev=`` the profile gives (``custom_node(url, rev="<sha>")``);
  one with no rev is cloned once and then left where it is, never pulled.
- Custom nodes' git steps run as ``cloudgpu-app``: that user can write them, so their git hooks
  must never run as ``ubuntu``. They get none of the tokens. The venv is sealed (read-only to
  ``cloudgpu-app``): a node's requirements are resolved as ``cloudgpu-app`` and the frozen
  ``name==version`` list is installed by this user with ``--no-deps``.
- A custom node's requirements install with the ComfyUI package lock in effect for this
  architecture as a pip constraint (``-c``), so they can't move a package the lock pins; with no
  lock in effect (none, or one made for other pins) they install as before, and it says so.
- Reads the ``CLOUDGPU_*`` env vars that ``cloudgpu up`` sets, and writes everything under
  the persistent filesystem so it survives instance termination.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path


def _fail(msg: str) -> None:
    print(f"comfylib: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def _log(msg: str) -> None:
    print(msg, flush=True)


# --- paths ----------------------------------------------------------------


def comfy_dir() -> Path:
    """The ComfyUI install dir (override with COMFYUI_DIR; else $CLOUDGPU_APPS_DIR/comfyui)."""
    override = os.environ.get("COMFYUI_DIR")
    if override:
        return Path(override)
    apps = os.environ.get("CLOUDGPU_APPS_DIR")
    if not apps:
        _fail("CLOUDGPU_APPS_DIR not set — run this via `cloudgpu up` (or set COMFYUI_DIR).")
    return Path(apps) / "comfyui"


def models_dir() -> Path:
    return comfy_dir() / "models"


def model_dir(kind: str) -> Path:
    """A ComfyUI models subdir (created), e.g. model_dir('checkpoints')."""
    d = models_dir() / kind
    d.mkdir(parents=True, exist_ok=True)
    return d


def checkpoints() -> Path: return model_dir("checkpoints")
def vae() -> Path: return model_dir("vae")
def loras() -> Path: return model_dir("loras")
def controlnet() -> Path: return model_dir("controlnet")
def upscale_models() -> Path: return model_dir("upscale_models")
def embeddings() -> Path: return model_dir("embeddings")
def clip() -> Path: return model_dir("clip")
def clip_vision() -> Path: return model_dir("clip_vision")
def unet() -> Path: return model_dir("unet")


# --- downloads ------------------------------------------------------------


def download(url: str, dest, *, headers: dict[str, str] | None = None) -> Path:
    """Download ``url`` to ``dest`` unless it already exists. Resumable and atomic.

    ``headers`` (e.g. an Authorization token) are passed to curl via a stdin config so
    they never appear on the command line / process list.
    """
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        _log(f"  ✓ already present: {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.parent / (dest.name + ".part")

    _log(f"  ↓ downloading {dest.name} ...")
    cmd = ["curl", "-fL", "-C", "-", "--retry", "3", "--retry-delay", "2", "-o", str(part)]
    stdin = None
    if headers:
        cmd += ["-K", "-"]  # read extra options (the secret header) from stdin
        stdin = "\n".join(f'header = "{k}: {v}"' for k, v in headers.items())
    cmd += [url]
    subprocess.run(cmd, check=True, input=stdin, text=True)

    part.replace(dest)
    _log(f"  ✓ done: {dest.name}")
    return dest


def huggingface(repo: str, filename: str, dest, *, revision: str = "main",
                token: str | None = None) -> Path:
    """Download a file from a HuggingFace repo. Set HF_TOKEN (secrets.env) for gated repos."""
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
    token = token or os.environ.get("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else None
    return download(url, dest, headers=headers)


def civitai(version_id: int | str, dest, *, file_id: int | str | None = None,
            token: str | None = None) -> Path:
    """Download a Civitai model *version* by id. Needs CIVITAI_TOKEN (from secrets.env).

    The version id is the number in the model page's download URL,
    https://civitai.com/api/download/models/<versionId>. When a version bundles several
    files, pass ``file_id`` (the ``?fileId=`` query param) to pick a specific one.
    """
    token = token or os.environ.get("CIVITAI_TOKEN")
    if not token:
        _fail("CIVITAI_TOKEN not set — add it to ~/.config/cloudgpu/secrets.env.")
    url = f"https://civitai.com/api/download/models/{version_id}"
    if file_id is not None:
        url += f"?fileId={file_id}"
    return download(url, dest, headers={"Authorization": f"Bearer {token}"})


# --- comfyui extras -------------------------------------------------------


def _run_as_app(step: str, cmd: list[str], *, hint: str = "") -> None:
    """Run ``cmd`` as cloudgpu-app, with no tokens. Failure exits; it never runs as this user."""
    helper = os.environ.get("CLOUDGPU_RUN_AS_APP")
    if not helper:
        _fail(f"can't {step}: CLOUDGPU_RUN_AS_APP not set — run this via `cloudgpu up`.")
    rc = subprocess.run([sys.executable, helper, "--", *cmd], check=False).returncode
    if rc != 0:
        _fail(f"couldn't {step} as cloudgpu-app (exit {rc}).{hint}")


def _head(repo: Path) -> str | None:
    """The commit a checkout is at, read from its files (no git runs as this user), or None."""
    git_dir = repo / ".git"
    try:
        ref = (git_dir / "HEAD").read_text().strip()
        if not ref.startswith("ref: "):
            return ref
        name = ref[len("ref: "):]
        loose = git_dir / name
        if loose.exists():
            return loose.read_text().strip()
        for line in (git_dir / "packed-refs").read_text().splitlines():
            if line.endswith(" " + name):
                return line.split()[0]
    except OSError:
        pass
    return None


def _at_rev(repo: Path, rev: str) -> bool:
    """Whether ``repo`` is already at ``rev`` (a commit id, 7+ hex digits)."""
    sha = _head(repo)
    rev = rev.lower()
    return (sha is not None and len(rev) >= 7 and all(c in "0123456789abcdef" for c in rev)
            and sha.startswith(rev))


def custom_node(git_url: str, *, name: str | None = None, rev: str | None = None) -> Path:
    """Install a ComfyUI custom node at a revision, and its requirements into the venv.

    ``rev`` pins the node: a commit id (or a tag). A first install clones and checks it out; a
    later run moves an existing checkout to it (fetching only if it isn't there already) and
    never pulls past it. To upgrade, change the rev in the profile.

    With no ``rev`` the node is unpinned: a first install clones the default branch head, and
    after that the checkout is left where it is (no pull), with a warning naming the commit to
    pin. Every step runs as cloudgpu-app, and a step that fails exits non-zero.
    """
    name = name or git_url.rstrip("/").split("/")[-1].removesuffix(".git")
    nodes = comfy_dir() / "custom_nodes"
    nodes.mkdir(parents=True, exist_ok=True)
    dest = nodes / name
    if rev:
        missing = f" Is {rev} a commit or tag in {git_url}?"
        if dest.exists() and _at_rev(dest, rev):
            _log(f"  ✓ custom node {name} at {rev}")
        else:
            if dest.exists():
                _log(f"  ↻ moving custom node {name} to {rev} ...")
                # An earlier version cloned as ubuntu, and git refuses a repo owned by someone
                # else. Older gits ignore `-c safe.directory`, so this has to be the user's
                # global config.
                _run_as_app(f"trust custom node {name}",
                            ["git", "config", "--global", "--add", "safe.directory", str(dest)])
                fetch = ["git", "-C", str(dest), "fetch", "-q", "--tags", "origin"]
                if (dest / ".git" / "shallow").exists():  # an older --depth 1 clone
                    fetch.append("--unshallow")
                _run_as_app(f"fetch custom node {name}", fetch)
            else:
                _log(f"  ↓ cloning custom node {name} at {rev} ...")
                # A full clone: a shallow one can't reach an arbitrary commit.
                _run_as_app(f"clone custom node {name}",
                            ["git", "clone", "-q", "--no-checkout", git_url, str(dest)])
            _run_as_app(f"check out custom node {name} at {rev}",
                        ["git", "-C", str(dest), "checkout", "-q", "--detach", rev], hint=missing)
    elif dest.exists():
        sha = _head(dest) or "<its commit>"
        _log(f"  ! custom node {name} is unpinned: left at {sha}, not updated. "
             f'Pin it with custom_node(..., rev="{sha}").')
    else:
        _log(f"  ↓ cloning custom node {name} ...")
        _run_as_app(f"clone custom node {name}",
                    ["git", "clone", "--depth", "1", git_url, str(dest)])
        sha = _head(dest) or "<its commit>"
        _log(f"  ! custom node {name} is unpinned: cloned at {sha}. "
             f'Pin it with custom_node(..., rev="{sha}").')

    req = dest / "requirements.txt"
    venvs = os.environ.get("CLOUDGPU_VENVS_DIR")
    if req.exists() and venvs:
        # This architecture's ComfyUI venv (venvs/<arch>/comfyui, as remote/arch.py names it;
        # the same test, inline, so naming the venv needs nothing from the remote tool).
        arch = "arm64" if platform.machine() in ("aarch64", "arm64") else "x64"
        venv = Path(venvs) / arch / "comfyui"
        if (venv / "bin" / "pip").exists():
            # The venv is sealed (4.4): cloudgpu-app resolves the node's requirements without
            # installing, this user installs the frozen name==version list with --no-deps
            # (service.install_requirements_as_app). The requirements file itself never reaches
            # this user's pip.
            constraints, lock = _lock_constraints(arch)
            helper = os.environ.get("CLOUDGPU_RUN_AS_APP")
            remote = Path(helper).parent if helper else None
            if remote is None or not (remote / "locks.py").exists():
                _fail(f"can't install requirements for custom node {name}: the remote tool "
                      f"has no frozen installs; run this via `cloudgpu up`.")
            try:
                service = _load_remote(remote, "service")
                service.install_requirements_as_app(str(venv), str(req), timeout=1800,
                                                    constraints=constraints)
            except Exception as e:  # noqa: BLE001 - any failure stops the provision clearly
                hint = (f" Its requirements may conflict with the ComfyUI package lock {lock}, "
                        f"which they install under so a node can't move a package it pins."
                        if lock else "")
                _fail(f"couldn't install requirements for custom node {name}: {e}.{hint}")
            finally:
                if constraints:
                    os.unlink(constraints)
    return dest


_REMOTE_PACKAGE = "_cloudgpu_remote"


def _lock_constraints(arch: str) -> tuple[str | None, str | None]:
    """A pip constraint file from the ComfyUI package lock in effect for ``arch``, and that lock;
    (None, None) when there's none (the requirements then install as before, and it says so).

    The lock is chosen by the instance's own remote tool (remote/locks.py, beside the
    CLOUDGPU_RUN_AS_APP helper that `cloudgpu up` sets): this file is copied into profiles, so it
    loads that code rather than carrying its own copy of the choice.
    """
    helper = os.environ.get("CLOUDGPU_RUN_AS_APP")
    remote = Path(helper).parent if helper else None
    if remote is None or not (remote / "locks.py").exists():
        _log("  · no package locks in this remote tool: "
             "custom node requirements install unconstrained")
        return None, None
    try:
        locks = _load_remote(remote, "locks")
        constraints, lock, message = locks.node_constraints(arch, str(remote.parent))
    except Exception as e:  # noqa: BLE001 - a lock that can't be read leaves today's install
        _log(f"  ! couldn't read the ComfyUI package lock ({e}): "
             f"custom node requirements install unconstrained")
        return None, None
    _log(message)
    return constraints, lock


def _load_remote(remote: Path, module: str):
    """Import ``module`` from the remote tool package at ``remote`` (fresh, under a private name)."""
    import importlib
    import importlib.util
    for key in [k for k in sys.modules if k == _REMOTE_PACKAGE or k.startswith(_REMOTE_PACKAGE + ".")]:
        del sys.modules[key]
    spec = importlib.util.spec_from_file_location(
        _REMOTE_PACKAGE, remote / "__init__.py", submodule_search_locations=[str(remote)])
    package = importlib.util.module_from_spec(spec)
    sys.modules[_REMOTE_PACKAGE] = package
    spec.loader.exec_module(package)
    return importlib.import_module(f"{_REMOTE_PACKAGE}.{module}")
