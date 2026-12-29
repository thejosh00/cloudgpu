"""What a running app service was started from, so `up` restarts it only when that changed (2.4).

Restarting stops everything the service started (a training job, an image being generated), so
service.install_service compares what the service would start from now with a record of what the
running one was started from: its unit, its launch script, the app's commit, its venv's packages
and (ComfyUI) its custom nodes. Stdlib-only; runs on the instance.

The record is ``<name>.json`` in ``started-from/`` beside the instance marker (/var/lib/cloudgpu):
on the instance's own disk, so a new instance on the same filesystem has none, and root's, so
cloudgpu-app can't write it. It is written only once the service was confirmed up, and dropped
before a change the comparison can't see (forget). No record, or one that can't be read, means
restart. A part that can't be read now is None, which never counts as unchanged.

apps/ is cloudgpu-app's to write, so everything in it is read by one step run as cloudgpu-app
(_READ_APP). What that step says is only compared and shown, never run or opened.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import tempfile
from typing import Any, Callable

from . import instance
from .run_as_app import app_step
from .utils import log

VERSION = 1
NO_RECORD = "there is no usable record of what it was started from"
READ_TIMEOUT = 300  # seconds for the whole step below

# Why this process dropped each service's record, for the line that says why it restarts.
_dropped: dict[str, str] = {}

# Run as cloudgpu-app. argv: the app dir, and its custom nodes' directory or "". Prints
# {"commit": sha or null, "nodes": {name: what it is, or null if that can't be told}, or null}.
#
# A git checkout is its commit, plus the content of tracked files that differ from it and of
# untracked code files git doesn't ignore. A plain directory is its code files. What ComfyUI and
# the nodes write there while running (__pycache__, caches, settings) is neither. The repos are
# trusted in a config of this step's own: on a new instance cloudgpu-app's has none of the nodes.
_READ_APP = r"""
import hashlib, json, os, subprocess, sys, tempfile

CODE = (".py", ".js", ".so")
SKIP = ("__pycache__", "node_modules")
app_dir, nodes_dir = sys.argv[1:]

def digest(path):
    if os.path.islink(path):
        return "link " + os.readlink(path)
    if not os.path.lexists(path):
        return "missing"
    if os.path.isdir(path):  # a submodule at another commit
        return git(path, "rev-parse", "HEAD").strip()
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def git(repo, *args):
    # The ceiling: a node whose .git is broken must fail, not answer for ComfyUI's repo above it.
    above = os.pathsep.join({os.path.dirname(repo), os.path.dirname(os.path.realpath(repo))})
    with tempfile.NamedTemporaryFile("w", suffix=".gitconfig") as config:
        for path in sorted({repo, os.path.realpath(repo)}):
            config.write("[safe]\n\tdirectory = " + json.dumps(path, ensure_ascii=False) + "\n")
        config.flush()
        return subprocess.run(
            ["git", "--no-optional-locks", "-c", "core.fileMode=false", "-C", repo, *args],
            env={**os.environ, "GIT_CONFIG_GLOBAL": config.name, "GIT_CEILING_DIRECTORIES": above},
            check=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        ).stdout.decode("utf-8", "surrogateescape")

def checkout(repo):
    out = git(repo, "status", "--porcelain=v2", "--branch", "-z", "--untracked-files=all",
              "--ignore-submodules=dirty")
    commit, files = None, {}
    entries = iter(out.split("\0"))
    for entry in entries:
        kind = entry[:2]
        if entry.startswith("# branch.oid "):
            commit = entry.split(" ", 2)[2]
        elif kind in ("1 ", "2 ", "u "):
            path = entry.split(" ", {"1 ": 8, "2 ": 9, "u ": 10}[kind])[-1]
            files[path] = digest(os.path.join(repo, path))
            if kind == "2 ":
                next(entries, None)  # a rename's old path
        elif kind == "? " and entry.endswith(CODE):
            files[entry[2:]] = digest(os.path.join(repo, entry[2:]))
    if not commit:
        raise ValueError("no commit")
    return {"commit": commit, "files": files}

def refuse(error):
    raise error

def directory(top):
    files = {}
    for root, dirs, names in os.walk(top, onerror=refuse):
        dirs[:] = [d for d in dirs if d not in SKIP and not d.startswith(".")]
        for name in names:
            if name.endswith(CODE):
                path = os.path.join(root, name)
                files[os.path.relpath(path, top)] = digest(path)
    return {"files": files}

def node(path):
    if os.path.isdir(path):
        what = checkout(path) if os.path.lexists(os.path.join(path, ".git")) else directory(path)
    else:
        what = {"files": {"": digest(path)}}
    if os.path.islink(path):
        what["link"] = os.path.realpath(path)
    return what

def all_nodes():
    found = {}
    for name in sorted(os.listdir(nodes_dir)):
        path = os.path.join(nodes_dir, name)
        # ComfyUI loads directories and .py files, except these.
        if name in SKIP or name.endswith(".disabled"):
            continue
        if not os.path.isdir(path) and not name.endswith(".py"):
            continue
        try:
            what = node(path)
        except Exception:
            what = None
        if what is None or what.get("commit") or what["files"]:  # no code: not a node
            found[name] = what
    return found

result = {"commit": None, "nodes": None}
try:
    result["commit"] = git(app_dir, "rev-parse", "HEAD").strip() or None
except Exception:
    pass
if nodes_dir:
    try:
        result["nodes"] = all_nodes()
    except FileNotFoundError:
        result["nodes"] = {}
    except Exception:
        pass
print(json.dumps(result))
"""


def record_path(name: str) -> str:
    return os.path.join(os.path.dirname(instance.MARKER), "started-from", f"{name}.json")


def _or_none(read: Callable[[], Any], what: str) -> Any:
    """``read()``, or None (can't tell, so restart) if it fails in any way."""
    try:
        return read()
    except Exception as e:
        log(f"Couldn't read {what}: {str(e) or type(e).__name__}", "warn")
        return None


def _file_digest(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _packages(venv_dir: str) -> dict[str, str]:
    """{package: version} from the venv's *.dist-info names, without running its Python (only the
    installer can write a sealed venv). One installed from git or a URL also has where it came
    from, since its commit can change under the same version."""
    sites = glob.glob(os.path.join(glob.escape(venv_dir), "lib", "python*", "site-packages"))
    if not sites:
        raise FileNotFoundError(f"no site-packages in {venv_dir}")
    found: dict[str, list[str]] = {}
    for site in sites:
        for entry in os.listdir(site):
            if not entry.endswith(".dist-info"):
                continue
            package, _, version = entry[:-len(".dist-info")].rpartition("-")
            try:
                with open(os.path.join(site, entry, "direct_url.json")) as f:
                    origin = json.load(f)
                version += " from " + ((origin.get("vcs_info") or {}).get("commit_id")
                                       or json.dumps(origin, sort_keys=True))
            except FileNotFoundError:
                pass
            found.setdefault(package, []).append(version)
    return {package: ", ".join(sorted(versions)) for package, versions in found.items()}


def _read_app(app_dir: str, custom_nodes: str) -> dict[str, Any]:
    result = app_step([sys.executable, "-I", "-c", _READ_APP, app_dir, custom_nodes],
                      capture=True, timeout=READ_TIMEOUT)
    data = json.loads(result.stdout)
    if not isinstance(data, dict):
        raise ValueError("unexpected answer")
    return data


def current(spec: dict[str, Any], unit: str) -> dict[str, Any]:
    """What a service would start from now. ``spec``'s app_dir, venv_dir and custom_nodes say
    where to look; an app without one of them isn't compared on it."""
    now: dict[str, Any] = {
        "version": VERSION,
        "unit": hashlib.sha256(unit.encode()).hexdigest(),
        "launch_script": _or_none(lambda: _file_digest(spec["exec_start"]), spec["exec_start"]),
    }
    if spec.get("venv_dir"):
        now["packages"] = _or_none(lambda: _packages(spec["venv_dir"]), f"{spec['venv_dir']}'s packages")
    if spec.get("app_dir"):
        app = _or_none(lambda: _read_app(spec["app_dir"], spec.get("custom_nodes") or ""),
                       f"what {spec['app_dir']} is at") or {}
        now["commit"] = app.get("commit")
        if spec.get("custom_nodes"):
            nodes = app.get("nodes")
            now["nodes"] = nodes if isinstance(nodes, dict) else None
    return now


def _printable(name: str) -> str:
    return "".join(c if c.isprintable() else "?" for c in name)[:80]


def _changed_names(kind: str, old: Any, new: Any) -> list[str]:
    """One reason per package or custom node that isn't what it was."""
    if not isinstance(new, dict):
        return [f"its {kind}s couldn't be read"]
    if not isinstance(old, dict):
        return [f"its {kind}s weren't recorded"]
    reasons = []
    for name in sorted({*old, *new}):
        label = f"{kind} {_printable(name)}"
        if name not in old:
            reasons.append(f"{label} was added")
        elif name not in new:
            reasons.append(f"{label} was removed")
        elif new[name] is None:
            reasons.append(f"{label} couldn't be checked")
        elif old[name] != new[name]:
            reasons.append(f"{label} changed")
    # One added since it couldn't be checked is still a reason, by the first case.
    return reasons


def differences(old: Any, new: dict[str, Any]) -> list[str]:
    """Why a service recorded as started from ``old`` needs a restart to run ``new``; [] if not."""
    if not isinstance(old, dict) or old.get("version") != VERSION or old.keys() != new.keys():
        return [NO_RECORD]
    reasons = []
    for key, what in (("unit", "its systemd unit"), ("launch_script", "its launch script"),
                      ("commit", "its commit")):
        if key not in new:
            continue
        if new[key] is None:
            reasons.append(f"{what} couldn't be read")
        elif old[key] != new[key]:
            reasons.append(f"{what} changed")
    for key, kind in (("packages", "package"), ("nodes", "custom node")):
        if key in new:
            reasons += _changed_names(kind, old[key], new[key])
    return reasons


def in_words(reasons: list[str], shown: int = 3) -> str:
    more = len(reasons) - shown
    return "; ".join(reasons[:shown]) + (f"; and {more} more" if more > 0 else "")


def read(name: str) -> Any:
    """The record for ``name``, or None if there is none that can be read."""
    try:
        with open(record_path(name)) as f:
            return json.load(f)
    except (OSError, ValueError, RecursionError):
        return None


def why_restart(name: str, now: dict[str, Any]) -> list[str]:
    """Why a running ``name`` needs a restart to run what ``now`` says; [] if it doesn't."""
    reasons = differences(read(name), now)
    if reasons == [NO_RECORD] and name in _dropped:
        return [_dropped[name]]
    return reasons


def forget(name: str, why: str, *, run: Callable[..., Any]) -> None:
    """Drop ``name``'s record, so it is restarted whatever happens next. Called before a change the
    comparison can't see; raises if the record is still there, and the change mustn't go ahead."""
    path = record_path(name)
    _dropped[name] = why  # the latest: what is about to be done says more than what was found
    if os.path.lexists(path):
        run(["sudo", "rm", "-rf", path])


def forget_if_changed(spec: dict[str, Any], unit: str, *, run: Callable[..., Any]) -> None:
    """First thing in a recover: if what the service starts from already differs from its record,
    drop the record. An earlier `up` changed it and died before restarting, and this one may put
    it back (a pin moved and moved back), after systemd restarted the service in between."""
    name = spec["name"]
    if not os.path.lexists(record_path(name)):
        return
    reasons = differences(read(name), current(spec, unit))
    if reasons:
        forget(name, in_words(reasons), run=run)


def save(name: str, started: dict[str, Any], *, run: Callable[..., Any]) -> None:
    """Record what ``name`` was started from, now it is confirmed up. The service is fine if this
    fails, and without a record the next `up` restarts it, so a failure only warns."""
    path = record_path(name)
    _dropped.pop(name, None)
    try:
        fd, tmp = tempfile.mkstemp(prefix="cloudgpu-started-from.")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(started, f, indent=1, sort_keys=True)
            run(["sudo", "install", "-d", "-m", "755", "-o", "root", "-g", "root", os.path.dirname(path)])
            run(["sudo", "install", "-m", "644", "-o", "root", "-g", "root", tmp, path])
        finally:
            os.unlink(tmp)
    except Exception as e:
        log(f"Couldn't record what '{name}' was started from ({str(e) or type(e).__name__}); "
            "the next `up` restarts it", "warn")
