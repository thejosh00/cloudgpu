"""Upload the synced paths to the person's bucket. Stdlib-only; runs on the instance.

One run copies each declared path with ``rclone copy <persistent dir>/<path>
<remote>/<path>``. It only ever uploads: ``copy``, never ``sync``, and no flag that
deletes, so removing a file on the instance removes nothing from the bucket.

Everything it needs arrives as data, in a JSON spec file::

    {"remote": "b2:bkt/small", "persistent_dir": "/lambda/nfs/fs", "paths": ["apps/x/output"],
     "rclone": "/path/to/rclone", "rclone_config": "/path/to/rclone.conf",
     "last_success_file": "/path/to/last-success"}

The last three may be given as arguments instead (an argument wins). The paths are
worked out on the person's machine and are not recomputed here. Nothing here knows which
storage provider the remote is. The bucket key is only ever inside the rclone config
file: this module passes that file's path to rclone and never opens it.

Symlinks are never followed: app code can write inside the synced directories and could
point a link at any file the sync user can read. rclone ignores links inside a path by
default (no ``--copy-links``, no ``--links``); the declared path itself and the
directories above it inside the persistent dir are checked here, and a path with a link
in it is skipped and named.

``restore`` is the other direction, run once per filesystem before any service starts:
``rclone copy <remote>/<path> <persistent dir>/<path>`` per declared path, skipping every
file that already exists locally, then a record in the filesystem's own state.json (see
``restore`` below). Before the copies, one ``rclone lsf --max-depth 1 <name>:<bucket>``
checks the remote can be reached at all.

This file must stay standalone (stdlib imports only, no package-relative imports): it
runs from a root-owned copy outside the package, as a user that is not root, via
``python3 <copy> run --spec <file>`` (and ``restore --spec <file>``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import time

# --fast-list: one recursive listing of the bucket side of a path (one call per 1,000
# files) instead of one listing per directory. It changes how the destination is listed,
# not what is copied.
#
# --exclude "*.partial": rclone's local backend downloads to "<name>.<8 hex>.partial" and
# renames when the file is complete (the default since v1.63; --inplace turns it off and
# is never passed here). A restore that was killed can leave such a file behind; it is
# half a file and must never reach the bucket.
PARTIAL_EXCLUDE = ("--exclude", "*.partial")
RCLONE_FLAGS = ("--fast-list", *PARTIAL_EXCLUDE)

# --ignore-existing: skip every file that already exists at the destination, whatever its
# size or time, so a restore never replaces a local file. No "sync", no delete flag, no
# link flag, no --inplace.
RESTORE_FLAGS = ("--ignore-existing", *PARTIAL_EXCLUDE)

# rclone's documented exit codes (https://rclone.org/docs/#exit-code). A restore relies on:
#   0  success
#   3  "Directory not found": the source directory is not in the bucket, so there is
#      nothing to restore for that path (the first `up` ever with [sync]).
# Everything else fails the path, and is never read as "empty": 1 (generic, which
# includes a wrong key), 2 (syntax), 4 (file not found), 5 (temporary, e.g. network),
# 6 (less serious), 7 (fatal), 8 (transfer limit), 9 (no transfer; only with
# --error-on-no-transfer, never passed), 10 (duration limit), and death by signal.
RCLONE_DIR_NOT_FOUND = 3

# One restore, all paths together, may take this long: the same six hours as the upload
# run's RUN_TIMEOUT (datasync_setup.py), enforced here rather than left to a unit.
RESTORE_TIMEOUT = 6 * 60 * 60

# Before any copy, one listing of the bucket's top level tells an unreachable remote (wrong
# key, missing bucket, no network: any non-zero exit) from a reachable one whose prefix is
# still empty (exit 0, possibly listing nothing). Exit 3 from a copy alone can't be trusted
# to tell a missing bucket from an empty prefix. It has its own bound, before RESTORE_TIMEOUT
# starts.
REACH_FLAGS = ("--max-depth", "1")
REACH_TIMEOUT = 300

# After a copy exits 0, one listing of the path's files in the bucket says whether there was
# anything to restore: any file listed counts it as restored, none as nothing in the bucket.
# Files only, recursively, so an empty directory (or a B2/S3 directory marker) is not counted.
HELD_FLAGS = ("--files-only", "--recursive")

# What rclone's local backend names a download in progress: <name>.<8 hex>.partial
_PARTIAL_LEFTOVER = re.compile(r"\.[0-9a-f]{8}\.partial$")

RESTORE_KEY = "restore"  # in state.json; the same key as cloudgpu.remote.state.RESTORE_KEY


def log(msg: str) -> None:
    print(f">>> {msg}", file=sys.stderr, flush=True)


def path_problem(path: object) -> str | None:
    """Why a declared path is refused, or None when it is acceptable."""
    if not isinstance(path, str) or not path.strip("/"):
        return "not a path"
    if path.startswith("/"):
        return "absolute"
    parts = path.split("/")
    if ".." in parts:
        return "contains '..'"
    if path.startswith("-"):
        return "starts with '-'"
    return None


def _parts(path: str) -> list[str]:
    return [p for p in path.split("/") if p not in ("", ".")]


def classify(persistent_dir: str, path: str) -> tuple[str, str]:
    """What is at ``path`` inside the persistent dir, without following any link.

    Returns (kind, detail): ``("dir", "")`` when every component is a real directory;
    ``("symlink", <the relative path of the link>)``; ``("missing", "")``; or
    ``("other", <what>)`` when a component exists but is not a directory.
    """
    current = persistent_dir
    walked: list[str] = []
    for part in _parts(path):
        current = os.path.join(current, part)
        walked.append(part)
        try:
            st = os.lstat(current)
        except FileNotFoundError:
            return "missing", ""
        except OSError as e:
            return "other", f"{'/'.join(walked)}: {e.strerror or e}"
        if stat.S_ISLNK(st.st_mode):
            return "symlink", "/".join(walked)
        if not stat.S_ISDIR(st.st_mode):
            return "other", f"{'/'.join(walked)} is not a directory"
    return "dir", ""


def has_files(directory: str) -> bool:
    """True if there is at least one regular file under ``directory`` (links not followed)."""
    for root, _dirs, files in os.walk(directory, followlinks=False):
        for name in files:
            try:
                if stat.S_ISREG(os.lstat(os.path.join(root, name)).st_mode):
                    return True
            except OSError:
                continue
    return False


REPLACED_SUFFIX = "-replaced"


def replaced_root(remote: str) -> str:
    """Where uploads to ``remote`` keep what they replace (pure): ``name:bucket/prefix`` ->
    ``name:bucket/prefix-replaced``, a sibling of the prefix, so never inside what is synced.
    A remote with no prefix (``name:bucket``) gets ``name:bucket/cloudgpu-replaced``."""
    name, _, rest = remote.partition(":")
    base = rest.strip("/")
    if "/" in base:
        return f"{name}:{base}{REPLACED_SUFFIX}"
    return f"{name}:{base}/cloudgpu{REPLACED_SUFFIX}" if base else f"{name}:cloudgpu{REPLACED_SUFFIX}"


def rclone_command(rclone: str, rclone_config: str, source: str, remote: str, rel: str,
                   when: float) -> list[str]:
    """The one rclone call that uploads one path (pure; testable without rclone).

    --backup-dir: a bucket object the copy would replace (different size or time) is moved
    to ``<remote>-replaced/<UTC date>/<rel>`` first, so an upload never loses one. rclone
    needs it on the same remote as the destination and not overlapping it
    (https://rclone.org/docs/#backup-dir-dir); ``replaced_root`` is both."""
    remote = remote.rstrip("/")
    date = time.strftime("%Y-%m-%d", time.gmtime(when))
    backup = f"{replaced_root(remote)}/{date}/{rel}"
    return [rclone, "copy", "--config", rclone_config, *RCLONE_FLAGS, "--backup-dir", backup,
            source, f"{remote}/{rel}"]


def _child_env() -> dict[str, str]:
    """The environment without RCLONE_* variables: each one is an rclone flag in disguise
    (RCLONE_COPY_LINKS=true would follow links), so none is passed on."""
    return {k: v for k, v in os.environ.items() if not k.upper().startswith("RCLONE_")}


def write_last_success(path: str, when: float) -> str:
    """Write the finish time (UTC, ISO-8601) atomically. Returns the text written."""
    text = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(when))
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix=".last-success.", dir=directory)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return text


def load_spec(spec_file: str) -> dict:
    with open(spec_file) as f:
        spec = json.load(f)
    if not isinstance(spec, dict):
        raise ValueError("the spec is not a JSON object")
    remote = spec.get("remote")
    if not isinstance(remote, str) or ":" not in remote or remote.startswith("-"):
        raise ValueError("'remote' must look like name:bucket/path")
    persistent_dir = spec.get("persistent_dir")
    if not isinstance(persistent_dir, str) or not persistent_dir.startswith("/"):
        raise ValueError("'persistent_dir' must be an absolute path")
    if not isinstance(spec.get("paths"), list):
        raise ValueError("'paths' must be a list")
    return spec


def run(
    spec_file: str,
    rclone: str | None = None,
    rclone_config: str | None = None,
    last_success_file: str | None = None,
) -> int:
    """One sync run (the timer's entry point). 0 when nothing failed, 1 otherwise."""
    try:
        spec = load_spec(spec_file)
    except (OSError, ValueError) as e:
        log(f"no valid sync spec at {spec_file}: {e}")
        return 1
    settings = {
        "rclone": rclone or spec.get("rclone"),
        "rclone_config": rclone_config or spec.get("rclone_config"),
        "last_success_file": last_success_file or spec.get("last_success_file"),
    }
    for name, value in settings.items():
        if not isinstance(value, str) or not value.startswith("/"):
            log(f"sync spec {spec_file}: '{name}' must be an absolute path "
                f"(in the spec or as --{name.replace('_', '-')})")
            return 1

    remote = spec["remote"].rstrip("/")
    persistent_dir = spec["persistent_dir"]
    copied: list[str] = []
    failed: list[str] = []
    linked: list[str] = []
    env = _child_env()

    for path in spec["paths"]:
        problem = path_problem(path)
        if problem:
            log(f"refused {path!r}: {problem}; a synced path must be relative and inside "
                "the persistent dir")
            failed.append(str(path))
            continue
        rel = "/".join(_parts(path))
        kind, detail = classify(persistent_dir, rel)
        if kind == "missing":
            continue
        if kind == "symlink":
            log(f"skipped {rel}: {detail} is a symlink, and links are not followed")
            linked.append(rel)
            continue
        if kind == "other":
            log(f"failed {rel}: {detail}")
            failed.append(rel)
            continue
        source = os.path.join(persistent_dir, rel)
        if not has_files(source):
            continue  # nothing to upload, so don't spend a listing call on it
        cmd = rclone_command(settings["rclone"], settings["rclone_config"], source, remote, rel,
                             time.time())
        try:
            code = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, check=False).returncode
        except OSError as e:
            log(f"failed {rel}: could not run {settings['rclone']}: {e.strerror or e}")
            failed.append(rel)
            continue
        if code != 0:
            log(f"failed {rel}: rclone exited {code}")
            failed.append(rel)
        else:
            copied.append(rel)

    if failed:
        log(f"sync failed for: {', '.join(failed)} ({len(copied)} copied). "
            "The last-success time is unchanged.")
        return 1
    if linked:
        log(f"sync left out symlinked paths: {', '.join(linked)} ({len(copied)} copied). "
            "The last-success time is unchanged until they are real directories again.")
        return 0
    try:
        finished = write_last_success(settings["last_success_file"], time.time())
    except OSError as e:
        log(f"sync copied everything but could not record it in "
            f"{settings['last_success_file']}: {e.strerror or e}")
        return 1
    log(f"sync ok: {len(copied)} copied to {remote}, finished {finished}")
    return 0


def restore_command(rclone: str, rclone_config: str, source: str, dest: str) -> list[str]:
    """The one rclone call that restores one path (pure; testable without rclone)."""
    return [rclone, "copy", "--config", rclone_config, *RESTORE_FLAGS, source, dest]


def held_command(rclone: str, rclone_config: str, source: str) -> list[str]:
    """The one rclone call that says whether the bucket holds anything for one path (pure):
    list every file under it. A copy's exit code can't say: on a bucket remote (B2, S3) a
    prefix that holds nothing is not "Directory not found" (3) but a copy of nothing (0)."""
    return [rclone, "lsf", "--config", rclone_config, *HELD_FLAGS, source]


def bucket_root(remote: str) -> str:
    """``name:bucket`` of ``name:bucket/some/prefix`` (``name:`` when there is no bucket)."""
    name, _, rest = remote.partition(":")
    return f"{name}:{rest.strip('/').split('/')[0]}"


def reach_command(rclone: str, rclone_config: str, remote: str) -> list[str]:
    """The one rclone call that checks the remote can be reached (pure): list the top level
    of the bucket. It downloads nothing and its listing is thrown away."""
    return [rclone, "lsf", "--config", rclone_config, *REACH_FLAGS, bucket_root(remote)]


def state_file(persistent_dir: str) -> str:
    return os.path.join(persistent_dir, "cloudgpu", "state.json")


def _load_state(persistent_dir: str) -> dict:
    """state.json as a dict; a missing file is a new filesystem. Raises ValueError/OSError
    for one that can't be read, so a damaged file is never overwritten."""
    kind, detail = classify(persistent_dir, "cloudgpu")
    if kind == "symlink":
        raise ValueError(f"{detail} is a symlink")
    try:
        with open(state_file(persistent_dir)) as f:
            state = json.load(f)
    except FileNotFoundError:
        return {"apps": {}, "created_at": time.time()}
    if not isinstance(state, dict):
        raise ValueError("state.json is not a JSON object")
    return state


def read_restore_record(persistent_dir: str) -> dict | None:
    """The record of this filesystem's finished restore ({"remote", "at", "paths"}), or
    None. A record written before restores were per path has no "paths"."""
    record = _load_state(persistent_dir).get(RESTORE_KEY)
    if isinstance(record, dict) and isinstance(record.get("remote"), str):
        return record
    return None


def restored_paths(record: dict | None, remote: str, declared: list) -> set[str]:
    """The declared paths a restore record says were restored from ``remote`` (pure).

    A record for another remote (or none) covers nothing. A record from before restores
    were per path ({"remote", "at"} with no "paths") covers every path declared now: those
    filesystems were restored whole, and which paths were declared then was never kept."""
    if record is None or record.get("remote") != remote.rstrip("/"):
        return set()
    paths = record.get("paths")
    if not isinstance(paths, list):
        return {"/".join(_parts(p)) for p in declared if not path_problem(p)}
    return {p for p in paths if isinstance(p, str)}


def paths_to_restore(record: dict | None, remote: str, declared: list) -> list[str]:
    """The declared paths, in order, that have no restore record from ``remote`` (pure).
    A path that can't be synced is kept, so the restore refuses it by name."""
    done = restored_paths(record, remote, declared)
    return [p for p in declared if path_problem(p) or "/".join(_parts(p)) not in done]


def write_restore_record(persistent_dir: str, remote: str, when: float,
                         paths: list[str] | None = None) -> str:
    """Record a finished restore of ``paths`` in state.json (atomically, keeping everything
    else in it, and adding to the paths an earlier record from the same remote holds).
    Returns the time written (UTC, ISO-8601)."""
    state = _load_state(persistent_dir)
    at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(when))
    old = state.get(RESTORE_KEY)
    kept: list[str] = []
    if (isinstance(old, dict) and old.get("remote") == remote
            and isinstance(old.get("paths"), list)):
        kept = [p for p in old["paths"] if isinstance(p, str)]
    for p in paths or []:
        if p not in kept:
            kept.append(p)
    state[RESTORE_KEY] = {"remote": remote, "at": at, "paths": kept}
    state["updated_at"] = when
    path = state_file(persistent_dir)
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".state.", dir=directory)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(state, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        try:
            os.chmod(tmp, stat.S_IMODE(os.stat(path).st_mode))
        except OSError:
            os.chmod(tmp, 0o664)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return at


def remove_partial_leftovers(directory: str) -> list[str]:
    """Delete what a killed download left behind under ``directory``: regular files named
    ``<name>.<8 hex>.partial``. Links are not followed. Returns the paths removed."""
    removed: list[str] = []
    for root, _dirs, files in os.walk(directory, followlinks=False):
        for name in files:
            if not _PARTIAL_LEFTOVER.search(name):
                continue
            full = os.path.join(root, name)
            try:
                if stat.S_ISREG(os.lstat(full).st_mode):
                    os.remove(full)
                    removed.append(full)
            except OSError:
                continue
    return removed


def _bucket_holds(settings: dict, remote: str, rel: str, env: dict,
                  deadline: float) -> bool | None:
    """Whether the bucket holds any file under ``remote/rel``; None (said in the log) when
    that can't be told, which fails the path."""
    cmd = held_command(settings["rclone"], settings["rclone_config"], f"{remote}/{rel}")
    left = deadline - time.monotonic()
    if left <= 0:
        log(f"failed {rel}: the restore ran out of time before it could tell what was "
            "in the bucket")
        return None
    try:
        result = subprocess.run(
            cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, check=False,
            timeout=left, text=True,
        )
    except subprocess.TimeoutExpired:
        log(f"failed {rel}: the restore ran out of time listing the bucket; rclone was stopped")
        return None
    except OSError as e:
        log(f"failed {rel}: could not run {settings['rclone']}: {e.strerror or e}")
        return None
    if result.returncode == RCLONE_DIR_NOT_FOUND:
        return False
    if result.returncode != 0:
        log(f"failed {rel}: listing it in the bucket, rclone exited {result.returncode}")
        return None
    return bool((result.stdout or "").strip())


def restore(
    spec_file: str,
    rclone: str | None = None,
    rclone_config: str | None = None,
    timeout: float | None = None,
    record: bool = True,
    only: list[str] | None = None,
) -> int:
    """Copy the declared paths down from the bucket, once per path per filesystem.

    ``only`` (``--only``, repeatable) narrows the run to those declared paths: the caller
    that reads the record passes the paths it has no record of.

    ``record=False`` (``--no-record``) is for the restricted run, which cannot write
    state.json: it neither reads nor writes the record; its caller does both.

    0 when every path was restored, had nothing in the bucket, or was skipped as a
    symlink (the upload skips those too), and the record was written; also 0, with no
    rclone call, when state.json already records a restore from this remote. 1 when any
    path failed: no record, so the next run restores again; what was restored stays.
    """
    try:
        spec = load_spec(spec_file)
    except (OSError, ValueError) as e:
        log(f"no valid sync spec at {spec_file}: {e}")
        return 1
    settings = {
        "rclone": rclone or spec.get("rclone"),
        "rclone_config": rclone_config or spec.get("rclone_config"),
    }
    for name, value in settings.items():
        if not isinstance(value, str) or not value.startswith("/"):
            log(f"sync spec {spec_file}: '{name}' must be an absolute path "
                f"(in the spec or as --{name.replace('_', '-')})")
            return 1

    remote = spec["remote"].rstrip("/")
    persistent_dir = spec["persistent_dir"]
    if record:
        try:
            found = read_restore_record(persistent_dir)
        except (OSError, ValueError) as e:
            log(f"restore failed: could not read {state_file(persistent_dir)}: {e}")
            return 1
        todo = paths_to_restore(found, remote, spec["paths"])
        if not todo and found is not None:
            if not isinstance(found.get("paths"), list):
                # A record from before restores were per path: name the paths it covers.
                try:
                    write_restore_record(persistent_dir, remote, time.time(),
                                         ["/".join(_parts(p)) for p in spec["paths"]])
                except (OSError, ValueError) as e:
                    log(f"could not update {state_file(persistent_dir)}: {e}")
            log(f"already restored from {remote} at {found.get('at', 'an unrecorded time')}; "
                "nothing downloaded")
            return 0
        if found is not None and found["remote"] == remote:
            log(f"restoring the paths declared since the restore at "
                f"{found.get('at', 'an unrecorded time')}: {', '.join(map(str, todo))}")
        spec["paths"] = todo
    if only is not None:
        spec["paths"] = [p for p in spec["paths"]
                         if not path_problem(p) and "/".join(_parts(p)) in set(only)]

    restored: list[str] = []
    empty: list[str] = []
    failed: list[str] = []
    linked: list[str] = []
    env = _child_env()
    log(f"restoring from {remote}")

    reach = reach_command(settings["rclone"], settings["rclone_config"], remote)
    try:
        code = subprocess.run(
            reach, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, check=False,
            timeout=min(REACH_TIMEOUT, RESTORE_TIMEOUT if timeout is None else timeout),
        ).returncode
        why = f"exited {code}" if code else ""
    except subprocess.TimeoutExpired:
        why = "did not answer in time"
    except OSError as e:
        why = f"could not be run: {e.strerror or e}"
    if why:
        log(f"restore failed: the remote could not be reached (rclone lsf {reach[-1]} {why}); "
            "nothing was downloaded and nothing is recorded")
        return 1

    # The copies' time starts here: the check above has its own, shorter bound.
    deadline = time.monotonic() + (RESTORE_TIMEOUT if timeout is None else timeout)
    for path in spec["paths"]:
        problem = path_problem(path)
        if problem:
            log(f"refused {path!r}: {problem}; a synced path must be relative and inside "
                "the persistent dir")
            failed.append(str(path))
            continue
        rel = "/".join(_parts(path))
        kind, detail = classify(persistent_dir, rel)
        if kind == "symlink":
            log(f"skipped {rel}: {detail} is a symlink, and nothing is restored through a link")
            linked.append(rel)
            continue
        if kind == "other":
            log(f"failed {rel}: {detail}")
            failed.append(rel)
            continue
        left = deadline - time.monotonic()
        if left <= 0:
            log(f"failed {rel}: the restore ran out of time before this path")
            failed.append(rel)
            continue
        dest = os.path.join(persistent_dir, rel)  # "dir" or "missing": rclone creates it
        cmd = restore_command(settings["rclone"], settings["rclone_config"], f"{remote}/{rel}", dest)
        try:
            code = subprocess.run(
                cmd, env=env, stdin=subprocess.DEVNULL, check=False, timeout=left
            ).returncode
        except subprocess.TimeoutExpired:
            log(f"failed {rel}: the restore ran out of time; rclone was stopped")
            failed.append(rel)
            continue
        except OSError as e:
            log(f"failed {rel}: could not run {settings['rclone']}: {e.strerror or e}")
            failed.append(rel)
            continue
        if code == RCLONE_DIR_NOT_FOUND:
            empty.append(rel)
        elif code != 0:
            log(f"failed {rel}: rclone exited {code}")
            failed.append(rel)
            continue
        else:
            held = _bucket_holds(settings, remote, rel, env, deadline)
            if held is None:
                failed.append(rel)
                continue
            (restored if held else empty).append(rel)
        # rclone has finished with this path, so anything still named like a download in
        # progress is from an earlier, killed run.
        if os.path.isdir(dest) and not os.path.islink(dest):
            for leftover in remove_partial_leftovers(dest):
                log(f"removed a half-downloaded file left by an earlier restore: {leftover}")

    if failed:
        log(f"restore failed for: {', '.join(failed)} ({len(restored)} restored). Nothing "
            "is recorded, so the next run restores again; what was restored stays.")
        return 1
    notes = f"{len(restored)} restored, {len(empty)} with nothing in the bucket"
    if linked:
        notes += f", symlinked paths left out: {', '.join(linked)}"
    if not record:
        log(f"restore copied from {remote}: {notes}; the caller records it")
        return 0
    try:
        at = write_restore_record(persistent_dir, remote, time.time(),
                                  ["/".join(_parts(p)) for p in spec["paths"]])
    except (OSError, ValueError) as e:
        log(f"restore copied everything but could not record it in "
            f"{state_file(persistent_dir)}: {e}")
        return 1
    log(f"restore ok from {remote}: {notes}; recorded {at}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="datasync.py")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="copy the declared paths to the bucket once")
    p.add_argument("--spec", required=True, help="JSON spec file")
    p.add_argument("--rclone", help="rclone binary (overrides the spec)")
    p.add_argument("--rclone-config", help="rclone config file (overrides the spec)")
    p.add_argument("--last-success-file", help="where to record the finish time (overrides the spec)")
    r = sub.add_parser("restore", help="copy the declared paths down from the bucket, once per filesystem")
    r.add_argument("--spec", required=True, help="JSON spec file")
    r.add_argument("--rclone", help="rclone binary (overrides the spec)")
    r.add_argument("--rclone-config", help="rclone config file (overrides the spec)")
    r.add_argument("--no-record", action="store_true",
                   help="neither read nor write the restore record (the caller does)")
    r.add_argument("--only", action="append", metavar="PATH",
                   help="restore only this declared path (repeatable)")
    args = parser.parse_args(argv)
    if args.command == "restore":
        return restore(args.spec, args.rclone, args.rclone_config, record=not args.no_record,
                       only=args.only)
    return run(args.spec, args.rclone, args.rclone_config, args.last_success_file)


if __name__ == "__main__":
    sys.exit(main())
