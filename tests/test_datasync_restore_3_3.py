"""The instance-side restore runner (3.3 part 1): what one restore copies, skips and records.

rclone is a fake executable in a temp directory: it records its arguments and
environment and copies from a temp "bucket" directory the way `rclone copy
--ignore-existing` would. Nothing here runs a real rclone or touches the network.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

SECRET = "K004-not-a-real-key"
REMOTE = "b2:bkt/small"

# The fake: "b2:bkt/small/<path>" is <tmp>/bucket/<path>. A missing source directory
# exits 3 (rclone's "Directory not found"), or 0 having done nothing when <bin>/b2-like
# exists (a bucket remote: no real directories). <bin>/exit.json maps a path to a forced
# exit code for its copy, and "lsf:<path>" to one for its listing; <bin>/sleep holds
# seconds to sleep first. `lsf` of the bucket's top level is the reachable check;
# `lsf` of a path (3.13) prints the files under it.
FAKE_RCLONE = """#!{python}
import json, os, shutil, sys, time
here = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[1:]
with open(os.path.join(here, "calls.jsonl"), "a") as f:
    f.write(json.dumps({{"argv": argv, "env": dict(os.environ)}}) + "\\n")
forced = {{}}
if os.path.exists(os.path.join(here, "exit.json")):
    forced = json.load(open(os.path.join(here, "exit.json")))
missing = 0 if os.path.exists(os.path.join(here, "b2-like")) else 3
if argv[0] == "lsf" and not argv[-1].startswith("{remote}/"):
    # the reachable check: <bin>/reach-exit holds a forced exit code
    reach = os.path.join(here, "reach-exit")
    sys.exit(int(open(reach).read()) if os.path.exists(reach) else 0)
if argv[0] == "lsf":
    rel = argv[-1][len("{remote}/"):]
    if "lsf:" + rel in forced:
        sys.exit(forced["lsf:" + rel])
    src = os.path.join(os.path.dirname(here), "bucket", rel)
    if not os.path.isdir(src):
        sys.exit(missing)
    for root, dirs, files in os.walk(src):
        for name in files:
            print(os.path.relpath(os.path.join(root, name), src))
    sys.exit(0)
if os.path.exists(os.path.join(here, "sleep")):
    time.sleep(float(open(os.path.join(here, "sleep")).read()))
source, dest = argv[-2], argv[-1]
if ":" not in source.split("/")[0]:
    sys.exit(0)  # an upload: recorded only
rel = source[len("{remote}/"):]
if rel in forced:
    sys.exit(forced[rel])
src = os.path.join(os.path.dirname(here), "bucket", rel)
if not os.path.isdir(src):
    sys.exit(missing)
for root, dirs, files in os.walk(src):
    out = os.path.join(dest, os.path.relpath(root, src))
    os.makedirs(out, exist_ok=True)
    for name in files:
        target = os.path.join(out, name)
        if "--ignore-existing" in argv and os.path.lexists(target):
            continue
        shutil.copyfile(os.path.join(root, name), target)
sys.exit(0)
"""


@pytest.fixture
def datasync():
    from cloudgpu.remote import datasync

    return datasync


class Box:
    """A temp persistent dir, a temp bucket, a fake rclone, a config holding a secret, a spec."""

    def __init__(self, tmp: Path) -> None:
        self.root = tmp / "fs"
        self.root.mkdir()
        self.bucket = tmp / "bucket"
        self.bucket.mkdir()
        self.bin = tmp / "bin"
        self.bin.mkdir()
        self.rclone = self.bin / "rclone"
        self.rclone.write_text(FAKE_RCLONE.format(python=sys.executable, remote=REMOTE))
        self.rclone.chmod(0o755)
        self.config = tmp / "rclone.conf"
        self.config.write_text(f"[b2]\ntype = b2\naccount = id\nkey = {SECRET}\n")
        self.last = tmp / "last-success"
        self.spec = tmp / "spec.json"
        self.state = self.root / "cloudgpu" / "state.json"

    def in_bucket(self, path: str, name: str = "a.png", text: str = "from the bucket") -> None:
        (self.bucket / path).mkdir(parents=True, exist_ok=True)
        (self.bucket / path / name).write_text(text)

    def write_spec(self, paths: list, **extra) -> None:
        spec = {
            "remote": REMOTE,
            "persistent_dir": str(self.root),
            "paths": paths,
            "rclone": str(self.rclone),
            "rclone_config": str(self.config),
            "last_success_file": str(self.last),
        }
        spec.update(extra)
        self.spec.write_text(json.dumps(spec))

    def force_exit(self, **codes: int) -> None:
        (self.bin / "exit.json").write_text(json.dumps(codes))

    def all_calls(self) -> list[dict]:
        log = self.bin / "calls.jsonl"
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text().splitlines()]

    def calls(self) -> list[dict]:
        """The copy calls (the reachable check is in reach_calls, the listings of each
        path in list_calls)."""
        return [c for c in self.all_calls() if c["argv"][0] != "lsf"]

    def reach_calls(self) -> list[dict]:
        return [c for c in self.all_calls()
                if c["argv"][0] == "lsf" and not c["argv"][-1].startswith(f"{REMOTE}/")]

    def list_calls(self) -> list[dict]:
        return [c for c in self.all_calls()
                if c["argv"][0] == "lsf" and c["argv"][-1].startswith(f"{REMOTE}/")]

    def b2_like(self) -> None:
        """A prefix that holds nothing copies nothing and exits 0, as on B2 or S3."""
        (self.bin / "b2-like").write_text("")

    def fail_reach(self, code: int) -> None:
        (self.bin / "reach-exit").write_text(str(code))

    def record(self) -> dict | None:
        if not self.state.exists():
            return None
        return json.loads(self.state.read_text()).get("restore")


@pytest.fixture
def box(tmp_path):
    return Box(tmp_path)


def restore(datasync, box, capfd, **kw) -> tuple[int, str]:
    code = datasync.restore(str(box.spec), **kw)
    out = capfd.readouterr()
    return code, out.out + out.err


# --- the rclone calls --------------------------------------------------------------------


def test_exact_argv_one_copy_per_path_from_remote_to_persistent_dir(datasync, box, capfd):
    """Catches: source and destination swapped (an upload), a wrong layout, a missing
    skip-existing flag, or any unreviewed flag (the whole argv is pinned)."""
    box.in_bucket("apps/comfyui/output")
    box.in_bucket("datasets")
    box.write_spec(["apps/comfyui/output", "datasets"])
    code, _ = restore(datasync, box, capfd)
    assert code == 0
    assert [c["argv"] for c in box.calls()] == [
        ["copy", "--config", str(box.config), "--ignore-existing", "--exclude", "*.partial",
         f"{REMOTE}/apps/comfyui/output", f"{box.root}/apps/comfyui/output"],
        ["copy", "--config", str(box.config), "--ignore-existing", "--exclude", "*.partial",
         f"{REMOTE}/datasets", f"{box.root}/datasets"],
    ]
    assert (box.root / "datasets/a.png").read_text() == "from the bucket"


def test_no_sync_delete_link_or_inplace_flag(datasync, box, capfd):
    """Catches: `sync` or a delete flag removing local files, -L/--copy-links writing
    through links, or --inplace leaving a short file at the real name."""
    box.in_bucket("a")
    box.write_spec(["a"])
    restore(datasync, box, capfd)
    (call,) = box.calls()
    argv = call["argv"]
    assert argv[0] == "copy" and "sync" not in argv and "move" not in argv
    flags = [a for a in argv if a.startswith("-")]
    assert not [f for f in flags if "delete" in f or "link" in f or "inplace" in f]
    assert not [f for f in flags if re.fullmatch(r"-[A-Za-z]*[Ll][A-Za-z]*", f)]


def test_key_is_in_no_argument_environment_or_output(datasync, box, capfd, monkeypatch):
    """Catches: the runner opening the rclone config and leaking the key into argv (ps),
    the child's environment or the log; or RCLONE_* flags-by-environment passed on."""
    monkeypatch.setenv("RCLONE_COPY_LINKS", "true")
    box.in_bucket("a")
    box.write_spec(["a"])
    _, out = restore(datasync, box, capfd)
    (call,) = box.calls()
    assert SECRET not in out
    assert SECRET not in json.dumps(call)
    assert not [k for k in call["env"] if k.startswith("RCLONE_")]
    assert SECRET not in box.state.read_text()


# --- never replaces a local file -----------------------------------------------------------


def test_existing_local_file_is_left_byte_for_byte(datasync, box, capfd):
    """Catches: a restore overwriting newer local work with the bucket's older copy."""
    box.in_bucket("out", "a.png", "old bucket copy, longer than local")
    box.in_bucket("out", "b.png", "only in bucket")
    (box.root / "out").mkdir()
    (box.root / "out/a.png").write_bytes(b"local\x00work")
    box.write_spec(["out"])
    code, _ = restore(datasync, box, capfd)
    assert code == 0
    assert (box.root / "out/a.png").read_bytes() == b"local\x00work"
    assert (box.root / "out/b.png").read_text() == "only in bucket"


# --- empty versus unreachable --------------------------------------------------------------


def test_source_missing_from_bucket_is_nothing_to_restore_and_record_is_written(datasync, box, capfd):
    """Catches: the first `up` ever with [sync] (empty bucket, rclone exit 3) failing, or
    ending without the record so every later `up` restores again."""
    box.in_bucket("datasets")
    box.write_spec(["apps/comfyui/output", "datasets"])
    code, out = restore(datasync, box, capfd)
    assert code == 0
    assert len(box.calls()) == 2
    assert "1 restored, 1 with nothing in the bucket" in out
    record = box.record()
    assert record["remote"] == REMOTE
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", record["at"])


@pytest.mark.parametrize("code", [1, 2, 4, 5, 6, 7, 8, 9, 10])
def test_any_other_exit_code_fails_names_the_path_and_writes_no_record(datasync, box, capfd, code):
    """Catches: a wrong key (1), no network (5) or a fatal error (7) being read as "empty
    bucket", which would record a restore that never happened and lose it for good."""
    box.in_bucket("good")
    box.write_spec(["good", "apps/bad"])
    box.force_exit(**{"apps/bad": code})
    rc, out = restore(datasync, box, capfd)
    assert rc == 1
    assert "restore failed for: apps/bad" in out and f"rclone exited {code}" in out
    assert box.record() is None
    assert (box.root / "good/a.png").exists()  # what restored stays; no rollback


def test_rclone_that_cannot_be_run_fails_and_writes_no_record(datasync, box, capfd):
    """Catches: a missing rclone binary raising a traceback or being recorded as restored."""
    box.write_spec(["a"], rclone="/nowhere/rclone")
    rc, out = restore(datasync, box, capfd)
    # Part 3: the reachable check is rclone's first call, so that is where this now stops.
    assert rc == 1 and "restore failed: the remote could not be reached" in out
    assert box.record() is None


# --- once per filesystem -------------------------------------------------------------------


def test_second_run_makes_no_rclone_call_and_says_already_restored(datasync, box, capfd):
    """Catches: every `up` copying the bucket down again, bringing back files the person
    deleted on the instance."""
    box.in_bucket("a")
    box.write_spec(["a"])
    assert restore(datasync, box, capfd)[0] == 0
    at = box.record()["at"]
    (box.root / "a/a.png").unlink()
    code, out = restore(datasync, box, capfd)
    assert code == 0
    assert len(box.calls()) == 1
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) == 1
    assert "already restored" in lines[0] and REMOTE in lines[0] and at in lines[0]
    assert not (box.root / "a/a.png").exists()


def test_record_naming_another_remote_restores_again(datasync, box, capfd):
    """Catches: a filesystem restored from an old bucket never getting the new bucket's files."""
    box.state.parent.mkdir()
    box.state.write_text(json.dumps(
        {"apps": {"comfyui": {"v": 1}}, "restore": {"remote": "b2:other/x", "at": "2026-01-01T00:00:00Z"}}
    ))
    box.in_bucket("a")
    box.write_spec(["a"])
    code, _ = restore(datasync, box, capfd)
    assert code == 0 and len(box.calls()) == 1
    state = json.loads(box.state.read_text())
    assert state["restore"]["remote"] == REMOTE
    assert state["apps"] == {"comfyui": {"v": 1}}  # the app records are kept


def test_record_is_the_one_state_py_reads(datasync, box, capfd):
    """Catches: the standalone runner and remote/state.py disagreeing on the record's
    key or shape, so `up` would never see a finished restore."""
    from cloudgpu.remote.state import RESTORE_KEY, State

    assert datasync.RESTORE_KEY == RESTORE_KEY
    state = State(str(box.root))
    assert state.get_restore() is None and state.needs_restore(REMOTE)
    box.write_spec([])
    assert restore(datasync, box, capfd)[0] == 0
    assert state.get_restore()["remote"] == REMOTE
    assert not state.needs_restore(REMOTE) and state.needs_restore("b2:other/x")
    state.set_app("comfyui", {"v": 1})  # an app write keeps the record
    assert datasync.read_restore_record(str(box.root))["remote"] == REMOTE


def test_unreadable_state_json_fails_without_overwriting_it(datasync, box, capfd):
    """Catches: a damaged state.json being replaced by one holding only the restore
    record, losing the app records."""
    box.state.parent.mkdir()
    box.state.write_text("{not json")
    box.in_bucket("a")
    box.write_spec(["a"])
    rc, out = restore(datasync, box, capfd)
    assert rc == 1 and "state.json" in out
    assert box.calls() == []
    assert box.state.read_text() == "{not json"


# --- symlinks ------------------------------------------------------------------------------


def test_symlinked_path_and_path_under_a_symlink_are_skipped_named_and_not_written(
    datasync, box, capfd, tmp_path
):
    """Catches: a planted link turning the restore into a write somewhere outside the
    declared path."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (box.root / "apps/comfyui").mkdir(parents=True)
    (box.root / "apps/comfyui/output").symlink_to(outside)
    (box.root / "apps/linked").symlink_to(outside)
    for p in ("apps/comfyui/output", "apps/linked/datasets", "real"):
        box.in_bucket(p)
    box.write_spec(["apps/comfyui/output", "apps/linked/datasets", "real"])
    code, out = restore(datasync, box, capfd)
    assert "skipped apps/comfyui/output: apps/comfyui/output is a symlink" in out
    assert "skipped apps/linked/datasets: apps/linked is a symlink" in out
    assert [c["argv"][-2] for c in box.calls()] == [f"{REMOTE}/real"]
    assert list(outside.iterdir()) == []
    # Decision: a symlink skip still completes the restore (the upload skips them too).
    assert code == 0 and box.record()["remote"] == REMOTE
    assert "apps/comfyui/output" in out.splitlines()[-1]


def test_symlinked_cloudgpu_dir_gets_no_record_written_through_it(datasync, box, capfd, tmp_path):
    """Catches: the record being written through a planted `cloudgpu` link to a
    state.json somewhere else."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (box.root / "cloudgpu").symlink_to(outside)
    box.write_spec([])
    rc, out = restore(datasync, box, capfd)
    assert rc == 1 and "symlink" in out
    assert list(outside.iterdir()) == []


def test_refused_and_non_directory_paths_fail(datasync, box, capfd):
    """Catches: '../x' or an absolute path restoring outside the persistent dir, or a
    file where a directory should be being recorded as restored."""
    (box.root / "afile").write_text("x")
    box.write_spec(["../x", "/etc", "afile"])
    rc, out = restore(datasync, box, capfd)
    assert rc == 1 and box.calls() == [] and box.record() is None
    assert "restore failed for: ../x, /etc, afile" in out


# --- the time bound ------------------------------------------------------------------------


def test_run_is_bounded_and_a_timeout_fails_without_a_record(datasync, box, capfd):
    """Catches: a hung rclone blocking `up` for ever with the instance billing, or a
    timed-out restore being recorded as done."""
    box.in_bucket("a")
    box.in_bucket("b")
    (box.bin / "sleep").write_text("30")
    box.write_spec(["a", "b"])
    started = time.monotonic()
    rc, out = restore(datasync, box, capfd, timeout=1)
    assert time.monotonic() - started < 15
    assert rc == 1 and "restore failed for: a, b" in out and "out of time" in out
    assert len(box.calls()) == 1  # no call for b once the time is gone
    assert box.record() is None
    assert 0 < datasync.RESTORE_TIMEOUT <= 6 * 60 * 60


# --- partial downloads ---------------------------------------------------------------------


def test_upload_runner_excludes_partial_leftovers(datasync, box, capfd):
    """Catches: the timer uploading half a file that a killed restore left behind."""
    (box.root / "a").mkdir()
    (box.root / "a/model.safetensors.1a2b3c4d.partial").write_text("half")
    (box.root / "a/done.png").write_text("x")
    box.write_spec(["a"])
    assert datasync.run(str(box.spec)) == 0
    capfd.readouterr()
    (call,) = box.calls()
    argv = call["argv"]
    assert argv[0] == "copy" and argv[-1] == f"{REMOTE}/a"
    i = argv.index("--exclude")
    assert argv[i + 1] == "*.partial" and i + 1 < len(argv) - 2


def test_restore_removes_leftovers_of_a_killed_download_and_keeps_everything_else(
    datasync, box, capfd, tmp_path
):
    """Catches: half-downloaded files piling up on the filesystem as if they were real,
    or the cleanup deleting real files or reaching through a link."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.1a2b3c4d.partial").write_text("not ours")
    (box.root / "a/sub").mkdir(parents=True)
    (box.root / "a/sub/big.bin.0f9e8d7c.partial").write_text("half")
    (box.root / "a/notes.partial").write_text("a real file")
    (box.root / "a/link").symlink_to(outside)
    box.in_bucket("a/sub", "big.bin", "whole")
    box.write_spec(["a"])
    code, out = restore(datasync, box, capfd)
    assert code == 0
    assert not (box.root / "a/sub/big.bin.0f9e8d7c.partial").exists()
    assert "big.bin.0f9e8d7c.partial" in out
    assert (box.root / "a/sub/big.bin").read_text() == "whole"
    assert (box.root / "a/notes.partial").read_text() == "a real file"
    assert (outside / "x.1a2b3c4d.partial").read_text() == "not ours"


# --- the command line ----------------------------------------------------------------------


def test_the_file_restores_as_a_standalone_script(datasync, box, tmp_path):
    """Catches: the `restore --spec` command line part 2's unit will use not working from
    a root-owned copy outside the package."""
    copy = tmp_path / "etc" / "datasync.py"
    copy.parent.mkdir()
    copy.write_text(Path(datasync.__file__).read_text())
    box.in_bucket("a")
    box.write_spec(["a"], rclone_config="/nowhere/else.conf")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = subprocess.run(
        [sys.executable, "-I", str(copy), "restore", "--spec", str(box.spec),
         "--rclone-config", str(box.config)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert (box.root / "a/a.png").read_text() == "from the bucket"
    assert box.record()["remote"] == REMOTE
    assert SECRET not in done.stdout + done.stderr


# --- the remote is reachable before anything is copied (part 3) ---------------------------


def test_one_reachable_check_on_the_bucket_root_before_any_copy(datasync, box, capfd):
    """Catches: no check at all (a missing bucket read as "nothing to restore" and recorded),
    a check after the copies, a check per path, or one that lists the prefix (which may not
    exist yet) instead of the bucket."""
    box.in_bucket("datasets")
    box.write_spec(["datasets", "apps/comfyui/output"])
    code, _ = restore(datasync, box, capfd)
    assert code == 0
    argvs = [c["argv"] for c in box.all_calls()]
    assert argvs[0] == ["lsf", "--config", str(box.config), "--max-depth", "1", "b2:bkt"]
    # 3.13: a copy that exits 0 is followed by a listing of that path (datasets here); the
    # path whose copy exits 3 needs none.
    assert [a[0] for a in argvs] == ["lsf", "copy", "lsf", "copy"]


@pytest.mark.parametrize("code", [1, 3, 5, 7])
def test_unreachable_remote_fails_before_any_copy_and_writes_no_record(datasync, box, capfd, code):
    """Catches: a wrong key, missing bucket (exit 3 here too) or dead network going on to the
    copies, where exit 3 would be read as an empty bucket and the restore recorded."""
    box.in_bucket("datasets")
    box.write_spec(["datasets"])
    box.fail_reach(code)
    rc, out = restore(datasync, box, capfd)
    assert rc == 1
    assert "could not be reached" in out and "b2:bkt" in out, out
    assert box.calls() == [] and len(box.reach_calls()) == 1
    assert box.record() is None
    assert not (box.root / "datasets").exists()


def test_reachable_check_carries_no_key_and_no_rclone_environment(datasync, box, capfd, monkeypatch):
    """Catches: the key (or an RCLONE_* flag in disguise) reaching the check's argv,
    environment or the output."""
    monkeypatch.setenv("RCLONE_COPY_LINKS", "true")
    box.write_spec(["datasets"])
    box.fail_reach(1)
    _, out = restore(datasync, box, capfd)
    (call,) = box.reach_calls()
    assert SECRET not in json.dumps(call) and SECRET not in out
    assert not [k for k in call["env"] if k.upper().startswith("RCLONE_")]


def test_already_restored_makes_no_reachable_check_either(datasync, box, capfd):
    """Catches: every later `up` depending on the bucket being reachable although nothing
    would be downloaded."""
    box.write_spec(["datasets"])
    assert restore(datasync, box, capfd)[0] == 0
    before = len(box.all_calls())
    box.fail_reach(1)
    code, out = restore(datasync, box, capfd)
    assert code == 0 and "already restored" in out
    assert len(box.all_calls()) == before


def test_reachable_check_that_cannot_run_or_hangs_fails_without_a_record(datasync, box, capfd):
    """Catches: a missing rclone binary raising a traceback out of the check."""
    box.write_spec(["datasets"], rclone=str(box.bin / "nope"))
    rc, out = restore(datasync, box, capfd)
    assert rc == 1 and "could not be reached" in out and box.record() is None


def test_bucket_root_of_a_remote():
    """Catches: listing the prefix rather than the bucket, or mangling a remote with no bucket."""
    from cloudgpu.remote import datasync

    assert datasync.bucket_root("b2:bkt/small/deeper") == "b2:bkt"
    assert datasync.bucket_root("b2:bkt") == "b2:bkt"
    assert datasync.bucket_root("alias:") == "alias:"


# --- 3.13: counting what was in the bucket, whatever the copy's exit code ----------------


def test_b2_prefix_holding_nothing_counts_as_nothing_in_the_bucket_not_restored(
        datasync, box, capfd):
    """Catches: `up` onto a fresh B2 prefix saying "5 restored, 0 with nothing in the bucket"
    when nothing was there (B2 and S3 copy nothing and exit 0, never 3)."""
    box.b2_like()
    paths = ["apps/comfyui/output", "apps/comfyui/models", "datasets", "notebooks", "loras"]
    box.write_spec(paths)
    code, out = restore(datasync, box, capfd)
    assert code == 0
    assert "0 restored, 5 with nothing in the bucket" in out
    assert len(box.calls()) == 5
    assert box.record()["remote"] == REMOTE  # the record is unchanged: written as before


def test_b2_prefix_counts_each_path_where_it_belongs(datasync, box, capfd):
    """Catches: one path's files counting another as restored, or a listing that counts a
    directory with no files under it (an empty folder, a directory marker)."""
    box.b2_like()
    box.in_bucket("datasets")
    box.in_bucket("apps/comfyui/output/2026/12", "deep.png")
    (box.bucket / "notebooks/empty-folder").mkdir(parents=True)
    box.write_spec(["datasets", "loras", "apps/comfyui/output", "notebooks"])
    code, out = restore(datasync, box, capfd)
    assert code == 0
    assert "2 restored, 2 with nothing in the bucket" in out
    listed = [c["argv"] for c in box.list_calls()]
    assert listed == [
        ["lsf", "--config", str(box.config), "--files-only", "--recursive", f"{REMOTE}/{p}"]
        for p in ["datasets", "loras", "apps/comfyui/output", "notebooks"]
    ]
    assert (box.root / "apps/comfyui/output/2026/12/deep.png").exists()


def test_a_path_already_restored_locally_still_counts_as_restored(datasync, box, capfd):
    """Catches: counting by what the copy transferred: with --ignore-existing a path whose
    files are all already here transfers nothing, but the bucket does hold them."""
    box.b2_like()
    box.in_bucket("out", "a.png", "bucket copy")
    (box.root / "out").mkdir()
    (box.root / "out/a.png").write_text("local")
    box.write_spec(["out"])
    code, out = restore(datasync, box, capfd)
    assert code == 0 and "1 restored, 0 with nothing in the bucket" in out
    assert (box.root / "out/a.png").read_text() == "local"


def test_exit_3_is_still_nothing_in_the_bucket_without_a_listing(datasync, box, capfd):
    """Catches: exit 3 (a remote with real directories) no longer counted as empty."""
    box.write_spec(["missing"])
    code, out = restore(datasync, box, capfd)
    assert code == 0 and "0 restored, 1 with nothing in the bucket" in out
    assert box.list_calls() == []


@pytest.mark.parametrize("code", [1, 5, 7])
def test_a_failed_listing_fails_the_path_and_writes_no_record(datasync, box, capfd, code):
    """Catches: a listing that fails (wrong key, network) being read as "nothing in the
    bucket", which would record a restore that may not have happened."""
    box.b2_like()
    box.in_bucket("good")
    box.write_spec(["good", "bad"])
    box.force_exit(**{"lsf:bad": code})
    rc, out = restore(datasync, box, capfd)
    assert rc == 1
    assert f"failed bad: listing it in the bucket, rclone exited {code}" in out
    assert "restore failed for: bad (1 restored)" in out
    assert box.record() is None


@pytest.mark.parametrize("code", [1, 4, 5, 7])
def test_b2_like_copy_failing_still_fails_the_path(datasync, box, capfd, code):
    """Catches: a copy's non-zero exit other than 3 counted as empty or restored now that
    exit 0 is looked at more closely."""
    box.b2_like()
    box.write_spec(["bad"])
    box.force_exit(bad=code)
    rc, out = restore(datasync, box, capfd)
    assert rc == 1 and f"failed bad: rclone exited {code}" in out
    assert box.list_calls() == [] and box.record() is None



# --- R51: the record is per path ---------------------------------------------------------

def test_runner_restores_a_path_declared_after_its_record_and_only_that_path(
        datasync, box, capfd):
    """Catches: a per-remote record that says "already restored" for a path declared after
    the restore, so the bucket's files for it never come down and the first upload of a
    same-named file replaces them."""
    box.in_bucket("a")
    box.in_bucket("b")
    box.write_spec(["a"])
    assert restore(datasync, box, capfd)[0] == 0
    box.write_spec(["a", "b"])
    code, out = restore(datasync, box, capfd)
    assert code == 0
    assert [c["argv"][-1] for c in box.calls()] == [f"{box.root}/a", f"{box.root}/b"]
    assert (box.root / "b/a.png").read_text() == "from the bucket"
    assert box.record()["paths"] == ["a", "b"]
    # and a third run restores nothing
    assert restore(datasync, box, capfd)[0] == 0 and len(box.calls()) == 2


def test_runner_reads_an_old_format_record_as_every_declared_path_restored(
        datasync, box, capfd):
    """Catches: filesystems restored before the record was per path being restored again
    (bringing back files the person deleted) because their record names no paths."""
    box.state.parent.mkdir()
    box.state.write_text(json.dumps(
        {"apps": {}, "restore": {"remote": REMOTE, "at": "2026-01-01T00:00:00Z"}}))
    box.in_bucket("a")
    box.write_spec(["a"])
    code, out = restore(datasync, box, capfd)
    assert code == 0 and box.all_calls() == [] and "already restored" in out
    assert box.record()["paths"] == ["a"]
