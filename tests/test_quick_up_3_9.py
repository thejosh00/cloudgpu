"""An `up` with nothing to do doesn't walk every app file, and says how long each step took (3.9).

In the person's Phase 3 session v3, every `up` onto a running instance with both apps installed
took about 17 minutes, though it provisioned and restarted nothing. Recovery ran
``migrate_ownership`` (a recursive chgrp, chmod and find over the app dir and the venv, on NFS)
several times per app on every `up`. Now a tree is walked until the walk has finished once on it,
which leaves a marker at its top; a tree without the marker (from an older, ubuntu-run version, a
new clone or venv, a walk that stopped part way) is still walked before anything runs as
cloudgpu-app.

The remote half reuses tests/test_app_dir_as_app.py's sandbox: a fake sudo records every admin
command and runs nothing, so no real chgrp, systemctl or user change happens. The local half runs
the real CLI against the fake Lambda with ssh and rsync shimmed.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from unittest.mock import patch

import pytest

from cloudgpu.remote import service
from cloudgpu.remote.installer import needs_clone
from tests.fake_lambda import FakeLambda
from tests.test_app_dir_as_app import (AIToolkitApp, ComfyUIApp, box, clone_with_hook,  # noqa: F401
                                       pins_at_upstream_head,  # 4.2: pinned to the local upstream
                                       make_installer, plant_ui, upstream)
from tests.test_up_verify_2_3 import DEAD, GEN, RECORDED_ENV, _profile, _up, report  # noqa: F401

APPS = [ComfyUIApp, AIToolkitApp]
IDS = ["comfyui", "ai-toolkit"]
WALKS = ("sudo chgrp -hR", "sudo chmod -R", "sudo find")
# Spelled out too, so on code without it the tests fail on what they check, not on its name.
MARKER = getattr(service, "SHARED_MARKER", ".cloudgpu-app-shared")


def _recoverable(box, tmp_path, spec):
    """An installed app on the filesystem, as a running instance's `up` finds it: cloned, a venv,
    for ai-toolkit a UI built for this machine, and the service user already there."""
    installer = make_installer(tmp_path, spec.cls)
    clone_with_hook(box, upstream(tmp_path / "origin"), Path(installer.app_dir), "planted hook")
    if spec is AIToolkitApp:
        plant_ui(box, installer)
        Path(installer.ui_dir, "node_modules").mkdir(parents=True, exist_ok=True)
        installer.save_record({"status": "installed", "node_arch": installer._arch()})
    box.user_exists()
    return installer


def _recover(installer, spec):
    """recover() for real down to the admin commands; only torch, node, the UI and the settle are faked."""
    patches = [patch(f"{spec.module}.check_torch_cuda", return_value=True),
               patch.object(service, "confirm_running")]
    patches += [patch.object(spec.cls, m) for m in spec.methods]
    if spec is AIToolkitApp:
        patches.append(patch.object(spec.cls, "_ui_built", return_value=True))
    for p in patches:
        p.start()
    try:
        installer.recover()
    finally:
        for p in patches:
            p.stop()


def _walks_over(box, *trees):
    return [c for c in box.calls() if c.startswith(WALKS)
            and any(re.search(rf" {re.escape(t)}( |$)", c) for t in trees)]


def _seal(venv):
    """The venv as this version leaves it (4.4): sealed, installer-owned, not group-writable."""
    from cloudgpu.remote.utils import SEALED_MARKER
    for root, dirs, _ in os.walk(venv):
        os.chmod(root, 0o755)
    Path(venv, SEALED_MARKER).write_text("")
    os.chmod(os.path.join(venv, SEALED_MARKER), 0o644)
    from tests.conftest import write_test_pip_guard
    write_test_pip_guard(venv)


def _mark(*trees):
    for tree in trees:
        Path(tree, MARKER).write_text("")


# (a)
@pytest.mark.parametrize("spec", APPS, ids=IDS)
def test_recovering_an_already_shared_app_walks_neither_tree(box, tmp_path, spec):
    """Catches: every `up` re-walking every file of the app dir and venv (minutes each on NFS)."""
    installer = _recoverable(box, tmp_path, spec)
    _mark(installer.app_dir)
    _seal(installer.venv_dir)  # 4.4: a venv is sealed, not shared, and a sealed one is kept
    _recover(installer, spec)
    assert _walks_over(box, installer.app_dir, installer.venv_dir) == [], "\n".join(box.calls())
    # Recovery itself still happened: with no record of what the running service was started from
    # (2.4), it was (re)installed and restarted.
    assert box.index("sudo systemctl restart", installer.name) >= 0


# (b)
@pytest.mark.parametrize("spec", APPS, ids=IDS)
def test_recovering_an_unshared_app_still_walks_both_trees_before_anything_runs_as_app(box, tmp_path, spec):
    """Catches: a filesystem from an older version (no marker) left unshared, or shared too late."""
    installer = _recoverable(box, tmp_path, spec)
    _seal(installer.venv_dir)  # 4.4: the venv is sealed, never walked or shared
    _recover(installer, spec)
    start = box.index("sudo systemctl enable --now", installer.name)
    for tree in (installer.app_dir,):
        for walk in (f"sudo chgrp -hR cloudgpu-app {tree}", f"sudo chmod -R g+rwX {tree}",
                     f"sudo find {tree} -type d -exec chmod g+s"):
            assert box.index(walk) < start, (walk, "\n".join(box.calls()))
        marked = box.index("sudo install", os.path.join(tree, MARKER))
        assert box.index(f"sudo find {tree} ") < marked  # marked only once the walk finished
    # 4.4: this used to check the venv walk came before the first cloudgpu-app step; the venv
    # is sealed now, never walked or shared with cloudgpu-app.
    assert f"sudo chgrp -hR cloudgpu-app {installer.venv_dir}" not in "\n".join(box.calls())


@pytest.mark.parametrize("spec", APPS, ids=IDS)
def test_a_marker_that_is_a_symlink_does_not_count(box, tmp_path, spec):
    """Catches: app code planting the marker as a link to skip, or redirect, the sharing."""
    installer = _recoverable(box, tmp_path, spec)
    target = tmp_path / "elsewhere"
    target.write_text("")
    _seal(installer.venv_dir)  # 4.4: venvs aren't shared (the sealed marker: test_seal_venv_4_4)
    for tree in (installer.app_dir,):
        os.symlink(target, os.path.join(tree, MARKER))
    _recover(installer, spec)
    assert box.index(f"sudo chgrp -hR cloudgpu-app {installer.app_dir}") >= 0


def test_a_walk_that_fails_leaves_no_marker(monkeypatch, tmp_path):
    """Catches: a tree marked shared when its walk stopped part way, so it is never walked again."""
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[:3] == ["sudo", "chmod", "-R"]:
            raise RuntimeError("chmod: interrupted")

    monkeypatch.setattr(service, "run", run)
    with pytest.raises(RuntimeError):
        service.migrate_ownership([str(tmp_path)])
    assert not [c for c in calls if c[:2] == ["sudo", "install"]], calls


def test_migrate_ownership_skips_only_the_marked_tree(monkeypatch, tmp_path):
    """Catches: one marked tree making migrate_ownership skip the others it was given."""
    calls = []
    monkeypatch.setattr(service, "run", lambda cmd, **k: calls.append(cmd))
    marked, unmarked = tmp_path / "marked", tmp_path / "unmarked"
    marked.mkdir(), unmarked.mkdir()
    _mark(marked)
    service.migrate_ownership([str(marked), str(unmarked)])
    assert not [c for c in calls if str(marked) in " ".join(c)], calls
    assert ["sudo", "chgrp", "-hR", "cloudgpu-app", str(unmarked)] in calls
    assert calls[-1] == ["sudo", "install", "-m", "644", "-g", "cloudgpu-app", "/dev/null",
                         str(unmarked / MARKER)]


def test_the_marker_alone_is_not_an_install(tmp_path):
    """Catches: a restored app dir with only the marker beside the restored files taken as installed."""
    app_dir = tmp_path / "comfyui"
    (app_dir / "output").mkdir(parents=True)
    _mark(app_dir)
    assert needs_clone(str(app_dir), frozenset({"output"})) is True


# (c)
STEP_DONE = re.compile(r"^Step (\d)/8 done in (\d+m\d\ds|\d+s)\.$")


def test_up_says_how_long_each_step_took(tmp_path):
    """Catches: an `up` whose output can't show where its time went."""
    with FakeLambda() as fake:
        result = _up(fake, tmp_path, "reused", shim_env=RECORDED_ENV)
    assert result.returncode == 0, result.output
    lines = [line.strip() for line in result.output.splitlines()]
    done = [int(m.group(1)) for m in map(STEP_DONE.match, lines) if m]
    assert done == list(range(1, 9)), result.output
    for n in range(1, 9):
        started = next(i for i, l in enumerate(lines) if l.startswith(f"Step {n}/8: "))
        finished = lines.index(next(l for l in lines if l.startswith(f"Step {n}/8 done in")))
        assert started < finished, result.output
        if n < 8:
            assert finished < next(i for i, l in enumerate(lines) if l.startswith(f"Step {n + 1}/8: "))


def test_a_step_that_stops_up_says_how_long_it_ran(tmp_path, report):
    """Catches: the slow step that failed being the one step with no time."""
    _profile(tmp_path, "gen", ["comfyui", "ai-toolkit"])
    dead = report({"comfyui": DEAD["inactive"], "ai-toolkit": DEAD["inactive"]})
    with FakeLambda() as fake:
        result = _up(fake, tmp_path, "fresh", config_extra=GEN,
                     shim_env={**RECORDED_ENV, "FAKE_SHIM_VERIFY": dead})
    assert result.returncode != 0, result.output
    assert re.search(r"^Step 7/8 stopped after \d+s\.$", result.output, re.M), result.output
    assert "Step 7/8 done in" not in result.output
