"""`up` restarts a running service only when something it was started from changed (plan item 2.4).

Every `up` used to restart every app, and systemd then stopped whatever the service had started: a
training job, an image being generated.

The remote commands `up` runs (`recover`, then `restart-services` after provisioning) run here for
real, in-process, with the filesystem, the instance's own disk and the repos in temp dirs. First on
PATH are a fake sudo, which runs `sudo -u` steps and does file operations only inside the temp dir,
and a fake systemctl that keeps each unit's state in files and logs what it was told. Which ssh
commands `up` sends, and in what order, is tests/test_up_sequence_2_2.py's; the last part here has
`provision`'s. No network, instance, real sudo or real systemctl.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cloudgpu.remote import __main__ as remote_main
from cloudgpu.remote import instance, service
from cloudgpu.remote.apps import aitoolkit, comfyui
from cloudgpu.remote.apps.aitoolkit import AIToolkitInstaller
from cloudgpu.remote.apps.comfyui import ComfyUIInstaller
from cloudgpu.remote.pins import Pin
from cloudgpu.remote.state import State
from tests.conftest import seal_test_venv
from tests.fake_lambda import FakeLambda, run_cloudgpu

APPS = ["comfyui", "ai-toolkit"]

FAKE_SUDO = """#!/bin/bash
S={root}
inside() {{ case "$1" in "$S"/*) return 0 ;; *) return 1 ;; esac; }}
last="${{@: -1}}"
case "$1" in
  -n|-H|-u) while [ "$1" != -- ]; do shift; done; shift; HOME="$S/home" exec "$@" ;;
  systemctl) exec "$@" ;;
  rm) inside "$last" && exec "$@"; exit 0 ;;
  install)
    inside "$last" || exit 0
    [ "$2" = -d ] && exec mkdir -p "$last"
    [ -e "$S/record-cannot-be-written" ] && [[ "$last" = */started-from/* ]] && exit 1
    exec cp "${{@: -2:1}}" "$last" ;;
esac
exit 0
"""

# A unit's state is a file: absent (never started), or active/failed/inactive. "<unit>.loops": its
# process keeps dying, so systemd counts another restart each time it is asked.
FAKE_SYSTEMCTL = """#!/bin/bash
U={root}/units; mkdir -p "$U"
unit="${{@: -1}}"
state() {{ cat "$U/$unit.state" 2>/dev/null || echo inactive; }}
start() {{ echo active > "$U/$unit.state"; }}
case "$1" in
  is-active) state ;;
  show)
    n=$(cat "$U/$unit.n" 2>/dev/null || echo 0)
    [ -e "$U/$unit.loops" ] && n=$((n+1)) && echo $n > "$U/$unit.n"
    sub=dead; [ "$(state)" = active ] && sub=running
    printf 'ActiveState=%s\\nSubState=%s\\nNRestarts=%s\\n' "$(state)" $sub "$n" ;;
  restart) echo "restart $unit" >> "$U/log"; start ;;
  stop) echo "stop $unit" >> "$U/log"; echo inactive > "$U/$unit.state" ;;
  enable) if [ "$2" = --now ] && [ "$(state)" != active ]; then echo "start $unit" >> "$U/log"; start; fi ;;
esac
exit 0
"""


def _executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo: Path, text: str, name: str = "main.py") -> str:
    """A new commit in ``repo`` (made if it isn't there); returns its sha."""
    if not (repo / ".git").exists():
        repo.mkdir(parents=True, exist_ok=True)
        _git(repo, "init", "-q", "-b", "main")
    (repo / name).write_text(text)
    _git(repo, "add", name)
    _git(repo, "commit", "-q", "-m", text)
    return _git(repo, "rev-parse", "HEAD")


def _package(venv: str, name: str, version: str, git_commit: str | None = None) -> None:
    [site] = Path(venv).glob("lib/python*/site-packages")
    for old in site.glob(f"{name}-*.dist-info"):
        shutil.rmtree(old)
    info = site / f"{name}-{version}.dist-info"
    info.mkdir()
    if git_commit:
        (info / "direct_url.json").write_text(json.dumps(
            {"url": "https://github.com/x/y", "vcs_info": {"vcs": "git", "commit_id": git_commit}}))


def _fill_venv(venv: str) -> None:
    Path(venv, "lib", "python3.10", "site-packages").mkdir(parents=True)
    Path(venv, "bin").mkdir()
    _package(venv, "torch", "2.9.0")
    _package(venv, "diffusers", "0.36.0.dev0", git_commit="a" * 40)
    seal_test_venv(venv)


class Killed(BaseException):
    """The `up` died here (a lost connection, a Ctrl-C)."""


class Machine:
    """One instance, with both apps on its filesystem."""

    def __init__(self, root: Path, monkeypatch, capsys):
        self.root, self.monkeypatch, self.capsys = root, monkeypatch, capsys
        self.persistent = root / "nfs"
        state = State(str(self.persistent))
        state._ensure_dirs()
        self.comfy, self.toolkit = ComfyUIInstaller(state), AIToolkitInstaller(state)
        self.nodes = Path(self.comfy.app_dir, "custom_nodes")
        self.new_instance("one")

    @property
    def units(self) -> Path:
        return self.root / "units"

    def new_instance(self, name: str) -> None:
        """Another instance on the same filesystem: its own disk is empty and nothing runs."""
        marker = self.root / f"disk-{name}" / "cloudgpu" / "instance"
        marker.parent.mkdir(parents=True)
        marker.write_text("")
        self.monkeypatch.setattr(instance, "MARKER", str(marker))
        shutil.rmtree(self.units, ignore_errors=True)

    def record(self, app: str) -> Path:
        return Path(instance.MARKER).parent / "started-from" / f"{app}.json"

    def remote(self, *args: str) -> SimpleNamespace:
        """Run one remote command; what it told systemctl, printed and exited with."""
        log = self.units / "log"
        log.unlink(missing_ok=True)
        self.capsys.readouterr()
        self.monkeypatch.setattr(sys, "argv", ["remote", "--persistent-dir", str(self.persistent), *args])
        code = 0
        try:
            remote_main.main()
        except SystemExit as e:
            code = e.code or 0
        except Killed:
            code = "killed"
        return SimpleNamespace(code=code, did=log.read_text().splitlines() if log.exists() else [],
                               out=self.capsys.readouterr().err)

    def recover(self) -> SimpleNamespace:
        return self.remote("recover")

    def after_provisioning(self, *more: str) -> SimpleNamespace:
        return self.remote("restart-services", "--app", "comfyui", "--app", "ai-toolkit", *more)

    def dies(self, installer, method: str):
        """The next command is killed when it gets to ``method``."""
        def kill(*args, **kwargs):
            raise Killed
        m = pytest.MonkeyPatch()
        m.setattr(type(installer), method, kill)
        return m


@pytest.fixture
def machine(tmp_path, monkeypatch, capsys):
    root = tmp_path.resolve()
    _executable(root / "bin" / "sudo", FAKE_SUDO.format(root=root))
    _executable(root / "bin" / "systemctl", FAKE_SYSTEMCTL.format(root=root))
    (root / "home").mkdir()
    for key, value in {"HOME": str(root / "home"), "PATH": f"{root / 'bin'}{os.pathsep}{os.environ['PATH']}",
                       "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                       "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}.items():
        monkeypatch.setenv(key, value)
    # service.py's clock only: subprocess waits with time.sleep too, and would spin.
    monkeypatch.setattr(service, "time", SimpleNamespace(sleep=lambda seconds: None))
    m = Machine(root, monkeypatch, capsys)

    m.pins = {app: _commit(root / "upstream" / app, "one") for app in [*APPS, "comfyui-manager"]}
    for module in (comfyui, aitoolkit):
        monkeypatch.setattr(module, "get_pin", lambda app: Pin(app, str(root / "upstream" / app), m.pins[app]))
        monkeypatch.setattr(module, "check_torch_cuda", lambda venv: True)

    for installer in (m.comfy, m.toolkit):
        subprocess.run(["git", "clone", "-q", str(root / "upstream" / installer.name), installer.app_dir], check=True)
        _fill_venv(installer.venv_dir)
    subprocess.run(["git", "clone", "-q", str(root / "upstream" / "comfyui-manager"),
                    str(m.nodes / "ComfyUI-Manager")], check=True)
    _commit(m.nodes / "git-node", "one", "nodes.py")
    (m.nodes / "plain-node").mkdir()
    (m.nodes / "plain-node" / "__init__.py").write_text("one")
    (m.nodes / "single.py").write_text("one")

    ui = Path(m.toolkit.ui_dir)
    for d in (".next", "dist/cron", "node_modules"):
        (ui / d).mkdir(parents=True)
    (ui / "dist" / "cron" / "worker.js").write_text("")
    for tool in ("node", "npm"):
        _executable(Path(m.toolkit.node_bin, tool), "#!/bin/bash\nexit 0\n")
    m.comfy.save_record({"status": "installed"})
    m.toolkit.save_record({"status": "installed", "node_arch": m.toolkit._arch()})
    return m


@pytest.fixture
def running(machine):
    """Both apps up and recorded, as one `up` leaves them."""
    first = machine.recover()
    assert first.code == 0, first.out
    return machine


# --- (a) nothing changed --------------------------------------------------------------------------


def test_a_second_up_with_nothing_changed_leaves_both_services_running(running):
    """Catches: `up` killing a training job or a generation though nothing changed (the old behaviour)."""
    again = running.recover()
    assert again.code == 0, again.out
    assert again.did == [], again.out
    for app in APPS:
        assert f"Left {app} running: nothing it uses changed." in again.out
    assert "Restarting" not in again.out


def test_a_profile_that_changes_nothing_restarts_nothing(running):
    """Catches: provisioning restarting every app because it ran, not because it changed something."""
    running.recover()
    # What a profile whose files are all there does: puts its node at the commit it is at.
    _git(running.nodes / "git-node", "checkout", "-q", "--detach", "HEAD")
    after = running.after_provisioning()
    assert (after.code, after.did) == (0, []), after.out
    assert after.out.count("nothing it uses changed") == 2, after.out


# --- (b) one thing changed ------------------------------------------------------------------------


def _move_pin(m, app):
    m.pins[app] = _commit(m.root / "upstream" / app, "two")


def _other_unit(m):
    real = service.unit_text
    m.monkeypatch.setattr(service, "unit_text", lambda spec: real(spec) + (
        "# new\n" if spec["name"] == "comfyui" else ""))


def _other_script(m):
    real = ComfyUIInstaller._create_launch_script

    def create(self):
        real(self)
        with open(self.launch_script, "a") as f:
            f.write("# new\n")
    m.monkeypatch.setattr(ComfyUIInstaller, "_create_launch_script", create)


CHANGES = {
    "unit": (_other_unit, "comfyui", "its systemd unit changed"),
    "launch script": (_other_script, "comfyui", "its launch script changed"),
    "comfyui commit": (lambda m: _move_pin(m, "comfyui"), "comfyui", "its commit changed"),
    "ai-toolkit commit": (lambda m: _move_pin(m, "ai-toolkit"), "ai-toolkit", "its commit changed"),
    "package version": (lambda m: _package(m.comfy.venv_dir, "torch", "2.10.0"), "comfyui",
                        "package torch changed"),
    "package added": (lambda m: _package(m.comfy.venv_dir, "opencv", "4.0"), "comfyui", "package opencv was added"),
    "git package's commit": (lambda m: _package(m.toolkit.venv_dir, "diffusers", "0.36.0.dev0", "b" * 40),
                             "ai-toolkit", "package diffusers changed"),
    "node added": (lambda m: _commit(m.nodes / "new-node", "one", "nodes.py"), "comfyui",
                   "custom node new-node was added"),
    "node removed": (lambda m: shutil.rmtree(m.nodes / "git-node"), "comfyui",
                     "custom node git-node was removed"),
    "node disabled": (lambda m: (m.nodes / "git-node").rename(m.nodes / "git-node.disabled"), "comfyui",
                      "custom node git-node was removed"),
    "node at another commit": (lambda m: _commit(m.nodes / "git-node", "two", "nodes.py"), "comfyui",
                               "custom node git-node changed"),
    "node edited in its checkout": (lambda m: (m.nodes / "git-node" / "nodes.py").write_text("edited"), "comfyui",
                                    "custom node git-node changed"),
    "manager's pin": (lambda m: _move_pin(m, "comfyui-manager"), "comfyui", "custom node ComfyUI-Manager changed"),
    "plain node edited": (lambda m: (m.nodes / "plain-node" / "__init__.py").write_text("two"), "comfyui",
                          "custom node plain-node changed"),
    "single-file node edited": (lambda m: (m.nodes / "single.py").write_text("two"), "comfyui",
                                "custom node single.py changed"),
    "node whose commit can't be read": (lambda m: (m.nodes / "git-node" / ".git" / "HEAD").write_text("junk"),
                                        "comfyui", "custom node git-node couldn't be checked"),
}


@pytest.mark.parametrize("change, app, reason", CHANGES.values(), ids=CHANGES)
def test_one_change_restarts_that_app_once_and_says_why_first(running, change, app, reason):
    """Catches: a change `up` doesn't notice, the other app restarted with it, or no reason given."""
    change(running)
    up = running.recover()
    assert up.code == 0, up.out
    assert up.did == [f"restart {app}"], up.out
    why = up.out.index(f"Restarting {app}: {reason}")
    assert why < up.out.index(f"Service '{app}' enabled and started"), up.out
    [other] = [a for a in APPS if a != app]
    assert f"Left {other} running" in up.out, up.out
    if "couldn't" not in reason:  # what can't be told restarts every time
        assert running.recover().did == [], "restarted again for the same change"


@pytest.mark.parametrize("change", ["package version", "node added", "node at another commit"])
def test_what_a_profile_changed_restarts_only_its_app_after_provisioning(running, change):
    """Catches: a new custom node or package not loaded after provisioning, or restarting ai-toolkit."""
    running.recover()
    apply, app, reason = CHANGES[change]
    apply(running)
    after = running.after_provisioning()
    assert (after.code, after.did) == (0, [f"restart {app}"]), after.out
    assert f"Restarting {app}: {reason}" in after.out
    assert running.recover().did == []


# --- (c) what the apps write while running --------------------------------------------------------


def test_what_comfyui_writes_inside_its_nodes_is_not_a_change(running):
    """Catches: __pycache__, caches or settings written by the running app restarting it every `up`."""
    for node in ("git-node", "plain-node", "ComfyUI-Manager"):
        d = running.nodes / node
        for path in ("__pycache__/nodes.cpython-310.pyc", ".cache/list.json", "cache.json", "config.ini"):
            (d / path).parent.mkdir(exist_ok=True)
            (d / path).write_text("written while running")
    for path in ("__pycache__/single.cpython-310.pyc", ".cache/x.json", "notes.txt"):
        (running.nodes / path).parent.mkdir(exist_ok=True)
        (running.nodes / path).write_text("written while running")
    up = running.recover()
    assert (up.code, up.did) == (0, []), up.out


# --- (d) the record -------------------------------------------------------------------------------


@pytest.mark.parametrize("text", [None, "", "{not json", "[]", '"x"', "{}", '{"version": 1}', "[" * 100_000],
                         ids=["missing", "empty", "not json", "list", "string", "no keys", "few keys", "deep"])
def test_without_a_usable_record_the_service_restarts_and_gets_one(running, text):
    """Catches: an unusable record failing `up`, or being taken for "unchanged"."""
    good = running.record("comfyui").read_text()
    running.record("comfyui").unlink()
    if text is not None:
        running.record("comfyui").write_text(text)
    up = running.recover()
    assert (up.code, up.did) == (0, ["restart comfyui"]), up.out
    assert "Restarting comfyui: there is no usable record of what it was started from" in up.out
    assert running.record("comfyui").read_text() == good
    assert running.recover().did == []


def test_an_unreadable_record_means_restart(running):
    """Catches: a permission error on the record stopping `up`."""
    path = running.record("comfyui")
    path.unlink()
    path.mkdir()  # can't be opened as a file, whoever asks
    up = running.recover()
    assert "restart comfyui" in up.did and "restart ai-toolkit" not in up.did, up.out


def test_a_record_that_cannot_be_written_only_warns(machine):
    """Catches: `up` failing over a service that is up, or leaving an old record behind."""
    (machine.root / "record-cannot-be-written").touch()
    up = machine.recover()
    assert up.code == 0, up.out
    assert "Couldn't record what 'comfyui' was started from" in up.out
    assert not machine.record("comfyui").exists()
    assert machine.recover().did == ["restart comfyui", "restart ai-toolkit"]


def test_the_record_is_roots_and_on_the_instances_own_disk(monkeypatch):
    """Catches: a record cloudgpu-app could write, or one that travels with the filesystem."""
    from cloudgpu.remote import started_from
    monkeypatch.setattr(instance, "MARKER", instance.REAL_MARKER)
    assert started_from.record_path("comfyui") == "/var/lib/cloudgpu/started-from/comfyui.json"
    calls = []
    started_from.save("comfyui", {}, run=calls.append)
    assert [c[:2] for c in calls] == [["sudo", "install"]] * 2
    for c in calls:
        assert c[c.index("-o") + 1] == "root" and c[c.index("-g") + 1] == "root"
        assert c[c.index("-m") + 1] in ("755", "644")


# --- (e) an `up` that changed something and died before the restart --------------------------------


def test_a_node_changed_by_an_up_that_died_restarts_next_time(running):
    """Catches: provisioning killed after it moved a node, and the next `up` calling it unchanged."""
    running.recover()
    _commit(running.nodes / "git-node", "two", "nodes.py")  # and killed: no restart-services
    up = running.recover()
    assert up.did == ["restart comfyui"], up.out


def test_a_pin_moved_by_an_up_that_died_and_moved_back_still_restarts(running):
    """Catches: comparing only after this `up` put things back. systemd may have restarted the
    service on the other commit in between."""
    before = dict(running.pins)
    _move_pin(running, "comfyui")
    kill = running.dies(running.comfy, "_create_launch_script")
    assert running.recover().code == "killed"
    kill.undo()
    running.pins = before
    up = running.recover()
    assert up.did == ["restart comfyui"], up.out
    assert "Restarting comfyui: its commit changed" in up.out


@pytest.mark.parametrize("broken", [".next", "node_modules"])
def test_a_ui_rebuilt_by_an_up_that_died_restarts_next_time(running, broken):
    """Catches: ai-toolkit left serving a UI whose files were replaced under it."""
    ui = Path(running.toolkit.ui_dir)
    shutil.rmtree(ui / broken)
    kill = running.dies(running.toolkit, "_create_launch_script")
    assert running.recover().code == "killed"
    kill.undo()
    (ui / broken).mkdir()  # the build had finished
    up = running.recover()
    assert up.did == ["restart ai-toolkit"], up.out


def test_node_reinstalled_by_an_up_that_died_restarts_next_time(running):
    """Catches: ai-toolkit left running from a Node.js that was replaced."""
    m = pytest.MonkeyPatch()
    works = iter([False, True])
    m.setattr(AIToolkitInstaller, "_node_works", lambda self: next(works, True))
    m.setattr(aitoolkit, "run", lambda cmd, **k: SimpleNamespace(stdout="v0", returncode=0) if cmd[0] != "curl"
              else Path(cmd[-1]).write_text(""))
    kill = running.dies(running.toolkit, "_create_launch_script")
    assert running.recover().code == "killed"
    kill.undo(), m.undo()
    assert running.recover().did == ["restart ai-toolkit"]


@pytest.mark.parametrize("app", APPS)
@pytest.mark.parametrize("died", [False, True], ids=["finished", "died"])
def test_a_venv_recreated_with_the_same_packages_restarts(running, app, died):
    """Catches: a service left running from its deleted venv because the package lists match."""
    installer = running.comfy if app == "comfyui" else running.toolkit
    m = pytest.MonkeyPatch()
    m.setattr(comfyui, "create_venv", lambda venv, **k: _fill_venv(venv))
    m.setattr(ComfyUIInstaller, "_choose_lock", lambda self: "a lock")
    m.setattr(ComfyUIInstaller, "_install_lock", lambda self, lock: None)
    m.setattr(AIToolkitInstaller, "_create_venv", lambda self: _fill_venv(self.venv_dir))
    m.setattr(AIToolkitInstaller, "_fill_new_venv", lambda self: None)
    shutil.rmtree(installer.venv_dir)
    if died:
        kill = running.dies(installer, "_create_launch_script")
        assert running.recover().code == "killed"
        kill.undo()
    up = running.recover()
    m.undo()
    assert up.did == [f"restart {app}"], up.out
    if not died:
        assert f"Restarting {app}: its venv was rebuilt" in up.out
    assert running.recover().did == []


def test_an_up_that_died_after_the_restart_before_it_was_confirmed_restarts_again(running):
    """Catches: the old record surviving a start nobody confirmed."""
    _commit(running.nodes / "git-node", "two", "nodes.py")
    m = pytest.MonkeyPatch()
    m.setattr(service, "confirm_running", lambda name: (_ for _ in ()).throw(Killed()))
    assert running.recover().code == "killed"
    m.undo()
    assert not running.record("comfyui").exists()
    assert running.recover().did == ["restart comfyui"]


# --- (f) not healthy ------------------------------------------------------------------------------


@pytest.mark.parametrize("state", ["inactive", "failed"])
def test_a_service_that_is_down_is_started_not_restarted(running, state):
    """Catches: a down service left down because nothing changed, or its start worded as a restart."""
    (running.units / "comfyui.state").write_text(state)
    up = running.recover()
    assert (up.code, up.did) == (0, ["start comfyui"]), up.out
    assert "Starting comfyui: it wasn't running." in up.out and "Restarting" not in up.out


def test_a_crash_looping_service_is_restarted_and_fails_up_if_it_goes_on(running):
    """Catches: "active" between two crashes taken as healthy; a record kept for a service that is down."""
    (running.units / "comfyui.loops").touch()
    up = running.recover()
    assert up.did == ["restart comfyui"], up.out
    assert "Restarting comfyui: it isn't staying up (active/running, restarts: 1 in 10s)" in up.out
    assert up.code == 1 and "Service 'comfyui' didn't stay up" in up.out
    assert not running.record("comfyui").exists()
    (running.units / "comfyui.loops").unlink()
    assert running.recover().code == 0 and running.record("comfyui").exists()


def test_a_service_that_does_not_stay_up_after_provisioning_fails_the_command(running):
    """Catches: restart-services exiting 0, so that `up` skips the settle over a dead service."""
    (running.units / "comfyui.loops").touch()
    after = running.after_provisioning()
    assert after.code == 1, after.out
    assert "Left ai-toolkit running" in after.out  # it went on to the next app


# --- (g) `cloudgpu provision` ---------------------------------------------------------------------


@pytest.mark.parametrize("changed", [False, True], ids=["nothing changed", "a node changed"])
def test_provision_restarts_its_apps_once_and_the_next_up_restarts_nothing(running, changed):
    """Catches: `provision` no longer restarting, restarting twice, or leaving no record behind."""
    if changed:
        _commit(running.nodes / "git-node", "two", "nodes.py")
    recovery = running.remote("recover", "--restart-later", "comfyui")
    assert (recovery.code, recovery.did) == (0, []), recovery.out
    forced = running.remote("restart-services", "--app", "comfyui", "--always")
    assert (forced.code, forced.did) == (0, ["restart comfyui"]), forced.out
    assert "Restarting comfyui: `cloudgpu provision` always restarts its apps" in forced.out
    up = running.recover()
    assert (up.code, up.did) == (0, []), up.out


def test_provision_that_died_before_its_restart_restarts_on_the_next_up(running):
    """Catches: a restart put off for `provision` and then never made."""
    _commit(running.nodes / "git-node", "two", "nodes.py")
    running.remote("recover", "--restart-later", "comfyui")
    assert running.recover().did == ["restart comfyui"]


def _provision(tmp_path, **shim):
    d = tmp_path / "profiles" / "gen"
    d.mkdir(parents=True)
    (d / "cloudgpu.toml").write_text('apps = ["comfyui"]\n')
    (d / "provision.py").write_text("print('provisioned')\n")
    recorded = {a: {"status": "installed"} for a in APPS}
    with FakeLambda() as fake:
        return run_cloudgpu(fake, tmp_path, ["provision", "-C", "box", "-P", "gen"],
                            state={"instance_id": fake.add_instance(), "host": "ubuntu@h",
                                   "persistent_dir": "/lambda/nfs/box-fs"},
                            shim_env={"FAKE_SHIM_APPS": json.dumps(recorded), **shim})


def test_provision_sends_one_unconditional_restart_for_its_own_apps(tmp_path):
    """Catches: `provision` using `up`'s comparison, or restarting an app its profile doesn't use."""
    result = _provision(tmp_path)
    assert result.returncode == 0, result.output
    sent = [c["command"].split(" /lambda/nfs/box-fs ")[-1] for c in result.shim_calls
            if " recover" in c.get("command", "") or " restart-services " in c.get("command", "")]
    assert [s.split("--persistent-dir")[-1].strip() for s in sent] == [
        "recover --restart-later comfyui", "restart-services --app comfyui --always"], result.output


def test_provision_fails_if_its_service_does_not_come_back(tmp_path):
    """Catches: "Provisioned" and exit 0 over a dead service, now recovery no longer tries it first."""
    result = _provision(tmp_path, FAKE_SHIM_FAIL_ON="restart-services")
    assert result.returncode == 1, result.output
    assert "not every service of comfyui is confirmed running" in " ".join(result.output.split())
    assert result.state["provisioned_profiles"] == ["gen"]


# --- (h) a new instance ---------------------------------------------------------------------------


def test_a_new_instance_starts_every_service_whatever_the_last_one_recorded(running):
    """Catches: the record kept on the filesystem, so a new instance trusts the old one's."""
    running.new_instance("two")
    assert not running.record("comfyui").exists()
    up = running.recover()
    assert (up.code, up.did) == (0, ["start comfyui", "start ai-toolkit"]), up.out
