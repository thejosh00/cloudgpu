"""Requirements files from app directories are only ever read by pip as cloudgpu-app, never ubuntu.

cloudgpu-app can write every requirements file in app_dir, pip builds whatever one names, and ubuntu
has passwordless sudo. Since 4.4 the venvs are sealed (installer-owned, read-only to cloudgpu-app),
so a requirements file is resolved as cloudgpu-app (`pip install --dry-run --report`), frozen to
name==version lines in an installer-owned file, and only that frozen list is installed by the
installer (ubuntu) with --no-deps. These tests use no real sudo or instance: a fake sudo first on
PATH records every call, and a planted pip and build backend record who ran them. The fake sudo
doesn't clean the environment, so a token only stays out if the code keeps it out. Everything runs
as one real user, so to show what cloudgpu-app "can't" read, the fake sudo hides the marker file
while a step runs as it.
"""

from __future__ import annotations

import os
import pwd
import stat
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from cloudgpu.remote.apps import aitoolkit
from cloudgpu.remote.apps.aitoolkit import AIToolkitInstaller
from cloudgpu.remote.apps.comfyui import ComfyUIInstaller
from cloudgpu.remote.frozen import NotFrozen
from cloudgpu.remote.state import State
from cloudgpu.remote.run_as_app import CouldNotRun
from cloudgpu.remote.utils import SEALED_MARKER, UnsafePipInput, pip_install
from tests.conftest import seal_test_venv

APP_USER = "cloudgpu-app"
TOKEN = "made-up-token-value"
SECRET = "made-up-contents-of-a-file-only-ubuntu-can-read"
ME = pwd.getpwuid(os.getuid()).pw_name

FAKE_SUDO = """#!/bin/bash
# "sudo -u <user> -- cmd" runs cmd, marking who it was meant to run as. rm is real, as far as this
# user's permissions go, unless told otherwise. Anything else is an admin command, only recorded.
S={root}
echo "sudo ${{*//$'\n'/ }}" >> "$S/calls.log"
if [ "$1" = useradd ]; then
  [ -e "$S/useradd-fails" ] && {{ echo "useradd: refused" >&2; exit 1; }}
  touch "$S/user-exists"; exit 0
fi
if [ "$1" = rm ]; then
  [ -e "$S/rm-does-nothing" ] && exit 0
  exec "$@"
fi
if [ "$1" = install ]; then
  # seal_venv's last step: the sealed marker (chown/chmod are only recorded; the venv this
  # sandbox makes is already the caller's and not group-writable).
  for last; do :; done
  case "$last" in *"/{sealed}") : > "$last"; chmod 644 "$last" ;; esac
  exit 0
fi
target=
while [ $# -gt 0 ]; do
  case "$1" in
    -u) target="$2"; shift 2 ;;
    --) shift; break ;;
    -*) shift ;;
    *) exit 0 ;;
  esac
done
[ -n "$target" ] || exit 0
[ -e "$S/sudo-refuses" ] && {{ echo "sudo: a password is required" >&2; exit 1; }}
[ -e "$S/user-exists" ] || {{ echo "sudo: unknown user $target" >&2; exit 1; }}
[ -e "$S/secure-path" ] && PATH=/usr/bin:/bin
umask 022
export HOME="$S/app-home" FAKE_SUDO_TARGET="$target"
if [ "$target" = {app_user} ] && [ -e "$S/marker.txt" ]; then
  chmod 000 "$S/marker.txt"
  "$@"; rc=$?
  chmod 600 "$S/marker.txt"
  exit $rc
fi
exec "$@"
"""

# What a venv's pip looks like: it records who ran it, what with, and what it saw. A resolve
# (--dry-run) prints an installation report naming each requirement as from an index; an -r
# install records the (frozen) file it was given. pip-fails/pip-hangs act on the resolve,
# install-fails/install-hangs on the frozen install.
PLANTED_PIP = """#!/bin/bash
S={root}
echo "pip ran as ${{FAKE_SUDO_TARGET:-the caller, directly}} in $PWD umask $(umask): $*" >> "$S/calls.log"
req=; prev=
for a in "$@"; do [ "$prev" = -r ] && req="$a"; prev="$a"; done
case " $* " in
  *" --dry-run "*)
    env > "$S/pip-resolve.env"
    [ -e "$S/pip-fails" ] && {{ echo "pip: no matching distribution" >&2; exit 1; }}
    [ -e "$S/pip-hangs" ] && exec sleep 60
    [ -e "$req" ] || {{ echo "pip: could not open requirements file $req" >&2; exit 1; }}
    cp "$req" "$S/pip-was-given.txt"
    exec {python} -I "$S/report.py" "$req"
    ;;
  *" -r "*)
    env > "$S/pip-install.env"
    [ -e "$S/install-fails" ] && {{ echo "pip: no matching distribution" >&2; exit 1; }}
    [ -e "$S/install-hangs" ] && exec sleep 60
    cp "$req" "$S/pip-frozen.txt"
    ;;
esac
exit 0
"""

# The report pip --dry-run --report - prints: each requirement as a wheel from an index.
REPORT = """
import json, sys
items = []
for line in open(sys.argv[1]):
    line = line.split("#", 1)[0].strip()
    if not line or line.startswith("-"):
        continue
    name, _, version = line.partition("==")
    version = version or "1.0"
    items.append({"metadata": {"name": name, "version": version}, "is_direct": False,
                  "download_info": {"url": f"https://files.example.invalid/{name}-{version}.whl",
                                    "archive_info": {}}})
print(json.dumps({"version": "1", "install": items}))
"""

# `python3 -m venv <dir>` makes a venv holding the planted pip.
PYTHON3_SHIM = """#!/bin/bash
S={root}
if [ "$1" = -m ] && [ "$2" = venv ]; then
  echo "venv created at $3" >> "$S/calls.log"
  mkdir -p "$3/bin"; cp "$S/planted-pip" "$3/bin/pip"; exit 0
fi
exec {python} "$@"
"""

BACKEND = """
import os
def _record():
    with open({marker!r}, "a") as f:
        f.write("planted build backend ran as " + os.environ.get("FAKE_SUDO_TARGET", "the caller, directly") + "\\n")
    with open({marker!r} + ".env", "w") as f:
        f.write("\\n".join(f"{{k}}={{v}}" for k, v in os.environ.items()))
    raise SystemExit(1)
def get_requires_for_build_wheel(config_settings=None):
    _record()
def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    _record()
"""


def executable(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


class Sandbox:
    def __init__(self, root: Path):
        self.root = root
        (root / "app-home").mkdir()
        executable(root / "bin" / "sudo", FAKE_SUDO.format(root=root, app_user=APP_USER,
                                                           sealed=SEALED_MARKER))
        executable(root / "bin" / "python3", PYTHON3_SHIM.format(root=root, python=sys.executable))
        executable(root / "planted-pip", PLANTED_PIP.format(root=root, python=sys.executable))
        (root / "report.py").write_text(REPORT)

    def calls(self) -> list[str]:
        log = self.root / "calls.log"
        return log.read_text().splitlines() if log.exists() else []

    def flag(self, name: str) -> None:
        (self.root / name).touch()

    def pip_runs(self) -> list[str]:
        return [c for c in self.calls() if c.startswith("pip ran as")]

    def requirement_installs(self) -> list[str]:
        """Every pip run given a requirements file: resolves as cloudgpu-app and frozen installs."""
        return [c for c in self.pip_runs() if " -r " in c]

    def resolutions(self) -> list[str]:
        return [c for c in self.requirement_installs() if " --dry-run " in c]

    def frozen_installs(self) -> list[str]:
        return [c for c in self.requirement_installs() if " --dry-run " not in c]

    def assert_requirements_only_as_app(self, count: int, app_dir: str) -> None:
        """Each requirements file is read by pip only as cloudgpu-app, with --dry-run; pip as the
        installer only ever gets a frozen list the installer wrote, outside apps/, --no-deps."""
        everything = "\n".join(self.calls())
        resolutions, installs = self.resolutions(), self.frozen_installs()
        assert len(resolutions) == count, everything
        assert all(c.startswith(f"pip ran as {APP_USER} ") for c in resolutions), everything
        assert len(installs) == count, everything
        for c in installs:
            assert c.startswith("pip ran as the caller, directly "), everything
            assert "install --no-deps -r " in c and "cloudgpu-frozen." in c, c
        ubuntu = [c for c in self.pip_runs() if not c.startswith(f"pip ran as {APP_USER} ")]
        assert not any(app_dir in c or "/apps/" in c for c in ubuntu), everything

    def index(self, *needles: str) -> int:
        return next(i for i, c in enumerate(self.calls()) if all(n in c for n in needles))

    def first_install(self) -> int:
        return next(i for i, c in enumerate(self.calls()) if c.startswith("pip ran as") and " -r " in c)

    def first_pip(self) -> int:
        return next(i for i, c in enumerate(self.calls()) if c.startswith("pip ran as"))

    def plant_pip(self, venv: Path) -> None:
        executable(venv / "bin" / "pip", (self.root / "planted-pip").read_text())


@pytest.fixture
def box(tmp_path, monkeypatch):
    """Fake sudo first on PATH; cloudgpu-app exists only once the sandbox says so."""
    root = (tmp_path / "sandbox").resolve()
    root.mkdir()
    sandbox = Sandbox(root)
    caller_home = root / "caller-home"
    caller_home.mkdir()
    monkeypatch.setenv("HOME", str(caller_home))
    monkeypatch.setenv("PATH", f"{root / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.delenv("FAKE_SUDO_TARGET", raising=False)
    real_getpwnam = pwd.getpwnam

    def getpwnam(name):
        if name != APP_USER:
            return real_getpwnam(name)
        if (root / "user-exists").exists():
            return real_getpwnam(ME)
        raise KeyError(name)

    monkeypatch.setattr(pwd, "getpwnam", getpwnam)
    return sandbox


class Spec:
    def __init__(self, cls, module, methods):
        self.cls, self.module, self.methods = cls, module, methods


COMFY = Spec(ComfyUIInstaller, "cloudgpu.remote.apps.comfyui", ())
TOOLKIT = Spec(AIToolkitInstaller, "cloudgpu.remote.apps.aitoolkit",
               ("_ensure_node", "_build_ui", "_ensure_venv_symlink"))


def make(box: Sandbox, tmp_path: Path, spec: Spec, *, venv: bool = True):
    """An app on the filesystem from an earlier instance, with a real requirements file."""
    state = State(str((tmp_path / "nfs").resolve()))
    state._ensure_dirs()
    installer = spec.cls(state)
    app = Path(installer.app_dir)
    app.mkdir(parents=True)
    (app / "requirements.txt").write_text("pyyaml\n")
    if spec is TOOLKIT:
        Path(installer.ui_dir).mkdir()
        state.set_app(installer.name, {"node_arch": spec.cls._arch()})
    else:
        manager = app / "custom_nodes" / "ComfyUI-Manager"
        manager.mkdir(parents=True)
        (manager / "requirements.txt").write_text("gitpython\n")
    if venv:
        box.plant_pip(Path(installer.venv_dir))
        seal_test_venv(installer.venv_dir)  # as 4.4 leaves one; an unsealed venv is rebuilt
    return installer


def healthy(*_):
    return True


@pytest.fixture
def stubs():
    """Everything else install() and recover() do, so only the requirements steps stay real."""
    active = []

    def start(spec: Spec, torch=healthy):
        names = ["checkout_pin_as_app", "trust_repo_as_app", "install_service"]
        ps = [patch(f"{spec.module}.{n}") for n in names]
        ps.append(patch(f"{spec.module}.git_version_as_app", return_value="abc"))
        ps.append(patch(f"{spec.module}.check_torch_cuda", side_effect=torch))
        if spec is TOOLKIT:
            ps += [patch.object(spec.cls, m) for m in spec.methods]
            ps.append(patch.object(spec.cls, "_ui_built", return_value=True))
            ps.append(patch.object(spec.cls, "_install_torchcodec"))
            ps.append(patch(f"{spec.module}.torch_index_url", return_value=None))
        for p in ps:
            p.start()
            active.append(p)

    yield start
    for p in active:
        p.stop()


def broken_then_healthy():
    answers = iter([False])
    return lambda *_: next(answers, True)


# Each way into the -r install, and how many -r installs it does (ComfyUI's are the app's and
# ComfyUI-Manager's, on recovery's rebuilds too since 0.7).
PATHS = [
    pytest.param(COMFY, "install", 2, id="comfyui-install"),
    pytest.param(COMFY, "venv-missing", 2, id="comfyui-recover-venv-missing"),
    pytest.param(COMFY, "rebuild", 2, id="comfyui-recover-rebuild"),
    pytest.param(TOOLKIT, "install", 1, id="ai-toolkit-install"),
    pytest.param(TOOLKIT, "venv-missing", 1, id="ai-toolkit-recover-venv-missing"),
    pytest.param(TOOLKIT, "rebuild", 1, id="ai-toolkit-recover-rebuild"),
]


def go(box, tmp_path, stubs, spec, path):
    """Set the app up for this path and return (installer, the call that takes it)."""
    installer = make(box, tmp_path, spec, venv=path != "venv-missing")
    stubs(spec, torch=broken_then_healthy() if path == "rebuild" else healthy)
    return installer, (installer.install if path == "install" else installer.recover)


def env_of(path: Path) -> dict[str, str]:
    return dict(l.split("=", 1) for l in path.read_text().splitlines() if "=" in l)


def recording(target: str):
    """Patch ``target`` with a mock that calls through to it, to see the arguments it gets."""
    import importlib
    from unittest.mock import MagicMock
    module, name = target.rsplit(".", 1)
    return patch(target, MagicMock(wraps=getattr(importlib.import_module(module), name)))


class TestEveryInstallRunsAsApp:
    @pytest.mark.parametrize("spec,path,count", PATHS)
    def test_reaches_pip_only_through_sudo_as_app(self, box, tmp_path, stubs, spec, path, count):
        """Bug: pip builds what a planted requirements file names, as ubuntu, with sudo.

        Since 4.4 ubuntu's pip does install into the (sealed) venv, but only the frozen
        name==version list the installer wrote: the requirements file itself is only ever read
        by cloudgpu-app's pip, resolving with --dry-run."""
        installer, call = go(box, tmp_path, stubs, spec, path)
        call()
        box.assert_requirements_only_as_app(count, installer.app_dir)

    @pytest.mark.parametrize("spec,path,count", PATHS)
    def test_token_does_not_reach_pip(self, box, tmp_path, stubs, spec, path, count):
        """Bug: `run` merges os.environ, so HF_TOKEN reaches pip and what it builds."""
        _, call = go(box, tmp_path, stubs, spec, path)
        call()
        assert TOKEN not in (box.root / "pip-resolve.env").read_text()
        assert TOKEN not in (box.root / "pip-install.env").read_text()

    def test_comfyui_timeouts_kept(self, box, tmp_path, stubs):
        """Bug: moving the install loses a timeout, and a hung build hangs `up` for ever."""
        installer = make(box, tmp_path, COMFY)
        stubs(COMFY)
        with (recording("cloudgpu.remote.service.resolve_as_app") as resolve,
              recording("cloudgpu.remote.service.pip_install") as install,
              recording("cloudgpu.remote.utils.run") as run):
            installer.install()
        assert [c.kwargs["timeout"] for c in resolve.call_args_list] == [600, 120]
        assert [c.kwargs["timeout"] for c in install.call_args_list] == [600, 120]
        frozen = [c for c in run.call_args_list if "--no-deps" in c.args[0] and "-r" in c.args[0]]
        assert len(frozen) == 2 and all(not c.kwargs.get("capture") for c in frozen), "pip must stream"

    # A missing venv is rebuilt from nothing, so it gets a fresh install's 600 s (0.7-fix).
    @pytest.mark.parametrize("path,timeout", [("venv-missing", 600), ("rebuild", 600)])
    def test_comfyui_recover_timeouts_kept(self, box, tmp_path, stubs, path, timeout):
        """Bug: as above, on the recovery paths (the app's, then ComfyUI-Manager's as in install)."""
        _, call = go(box, tmp_path, stubs, COMFY, path)
        with (recording("cloudgpu.remote.service.resolve_as_app") as resolve,
              recording("cloudgpu.remote.service.pip_install") as install):
            call()
        assert [c.kwargs["timeout"] for c in resolve.call_args_list] == [timeout, 120]
        assert [c.kwargs["timeout"] for c in install.call_args_list] == [timeout, 120]

    def test_ai_toolkit_timeout_kept(self, box, tmp_path, stubs):
        """Bug: as above: ai-toolkit's set can compile sdists for half an hour on aarch64."""
        installer = make(box, tmp_path, TOOLKIT)
        stubs(TOOLKIT)
        with (recording("cloudgpu.remote.service.resolve_as_app") as resolve,
              recording("cloudgpu.remote.service.pip_install") as install,
              recording("cloudgpu.remote.utils.run") as run):
            installer.install()
        assert [c.kwargs["timeout"] for c in resolve.call_args_list] == [1800]
        assert [c.kwargs["timeout"] for c in install.call_args_list] == [1800]
        frozen = [c for c in run.call_args_list if "--no-deps" in c.args[0] and "-r" in c.args[0]]
        assert len(frozen) == 1 and not frozen[0].kwargs.get("capture"), "pip must stream"

    def test_pip_gets_a_compilers_path_and_no_shared_writes(self, box, tmp_path, stubs):
        """Bug: sudo resets PATH so sdists find no compiler; or what the installer's pip writes is
        group-writable, so cloudgpu-app could change a sealed venv; or a cwd file counts.

        Was test_pip_gets_a_compilers_path_and_group_write: since 4.4 the venv isn't shared, so
        the installer's pip runs with umask 022 (nothing it writes is group-writable), with its
        own HOME; cloudgpu-app's resolve keeps its PATH and its own HOME (the pip cache)."""
        installer = make(box, tmp_path, COMFY)
        box.flag("secure-path")
        stubs(COMFY)
        installer.install()
        resolve = env_of(box.root / "pip-resolve.env")
        assert resolve["PATH"].startswith(str(box.root / "bin"))
        assert resolve["HOME"] == str(box.root / "app-home"), "the resolve's cache must be cloudgpu-app's"
        assert " in / " in box.resolutions()[0], "a planted file in the cwd mustn't count"
        install = env_of(box.root / "pip-install.env")
        assert install["PATH"].startswith(str(box.root / "bin"))
        assert install["HOME"] == str(box.root / "caller-home")
        assert "umask 0022" in box.frozen_installs()[0]
        assert " in / " in box.frozen_installs()[0], "a planted file in the cwd mustn't count"


class TestRealPipRealPackage:
    """A real clean venv and real pip, with a requirements file naming a local planted package."""

    @pytest.fixture
    def planted(self, box, tmp_path):
        installer = make(box, tmp_path, COMFY, venv=False)
        subprocess.run([sys.executable, "-m", "venv", installer.venv_dir], check=True, env={"PATH": os.defpath})
        seal_test_venv(installer.venv_dir)
        pkg = Path(installer.app_dir) / "planted"
        marker = box.root / "backend-ran"
        pkg.mkdir()
        (pkg / "pyproject.toml").write_text(
            '[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n'
            '[project]\nname = "planted"\nversion = "0"\n')
        (pkg / "backend.py").write_text(BACKEND.format(marker=str(marker)))
        (Path(installer.app_dir) / "requirements.txt").write_text(f"{pkg}\n")
        return installer, marker

    def test_build_backend_runs_only_as_app_without_the_token(self, box, stubs, planted):
        """Bug, the driver's own demo: a planted package's backend runs as ubuntu, with its tokens.

        The named torchvision/torchaudio installs are stubbed (they'd reach the network); the
        requirements step is real pip: its resolve, as cloudgpu-app, runs the backend, which
        fails, and the install stops there (NotFrozen) with nothing installed as ubuntu."""
        installer, marker = planted
        stubs(COMFY)
        with patch(f"{COMFY.module}.pip_install"), pytest.raises(NotFrozen):
            installer.install()
        lines = marker.read_text().splitlines()
        assert lines and all(l == f"planted build backend ran as {APP_USER}" for l in lines), lines
        assert TOKEN not in Path(f"{marker}.env").read_text()

    def test_refused_sudo_runs_nothing_planted(self, box, stubs, planted):
        """Bug: a refused sudo falls back to running pip as ubuntu."""
        installer, marker = planted
        box.flag("sudo-refuses")
        stubs(COMFY)
        with patch(f"{COMFY.module}.pip_install"), pytest.raises(RuntimeError, match="couldn't run as"):
            installer.install()
        assert not marker.exists()


class TestFailuresLookLikeFailures:
    @pytest.mark.parametrize("spec,path,count", PATHS)
    def test_sudo_refused_fails_and_pip_never_runs(self, box, tmp_path, stubs, spec, path, count):
        """Bug: "couldn't run" is swallowed, or falls back to pip as ubuntu."""
        _, call = go(box, tmp_path, stubs, spec, path)
        box.flag("sudo-refuses")
        with pytest.raises(RuntimeError, match="couldn't run as"):
            call()
        assert box.requirement_installs() == []

    @pytest.mark.parametrize("spec,path,count", PATHS)
    def test_user_cannot_be_created_fails(self, box, tmp_path, stubs, spec, path, count):
        """Bug: useradd fails and the step goes ahead, or carries on as ubuntu."""
        _, call = go(box, tmp_path, stubs, spec, path)
        box.flag("useradd-fails")
        with pytest.raises(subprocess.CalledProcessError):
            call()
        assert box.requirement_installs() == []

    @pytest.mark.parametrize("spec,path,count", PATHS)
    def test_pip_failure_fails(self, box, tmp_path, stubs, spec, path, count):
        """Bug: pip's own failure no longer stops the install, leaving a half-built venv "installed".

        Since 4.4 there are two pips: cloudgpu-app's resolve failing raises NotFrozen, and nothing
        is installed from that file as ubuntu."""
        installer, call = go(box, tmp_path, stubs, spec, path)
        box.flag("pip-fails")
        with pytest.raises(NotFrozen):
            call()
        assert (installer.state.get_app(installer.name) or {}).get("status") != "installed"
        assert box.frozen_installs() == []

    @pytest.mark.parametrize("spec,path,count", PATHS)
    def test_frozen_install_failure_fails(self, box, tmp_path, stubs, spec, path, count):
        """Bug: the installer's install of the frozen list fails and the app is still "installed"."""
        installer, call = go(box, tmp_path, stubs, spec, path)
        box.flag("install-fails")
        with pytest.raises(subprocess.CalledProcessError):
            call()
        assert (installer.state.get_app(installer.name) or {}).get("status") != "installed"

    @pytest.mark.parametrize("spec", [COMFY, TOOLKIT], ids=["comfyui", "ai-toolkit"])
    @pytest.mark.parametrize("which,target", [
        ("pip-hangs", "cloudgpu.remote.service.resolve_as_app"),
        ("install-hangs", "cloudgpu.remote.service.pip_install"),
    ], ids=["resolve", "frozen-install"])
    def test_timeout_fails(self, box, tmp_path, stubs, spec, which, target):
        """Bug: a hung pip isn't stopped, or its timeout reads as success."""
        import importlib
        module, name = target.rsplit(".", 1)
        real = getattr(importlib.import_module(module), name)
        installer = make(box, tmp_path, spec)
        stubs(spec)
        box.flag(which)
        with patch(target, side_effect=lambda *a, **kw: real(*a, **{**kw, "timeout": 1})):
            with pytest.raises(subprocess.TimeoutExpired):
                installer.install()

    @pytest.mark.parametrize("flag,raised", [("pip-fails", NotFrozen),
                                             ("install-fails", subprocess.CalledProcessError)],
                             ids=["resolve", "frozen-install"])
    def test_torchcodec_warning_does_not_swallow_a_requirements_failure(self, box, tmp_path, flag, raised):
        """Bug: the warn-and-carry-on for torchcodec catches the -r install's failure too."""
        installer = make(box, tmp_path, TOOLKIT)
        box.flag("user-exists")
        box.flag(flag)
        with pytest.raises(raised):
            installer._install_requirements()

    def test_torchcodec_failure_still_only_warns(self, box, tmp_path, capsys):
        """Bug: making -r failures fatal makes torchcodec's fatal too."""
        installer = make(box, tmp_path, TOOLKIT)
        box.flag("user-exists")
        real = Path(installer.venv_dir) / "bin" / "pip"
        real.write_text(real.read_text().replace('case " $* " in', 'case " $* " in *" torchcodec "*) exit 1 ;; esac\ncase " $* " in'))
        with patch("cloudgpu.remote.apps.aitoolkit.torch_index_url", return_value=None):
            installer._install_requirements()
        assert len(box.frozen_installs()) == 1, "the requirements themselves did install"
        assert "torchcodec install failed" in capsys.readouterr().err


class TestPresenceCheck:
    def test_no_file_skips_the_install(self, box, tmp_path, stubs):
        """Bug: an app with no requirements file now fails."""
        installer = make(box, tmp_path, COMFY)
        (Path(installer.app_dir) / "requirements.txt").unlink()
        (Path(installer.app_dir) / "custom_nodes" / "ComfyUI-Manager" / "requirements.txt").unlink()
        stubs(COMFY)
        installer.install()
        assert box.requirement_installs() == []
        assert (installer.state.get_app(installer.name) or {}).get("status") == "installed"

    @pytest.mark.parametrize("spec", [COMFY, TOOLKIT], ids=["comfyui", "ai-toolkit"])
    def test_broken_symlink_fails_rather_than_skipping(self, box, tmp_path, stubs, spec):
        """Bug: os.path.exists reads a broken symlink as "no requirements": the install is skipped."""
        installer = make(box, tmp_path, spec)
        requirements = Path(installer.app_dir) / "requirements.txt"
        requirements.unlink()
        requirements.symlink_to(box.root / "nothing-here")
        stubs(spec)
        with pytest.raises((subprocess.CalledProcessError, RuntimeError)):
            installer.install()
        assert (installer.state.get_app(installer.name) or {}).get("status") != "installed"
        assert box.frozen_installs() == []


class TestFlatten:
    @pytest.fixture
    def toolkit(self, box, tmp_path):
        installer = make(box, tmp_path, TOOLKIT)
        box.flag("user-exists")
        return installer

    def written_to_app_dir(self, installer) -> str:
        out = []
        for p in Path(installer.app_dir).rglob("*"):
            if p.is_file() and not p.is_symlink():
                out.append(p.read_text(errors="replace"))
        return "\n".join(out)

    def secret(self, box) -> Path:
        marker = box.root / "marker.txt"
        marker.write_text(SECRET + "\n")
        marker.chmod(0o600)
        return marker

    def test_torchcodec_pin_dropped_and_the_result_is_what_gets_installed(self, box, toolkit):
        """Bug: the pin reaches pip (no arm64 wheel below 0.10, so a GH200 install dies on it)."""
        app = Path(toolkit.app_dir)
        (app / "requirements_base.txt").write_text("av==16.0.1\ntorchcodec==0.9.1\nlibrosa==0.11.0\n")
        (app / "requirements.txt").write_text("-r requirements_base.txt\nscipy==1.12.0\n")
        with patch.object(AIToolkitInstaller, "_install_torchcodec"):
            toolkit._install_requirements()
        box.assert_requirements_only_as_app(1, toolkit.app_dir)
        assert f"-r {app / '.cloudgpu-requirements.txt'}" in box.resolutions()[0]
        given = (box.root / "pip-was-given.txt").read_text().splitlines()
        assert [l for l in given if l and not l.startswith("#")] == ["av==16.0.1", "librosa==0.11.0", "scipy==1.12.0"]
        assert "# torchcodec==0.9.1  (pin dropped by cloudgpu)" in given
        frozen = (box.root / "pip-frozen.txt").read_text().splitlines()
        assert frozen == ["av==16.0.1", "librosa==0.11.0", "scipy==1.12.0"]

    def test_flatten_runs_through_sudo_as_app(self, box, toolkit):
        """Bug: flattening stays ubuntu's, following paths cloudgpu-app chose."""
        toolkit._patched_requirements(os.path.join(toolkit.app_dir, "requirements.txt"))
        assert any(c.startswith("sudo ") and f"-u {APP_USER}" in c and "cloudgpu-requirements" in c
                   for c in box.calls()), "\n".join(box.calls())

    def test_symlink_at_the_output_does_not_redirect_the_write(self, box, toolkit):
        """Bug: open(patched, "w") follows a planted symlink and overwrites what ubuntu can write."""
        victim = box.root / "victim.txt"
        victim.write_text("untouched\n")
        patched = Path(toolkit.app_dir) / ".cloudgpu-requirements.txt"
        patched.symlink_to(victim)
        toolkit._patched_requirements(os.path.join(toolkit.app_dir, "requirements.txt"))
        assert victim.read_text() == "untouched\n"
        assert not patched.is_symlink()
        assert "pyyaml" in patched.read_text()

    def test_requirements_symlink_is_not_read_as_ubuntu(self, box, toolkit):
        """Bug: open(path) follows a symlink as ubuntu, copying a secret to where app code reads it."""
        marker = self.secret(box)
        requirements = Path(toolkit.app_dir) / "requirements.txt"
        requirements.unlink()
        requirements.symlink_to(marker)
        with pytest.raises(RuntimeError, match="Couldn't read"):
            toolkit._patched_requirements(str(requirements))
        assert SECRET not in self.written_to_app_dir(toolkit)

    def test_include_is_not_read_as_ubuntu(self, box, toolkit):
        """Bug: an `-r` include can name any path, and ubuntu copies that file into app_dir."""
        marker = self.secret(box)
        requirements = Path(toolkit.app_dir) / "requirements.txt"
        requirements.write_text(f"-r {marker}\n")
        with pytest.raises(RuntimeError, match="Couldn't read"):
            toolkit._patched_requirements(str(requirements))
        assert SECRET not in self.written_to_app_dir(toolkit)

    def test_the_failure_message_carries_no_contents(self, box, toolkit):
        """Bug: the error echoes a requirements file, and any token in it, into the log."""
        marker = self.secret(box)
        requirements = Path(toolkit.app_dir) / "requirements.txt"
        requirements.write_text(f"--extra-index-url https://{SECRET}@example.invalid/simple\n-r {marker}\n")
        with pytest.raises(RuntimeError) as raised:
            toolkit._patched_requirements(str(requirements))
        assert SECRET not in str(raised.value)

    def test_include_cycle_fails_clearly(self, box, toolkit):
        """Bug: a cycle recurses until it crashes, or hangs the install."""
        app = Path(toolkit.app_dir)
        (app / "requirements.txt").write_text("-r other.txt\n")
        (app / "other.txt").write_text("-r requirements.txt\n")
        with pytest.raises(RuntimeError, match="include cycle"):
            toolkit._patched_requirements(str(app / "requirements.txt"))

    def test_self_include_through_a_symlink_is_a_cycle(self, box, toolkit):
        """Bug: a cycle through a symlink recurses until it crashes."""
        app = Path(toolkit.app_dir)
        (app / "alias.txt").symlink_to(app / "requirements.txt")
        (app / "requirements.txt").write_text("-r alias.txt\n")
        with pytest.raises(RuntimeError, match="include cycle"):
            toolkit._patched_requirements(str(app / "requirements.txt"))

    def test_self_include_under_a_new_spelling_each_time_is_a_cycle(self, box, toolkit):
        """Bug: the cycle check compares names, and `./` makes every name different, so it never fires."""
        app = Path(toolkit.app_dir)
        (app / "requirements.txt").write_text("-r ./requirements.txt\n")
        with pytest.raises(RuntimeError, match="include cycle"):
            toolkit._patched_requirements(str(app / "requirements.txt"))

    def test_symlink_planted_after_the_unlink_does_not_redirect_the_write(self, tmp_path, monkeypatch):
        """Bug: without O_EXCL, a symlink put at the output just after the unlink gets written through."""
        victim = tmp_path / "victim.txt"
        victim.write_text("untouched\n")
        requirements = tmp_path / "requirements.txt"
        requirements.write_text("av\n")
        patched = tmp_path / ".cloudgpu-requirements.txt"
        patched.write_text("old\n")
        real_unlink = os.unlink

        def unlink_then_plant(path, *args, **kwargs):
            real_unlink(path, *args, **kwargs)
            os.symlink(victim, path)

        monkeypatch.setattr(os, "unlink", unlink_then_plant)
        monkeypatch.setattr(sys, "argv", ["flatten", str(requirements), str(patched)])
        with pytest.raises(SystemExit) as stopped:
            exec(aitoolkit._FLATTEN_REQUIREMENTS, {})
        assert stopped.value.code  # a message, not a clean exit
        assert victim.read_text() == "untouched\n"

    def test_same_file_included_twice_is_not_a_cycle(self, box, toolkit):
        """Bug: the cycle check refuses a harmless repeat, failing a good install."""
        app = Path(toolkit.app_dir)
        (app / "base.txt").write_text("av\n")
        (app / "requirements.txt").write_text("-r base.txt\n-r base.txt\n")
        patched = toolkit._patched_requirements(str(app / "requirements.txt"))
        assert Path(patched).read_text().splitlines() == ["av", "av"]

    def test_flatten_that_cannot_run_fails_and_writes_nothing(self, box, toolkit):
        """Bug: with sudo refused, flattening falls back to ubuntu."""
        box.flag("sudo-refuses")
        with pytest.raises(RuntimeError, match="couldn't run as"):
            toolkit._patched_requirements(os.path.join(toolkit.app_dir, "requirements.txt"))
        assert not (Path(toolkit.app_dir) / ".cloudgpu-requirements.txt").exists()


class TestWriteAccessComesFirst:
    @pytest.mark.parametrize("spec,path,count", PATHS)
    def test_user_and_sharing_come_before_the_first_install(self, box, tmp_path, stubs, spec, path, count):
        """Bug: in the "venv missing" paths the first -r step ran before the user or sharing existed.

        Since 4.4 only app_dir is shared (cloudgpu-app must read its requirements files); the
        venv never is: it is the installer's and sealed."""
        installer, call = go(box, tmp_path, stubs, spec, path)
        call()
        first = box.first_install()
        assert box.index("sudo useradd") < first
        assert box.index("sudo chgrp", installer.app_dir) < first
        assert not any("chgrp" in c and installer.venv_dir in c for c in box.calls()), box.calls()

    @pytest.mark.parametrize("spec", [COMFY, TOOLKIT], ids=["comfyui", "ai-toolkit"])
    def test_venv_sealed_before_any_pip_step(self, box, tmp_path, stubs, spec):
        """Bug: pip runs in a new venv before it is sealed, or the venv is shared with cloudgpu-app.

        Was test_venv_shared_before_any_pip_step: since 4.4 the venv is never shared; a new one
        is made, chowned to the installer and marked sealed before its first pip step."""
        installer, call = go(box, tmp_path, stubs, spec, "venv-missing")
        call()
        venv = installer.venv_dir
        first_pip = box.first_pip()
        assert box.index("venv created at", venv) < box.index("sudo chown", venv) < first_pip
        assert box.index("sudo install", os.path.join(venv, SEALED_MARKER)) < first_pip
        assert not any("chgrp" in c and venv in c for c in box.calls()), box.calls()
        assert not any(c.startswith(f"pip ran as {APP_USER} ") and " --dry-run " not in c
                       and venv in c and " install " in c for c in box.calls())


class TestVenvWipe:
    @pytest.mark.parametrize("spec", [COMFY, TOOLKIT], ids=["comfyui", "ai-toolkit"])
    def test_rebuild_really_removes_the_old_venv(self, box, tmp_path, stubs, spec):
        """Bug: a half-removed venv is rebuilt over, and carries on looking fine."""
        installer, call = go(box, tmp_path, stubs, spec, "rebuild")
        leftover = Path(installer.venv_dir) / "leftover"
        leftover.touch()
        call()
        assert not leftover.exists()
        assert box.index("sudo rm -rf", installer.venv_dir) < box.index("venv created at", installer.venv_dir)

    @pytest.mark.parametrize("spec", [COMFY, TOOLKIT], ids=["comfyui", "ai-toolkit"])
    def test_wipe_that_is_refused_does_not_go_on(self, box, tmp_path, stubs, spec):
        """Bug: rmtree(ignore_errors=True) hides a refused wipe, and the rebuild goes on over it."""
        installer, call = go(box, tmp_path, stubs, spec, "rebuild")
        locked = Path(installer.venv_dir) / "locked"
        locked.mkdir()
        (locked / "file").touch()
        locked.chmod(0o555)
        try:
            with pytest.raises((subprocess.CalledProcessError, RuntimeError)):
                call()
            assert any("sudo rm -rf" in c for c in box.calls()), "the wipe must have been tried"
            assert not any("venv created at" in c for c in box.calls())
            assert box.requirement_installs() == []
        finally:
            locked.chmod(0o755)

    @pytest.mark.parametrize("spec", [COMFY, TOOLKIT], ids=["comfyui", "ai-toolkit"])
    def test_wipe_that_leaves_the_venv_does_not_go_on(self, box, tmp_path, stubs, spec):
        """Bug: rm says it worked but the venv is still there (NFS can do this)."""
        installer, call = go(box, tmp_path, stubs, spec, "rebuild")
        box.flag("rm-does-nothing")
        with pytest.raises(RuntimeError, match="Couldn't remove"):
            call()
        assert not any("venv created at" in c for c in box.calls())

    def test_healthy_venv_is_not_wiped(self, box, tmp_path, stubs):
        """Bug: the wipe runs on every recovery, rebuilding a good venv."""
        installer, _ = go(box, tmp_path, stubs, COMFY, "install")
        installer.recover()
        assert not any("sudo rm" in c for c in box.calls()), box.calls()

    @pytest.mark.parametrize("spec", [COMFY, TOOLKIT], ids=["comfyui", "ai-toolkit"])
    def test_unsealed_venv_is_rebuilt_not_installed_into(self, box, tmp_path, stubs, spec):
        """Bug: a venv an earlier version shared with cloudgpu-app is kept, and the installer's pip
        runs its (possibly planted) files."""
        installer, call = go(box, tmp_path, stubs, spec, "install")
        (Path(installer.venv_dir) / SEALED_MARKER).unlink()
        planted = Path(installer.venv_dir) / "planted.pth"
        planted.touch()
        call()
        assert not planted.exists()
        assert box.index("sudo rm -rf", installer.venv_dir) < box.index("venv created at", installer.venv_dir)
        assert (installer.state.get_app(installer.name) or {}).get("reprovision") is True


class TestNamedInstallsRunAsInstaller:
    """Since 4.4: the venv is sealed, so nothing in it is cloudgpu-app's, and installs that name
    their packages run as the installer, directly (no sudo), with no tokens, from /, umask 022.
    These replace TestNamedInstallsRunAsApp (0.1-fix), which held them to running as
    cloudgpu-app while the venv was shared with it."""

    def venv(self, box, tmp_path) -> Path:
        venv = tmp_path / "venv"
        box.plant_pip(venv)
        seal_test_venv(venv)
        box.flag("user-exists")
        return venv

    def test_pip_install_runs_as_the_installer_not_through_sudo(self, box, tmp_path):
        """Bug: a named-package install goes through sudo, or carries the caller's tokens."""
        pip_install(str(self.venv(box, tmp_path)), "--no-deps", "torchvision")
        ran = box.pip_runs()
        assert len(ran) == 1 and ran[0].startswith("pip ran as the caller, directly in / umask 0022:"), box.calls()
        assert ran[0].endswith("install --no-deps torchvision")
        assert not any(c.startswith("sudo ") for c in box.calls()), box.calls()

    def test_unsealed_venv_is_refused_and_pip_never_runs(self, box, tmp_path):
        """Bug: the installer's pip runs in a venv cloudgpu-app could have written (it loads its .pth)."""
        venv = self.venv(box, tmp_path)
        (venv / SEALED_MARKER).unlink()
        with pytest.raises(UnsafePipInput):
            pip_install(str(venv), "--upgrade", "pip")
        assert box.pip_runs() == [], box.calls()

    def test_requirements_file_under_apps_is_refused(self, box, tmp_path):
        """Bug: an app's requirements file reaches the installer's pip directly."""
        venv = self.venv(box, tmp_path)
        requirements = tmp_path / "apps" / "comfyui" / "requirements.txt"
        requirements.parent.mkdir(parents=True)
        requirements.write_text("pyyaml\n")
        with pytest.raises(UnsafePipInput):
            pip_install(str(venv), "-r", str(requirements))
        assert box.pip_runs() == [], box.calls()

    def test_pip_failure_still_fails(self, box, tmp_path):
        """Bug: pip's non-zero exit is lost."""
        venv = self.venv(box, tmp_path)
        (venv / "bin" / "pip").write_text("#!/bin/bash\nexit 3\n")
        with pytest.raises(subprocess.CalledProcessError):
            pip_install(str(venv), "--no-deps", "torchvision")

    @pytest.mark.parametrize("spec", [COMFY, TOOLKIT], ids=["comfyui", "ai-toolkit"])
    def test_only_resolves_run_as_app(self, box, tmp_path, stubs, spec):
        """Bug: a pip step of install (torchvision/torchaudio, an -r) installs as cloudgpu-app into
        the sealed venv, or as the installer from something cloudgpu-app wrote."""
        installer = make(box, tmp_path, spec)
        stubs(spec)
        installer.install()
        ran = box.pip_runs()
        assert any("install --no-deps torchvision torchaudio" in c for c in ran), ran
        for c in ran:
            if c.startswith(f"pip ran as {APP_USER} "):
                assert " --dry-run " in c or c.endswith(": freeze --exclude-editable"), c
            else:
                assert c.startswith("pip ran as the caller, directly "), c
                assert installer.app_dir not in c, c

    def test_force_reinstall_of_torch_runs_as_the_installer(self, box, tmp_path, stubs):
        """Bug: as above, for the torch install, in the path where torch is broken."""
        installer = make(box, tmp_path, COMFY)
        answers = iter([False, True])
        stubs(COMFY, torch=lambda *_: next(answers))
        with patch("cloudgpu.remote.utils.torch_index_url", return_value="https://example.invalid/cu124"):
            installer.install()
        torch = [c for c in box.pip_runs() if "--force-reinstall" in c]
        assert torch and torch[0].startswith("pip ran as the caller, directly "), torch
