"""Plan item 4.4 (part 3): ComfyUI-Manager's runtime installs fail clearly, not obscurely.

(a) A pip guard in the sealed venv (a .pth that imports _cloudgpu_pip_guard) refuses
    `pip install` as anyone who can't write site-packages (cloudgpu-app), with a message that
    points at provisioning, and exits 1 before pip writes anything; --dry-run (frozen.py's
    resolve as cloudgpu-app), freeze, other Python processes and the writer (ubuntu) go through.
    These run REAL pip (the venv's own, from ensurepip) in a real temp venv, offline: the package
    is a wheel built here, installed with --no-index.
(b) seal_venv writes the guard and its .pth as the installer, 0644; a venv whose seal marker is
    there but whose guard isn't (or isn't the installer's) is not sealed, so it is rebuilt.
(c) The service runs with PYTHONNOUSERSITE=1, so a `--user` install (Manager's fallback when
    pip fails) is never imported by ComfyUI.

No sudo, network or Lambda: seal_venv's run is a fake that only copies what `install` would.
"""

from __future__ import annotations

import glob
import os
import shutil
import stat
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import pytest

from cloudgpu.remote import service, utils

MESSAGE = ("cloudgpu: this venv is read-only to cloudgpu-app. Packages go in through "
           "provisioning: add custom_node(...) to your profile and run `cloudgpu up`.")
GUARD = "_cloudgpu_pip_guard.py"
PTH = "cloudgpu-pip-guard.pth"


def fake_run_factory(ran: list[list[str]]):
    """Stands in for utils.run in seal_venv: records commands; does what `sudo install` would
    (copy, mode), so the files seal_venv installs exist; chown/chmod/find/rm are no-ops."""
    def fake_run(cmd, **kw):
        ran.append(list(cmd))
        if list(cmd[:2]) == ["sudo", "install"]:
            args = list(cmd[2:])
            mode = "755"
            if "-m" in args:
                mode = args[args.index("-m") + 1]
            src, dst = args[-2], args[-1]
            if os.path.lexists(dst):
                os.unlink(dst)
            if src == "/dev/null":
                Path(dst).write_text("")
            else:
                shutil.copyfile(src, dst)
            os.chmod(dst, int(mode, 8))
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    return fake_run


def site_packages(venv: Path) -> Path:
    found = glob.glob(str(venv / "lib" / "python*" / "site-packages"))
    assert len(found) == 1, found
    return Path(found[0])


def build_wheel(where: Path) -> Path:
    """A minimal pure-Python wheel, so pip can install something offline."""
    whl = where / "cgtestpkg-1.0-py3-none-any.whl"
    info = "cgtestpkg-1.0.dist-info"
    with zipfile.ZipFile(whl, "w") as z:
        z.writestr("cgtestpkg.py", "X = 1\n")
        z.writestr(f"{info}/METADATA", "Metadata-Version: 2.1\nName: cgtestpkg\nVersion: 1.0\n")
        z.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nGenerator: test\n"
                                    "Root-Is-Purelib: true\nTag: py3-none-any\n")
        z.writestr(f"{info}/RECORD", f"cgtestpkg.py,,\n{info}/METADATA,,\n{info}/WHEEL,,\n"
                                     f"{info}/RECORD,,\n")
    return whl


@pytest.fixture(scope="module")
def real_venv(tmp_path_factory):
    """A real venv with pip (ensurepip, offline), sealed by seal_venv (fake run), plus a wheel."""
    root = tmp_path_factory.mktemp("manager_refusal")
    venv = root / "venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True, timeout=300)
    service.seal_venv(str(venv), run=fake_run_factory([]))
    home = root / "home"
    home.mkdir()
    return types.SimpleNamespace(venv=venv, site=site_packages(venv), wheel=build_wheel(root),
                                 root=root, home=home)


def run_py(v, *args: str, script: str | None = None) -> subprocess.CompletedProcess:
    env = {"PATH": "/usr/bin:/bin", "HOME": str(v.home), "PIP_NO_INDEX": "1",
           "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_CACHE_DIR": "1",
           "PYTHONUSERBASE": str(v.root / "userbase")}
    exe = [str(v.venv / "bin" / script)] if script else [str(v.venv / "bin" / "python")]
    return subprocess.run([*exe, *args], capture_output=True, text=True, env=env, timeout=120,
                          cwd=str(v.root))


def assert_guarded(v) -> None:
    """A pass-through test means nothing in a venv without the guard."""
    assert (v.site / GUARD).is_file(), "seal_venv installed no pip guard"
    assert (v.site / PTH).is_file(), "seal_venv installed no pip guard .pth"


def listing(site: Path) -> list[str]:
    return sorted(str(p.relative_to(site)) for p in site.rglob("*"))


@pytest.fixture
def read_only(real_venv):
    """site-packages and bin as cloudgpu-app sees them in a sealed venv: not writable."""
    dirs = [real_venv.site, real_venv.venv / "bin"]
    for d in dirs:
        os.chmod(d, 0o555)
    try:
        yield real_venv
    finally:
        for d in dirs:
            os.chmod(d, 0o755)


# --- (a) the guard, with real pip --------------------------------------------------------------

def test_install_as_non_writer_is_refused_with_the_message_and_nothing_written(read_only):
    """Catches: Manager's `pip install` into the read-only venv failing with an obscure
    permission error (or a --user fallback) instead of the provisioning message."""
    before = listing(read_only.site)
    r = run_py(read_only, "-m", "pip", "install", str(read_only.wheel))
    assert r.returncode == 1, (r.stdout, r.stderr)
    assert MESSAGE in r.stderr, r.stderr
    assert MESSAGE not in r.stdout
    assert listing(read_only.site) == before


def test_pip_script_install_is_refused_too(read_only):
    """Catches: only `-m pip` recognised, not the venv's bin/pip script."""
    r = run_py(read_only, "install", str(read_only.wheel), script="pip")
    assert r.returncode == 1, (r.stdout, r.stderr)
    assert MESSAGE in r.stderr, r.stderr


@pytest.mark.parametrize("flag", ["--target", "--prefix", "--user"])
def test_user_target_prefix_installs_are_refused_before_pip_writes(read_only, flag):
    """Catches: a non-writer sidestepping the read-only venv with --target/--prefix (written
    elsewhere) or --user (Manager's own fallback), so the guard must refuse before pip runs."""
    dest = read_only.root / f"dest{flag}"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir()
    args = ["-m", "pip", "install", flag] + ([] if flag == "--user" else [str(dest)])
    r = run_py(read_only, *args, str(read_only.wheel))
    assert r.returncode == 1, (r.stdout, r.stderr)
    assert MESSAGE in r.stderr, r.stderr
    assert list(dest.iterdir()) == []
    assert not (read_only.root / "userbase").exists()


def test_dry_run_is_not_refused(read_only):
    """Catches: the guard blocking frozen.py's resolve as cloudgpu-app (`install --dry-run`)."""
    assert_guarded(read_only)
    r = run_py(read_only, "-m", "pip", "install", "--dry-run", str(read_only.wheel))
    assert MESSAGE not in r.stderr
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "Would install cgtestpkg-1.0" in r.stdout


def test_freeze_is_not_refused(read_only):
    """Catches: the guard blocking `pip freeze` (lock recording runs it as cloudgpu-app)."""
    assert_guarded(read_only)
    r = run_py(read_only, "-m", "pip", "freeze")
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert MESSAGE not in r.stderr


def test_other_python_processes_are_untouched(read_only):
    """Catches: the guard firing (or crashing) in ComfyUI or any non-pip process, even one
    whose arguments contain the word install."""
    assert_guarded(read_only)
    r = run_py(read_only, "-c", "import sys; print('ok', sys.argv[1:])", "install", "x")
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "ok ['install', 'x']" in r.stdout
    assert r.stderr == ""


def test_writer_is_not_refused(real_venv):
    """Catches: the guard refusing the installer (ubuntu), who can write site-packages."""
    assert_guarded(real_venv)
    r = run_py(real_venv, "-m", "pip", "install", str(real_venv.wheel))
    try:
        assert MESSAGE not in r.stderr
        assert r.returncode == 0, (r.stdout, r.stderr)
        assert (real_venv.site / "cgtestpkg.py").is_file()
    finally:
        run_py(real_venv, "-m", "pip", "uninstall", "-y", "cgtestpkg")


# --- (b) seal writes the guard; a seal without it doesn't count --------------------------------

def bare_venv(root: Path) -> Path:
    venv = root / "venvs" / "x64" / "comfyui"
    (venv / "bin").mkdir(parents=True)
    (venv / "lib" / "python3.10" / "site-packages").mkdir(parents=True)
    for p in (venv, venv / "bin", venv / "lib", venv / "lib" / "python3.10",
              venv / "lib" / "python3.10" / "site-packages"):
        os.chmod(p, 0o755)
    return venv


def test_seal_installs_guard_and_pth_as_installer_0644(tmp_path):
    """Catches: a seal that leaves the venv without the guard, or with one cloudgpu-app could
    rewrite (not the installer's, or group/other-writable)."""
    venv = bare_venv(tmp_path)
    ran: list[list[str]] = []
    service.seal_venv(str(venv), run=fake_run_factory(ran))
    site = venv / "lib" / "python3.10" / "site-packages"
    import pwd
    me = pwd.getpwuid(os.getuid()).pw_name
    for name in (GUARD, PTH):
        cmds = [c for c in ran if c[:2] == ["sudo", "install"] and c[-1] == str(site / name)]
        assert cmds, f"{name} not installed by `sudo install`: {ran}"
        c = cmds[0]
        assert c[c.index("-m") + 1] in ("644", "0644"), c
        assert c[c.index("-o") + 1] == me, c
        st = os.lstat(site / name)
        assert stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o644
    assert (site / PTH).read_text().strip() == "import _cloudgpu_pip_guard"
    marker_at = next(i for i, c in enumerate(ran) if c[-1].endswith(utils.SEALED_MARKER))
    guard_at = next(i for i, c in enumerate(ran) if c[-1] == str(site / GUARD))
    assert guard_at < marker_at, "the marker goes last, after the guard"
    assert utils.is_sealed(str(venv))


@pytest.mark.parametrize("break_it", ["guard_missing", "pth_missing", "guard_group_writable",
                                      "guard_symlink"])
def test_seal_marker_without_a_sound_guard_is_not_sealed(tmp_path, break_it):
    """Catches: a venv sealed before part 3 (marker, no guard), or a guard cloudgpu-app could
    have swapped, kept as sealed on a quick `up`, so Manager installs fail obscurely there."""
    venv = bare_venv(tmp_path)
    service.seal_venv(str(venv), run=fake_run_factory([]))
    site = venv / "lib" / "python3.10" / "site-packages"
    assert (site / GUARD).is_file(), "seal_venv installed no pip guard"
    assert utils.is_sealed(str(venv))
    if break_it == "guard_missing":
        (site / GUARD).unlink()
    elif break_it == "pth_missing":
        (site / PTH).unlink()
    elif break_it == "guard_group_writable":
        os.chmod(site / GUARD, 0o664)
    elif break_it == "guard_symlink":
        (tmp_path / "elsewhere.py").write_text("")
        (site / GUARD).unlink()
        (site / GUARD).symlink_to(tmp_path / "elsewhere.py")
    assert not utils.is_sealed(str(venv))


def test_pre_part3_sealed_venv_is_rebuilt(tmp_path):
    """Catches: discard_unsealed_venv keeping a part-2 venv (marker but no guard)."""
    venv = bare_venv(tmp_path)
    (venv / utils.SEALED_MARKER).write_text("")
    os.chmod(venv / utils.SEALED_MARKER, 0o644)
    wiped: list[str] = []
    assert service.discard_unsealed_venv(str(venv), unit="comfyui", wipe=lambda v, **_: wiped.append(v)) is True
    assert wiped == [str(venv)]


# --- (c) no user site for the service ---------------------------------------------------------

def test_comfyui_unit_sets_pythonnousersite(tmp_path):
    """Catches: Manager's `--user` fallback (or any user-site install as cloudgpu-app) being
    imported by ComfyUI on its next start."""
    from cloudgpu.remote.apps.comfyui import ComfyUIInstaller
    from cloudgpu.remote.state import State

    unit = service.unit_text(ComfyUIInstaller(State(str(tmp_path))).service_spec())
    assert "Environment=PYTHONNOUSERSITE=1" in unit.splitlines()


@pytest.mark.parametrize("argv, is_install", [
    (["/v/bin/pip", "install", "x"], True),
    (["/v/bin/pip3.12", "--log", "f", "install", "x"], True),
    (["-m", "install", "x"], True),  # `python -m pip`, as sys.argv reads while runpy loads pip
    (["/v/bin/pip", "freeze"], False),
    (["main.py", "install"], False),
    (["-c"], False),
])
def test_guard_falls_back_to_sys_argv_without_orig_argv(monkeypatch, argv, is_install):
    """Catches: the guard depending on sys.orig_argv (3.10+) with no fallback."""
    from cloudgpu.remote import pip_guard

    monkeypatch.delattr(sys, "orig_argv", raising=False)
    monkeypatch.setattr(sys, "argv", argv)
    args = pip_guard._pip_args(pip_guard._argv())
    command = pip_guard._subcommand(args)[0] if args is not None else None
    assert (command == "install") is is_install
