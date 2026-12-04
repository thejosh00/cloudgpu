"""Plan item 4.2, part 1: ComfyUI, ComfyUI-Manager and ai-toolkit install at a pinned commit.

Upstream is a local bare repo with commits newer than the pin; real git runs against it (no
network). "As cloudgpu-app" steps run directly as the test user, and every git command any of
them runs is recorded, so a `git pull` anywhere is seen.
"""

from __future__ import annotations

import json
import os
import subprocess
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import pytest

from cloudgpu.remote.apps.aitoolkit import AIToolkitInstaller
from cloudgpu.remote.apps.comfyui import ComfyUIInstaller
from cloudgpu.remote.state import State
from tests.conftest import seal_test_venv

COMFY = "cloudgpu.remote.apps.comfyui"
TOOLKIT = "cloudgpu.remote.apps.aitoolkit"
MISSING_SHA = "0123456789abcdef0123456789abcdef01234567"


def git(*args, cwd=None) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture(autouse=True)
def isolated_git(tmp_path, monkeypatch):
    """No global git config of the user's (signing, hooks, url rewrites) reaches these repos."""
    cfg = tmp_path / "gitconfig"
    cfg.write_text("[init]\n\tdefaultBranch = main\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for var in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{var}_NAME", "t")
        monkeypatch.setenv(f"GIT_{var}_EMAIL", "t@example.com")


class Upstream:
    """A bare repo plus a work clone to make commits in. ``commits`` in order, oldest first."""

    def __init__(self, root, name: str, files: dict[str, str]):
        self.bare = str(root / f"{name}.git")
        self.work = str(root / f"{name}-work")
        git("init", "--bare", "-b", "main", self.bare)
        git("clone", self.bare, self.work)
        self.files = files
        self.commits: list[str] = []

    def commit(self, label: str) -> str:
        for name, text in self.files.items():
            path = os.path.join(self.work, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(f"{text} {label}\n")
        git("add", "-A", cwd=self.work)
        git("commit", "-m", label, cwd=self.work)
        git("push", "origin", "HEAD:main", cwd=self.work)
        self.commits.append(git("rev-parse", "HEAD", cwd=self.work))
        return self.commits[-1]


class Host:
    """Both installers on a temp filesystem; host-changing steps mocked, git real."""

    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.persistent = str(tmp_path / "nfs" / "fs")
        os.makedirs(self.persistent)
        self.state = State(self.persistent)
        self.commands: list[list[str]] = []
        self.ups = {
            "comfyui": Upstream(tmp_path, "comfyui", {"main.py": "# comfy",
                                                       "requirements.txt": "# reqs"}),
            "comfyui-manager": Upstream(tmp_path, "manager", {"__init__.py": "# manager"}),
            "ai-toolkit": Upstream(tmp_path, "ai-toolkit", {"run.py": "# toolkit",
                                                             "ui/package.json": "{}"}),
        }
        # Three commits each: [0] older, [1] the pin, [2] newer than the pin.
        for up in self.ups.values():
            for label in ("old", "pinned", "newer"):
                up.commit(label)
        self.pins = {app: up.commits[1] for app, up in self.ups.items()}
        self.pins_file = str(tmp_path / "pins.json")
        self.write_pins()

    def write_pins(self) -> None:
        with open(self.pins_file, "w") as f:
            json.dump({app: {"repo": self.ups[app].bare, "commit": sha}
                       for app, sha in self.pins.items()}, f)

    def app_dir(self, app: str) -> str:
        return os.path.join(self.persistent, "apps", app)

    def manager_dir(self) -> str:
        return os.path.join(self.app_dir("comfyui"), "custom_nodes", "ComfyUI-Manager")

    def head(self, repo: str) -> str:
        return git("-C", repo, "rev-parse", "HEAD")

    def existing_checkout(self, app: str, dest: str, commit: str) -> None:
        """An install from before, checked out at ``commit``."""
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        git("clone", self.ups[app].bare, dest)
        git("-C", dest, "checkout", "-q", "--detach", commit)

    # --- what runs commands -------------------------------------------------------------

    def _real(self, cmd, cwd=None, check=True):
        self.commands.append(list(cmd))
        if cmd and cmd[0] == "git":
            return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=check)
        if cmd[:3] == ["python3", "-m", "venv"]:
            os.makedirs(cmd[3], exist_ok=True)
        return MagicMock(returncode=0, stdout="", stderr="")

    def fake_run(self, cmd, *, cwd=None, check=True, **kw):
        return self._real(cmd, cwd=cwd, check=check)

    def fake_app_step(self, cmd, *, cwd="/", check=True, **kw):
        return self._real(cmd, cwd=cwd, check=check)

    def version(self, repo):
        return git("-C", repo, "rev-parse", "--short", "HEAD")

    def mocks(self, stack: ExitStack, app: str) -> None:
        cls, module = (ComfyUIInstaller, COMFY) if app == "comfyui" else (AIToolkitInstaller, TOOLKIT)
        stack.enter_context(patch("cloudgpu.remote.pins.PINS_FILE", self.pins_file))
        for name in ("prepare_venv_checks", "prepare_app_dir", "trust_repo_as_app",
                     "install_service", "pip_install"):
            stack.enter_context(patch(f"{module}.{name}"))
        stack.enter_context(patch("cloudgpu.remote.utils.trust_repo_as_app"))
        stack.enter_context(patch(f"{module}.git_version_as_app", side_effect=self.version))
        stack.enter_context(patch(f"{module}.check_torch_cuda", return_value=True))
        stack.enter_context(patch(f"{module}.run", side_effect=self.fake_run))
        stack.enter_context(patch("cloudgpu.remote.utils.app_step", side_effect=self.fake_app_step))
        stack.enter_context(patch(f"{module}.app_step", side_effect=self.fake_app_step, create=True))
        stack.enter_context(patch.object(cls, "_ensure_torch"))
        stack.enter_context(patch.object(cls, "_install_requirements"))
        if app == "ai-toolkit":
            for name in ("_ensure_node", "_build_ui", "_wipe_node_modules"):
                stack.enter_context(patch.object(cls, name))
            stack.enter_context(patch.object(cls, "_ui_built", return_value=True))

    def run(self, app: str, method: str):
        cls = ComfyUIInstaller if app == "comfyui" else AIToolkitInstaller
        with ExitStack() as stack:
            self.mocks(stack, app)
            getattr(cls(self.state), method)()

    def pulls(self) -> list[list[str]]:
        return [c for c in self.commands if c and c[0] == "git" and "pull" in c]


@pytest.fixture
def host(tmp_path):
    return Host(tmp_path)


# (a) a fresh install ends at the pin, though upstream's head is newer


def test_fresh_comfyui_and_manager_install_end_at_their_pins_not_upstream_head(host):
    host.run("comfyui", "install")

    assert host.head(host.app_dir("comfyui")) == host.pins["comfyui"]
    assert host.head(host.manager_dir()) == host.pins["comfyui-manager"]
    assert host.pins["comfyui"] != host.ups["comfyui"].commits[-1]  # upstream really moved on
    assert host.pulls() == []


def test_fresh_aitoolkit_install_ends_at_its_pin_not_upstream_head(host):
    host.run("ai-toolkit", "install")

    assert host.head(host.app_dir("ai-toolkit")) == host.pins["ai-toolkit"]
    assert host.pulls() == []


def test_fresh_comfyui_install_over_restored_files_keeps_them_and_ends_at_the_pin(host):
    out = os.path.join(host.app_dir("comfyui"), "output")
    os.makedirs(out)
    with open(os.path.join(out, "render.png"), "w") as f:
        f.write("my render")

    host.run("comfyui", "install")

    assert host.head(host.app_dir("comfyui")) == host.pins["comfyui"]
    with open(os.path.join(out, "render.png")) as f:
        assert f.read() == "my render"


def test_the_installed_commits_are_recorded_in_the_app_record(host):
    host.run("comfyui", "install")
    host.run("ai-toolkit", "install")

    comfy = host.state.get_app("comfyui")
    assert comfy["commit"] == host.pins["comfyui"]
    assert comfy["manager_commit"] == host.pins["comfyui-manager"]
    assert host.state.get_app("ai-toolkit")["commit"] == host.pins["ai-toolkit"]


# (b) an existing checkout is moved to the pin, never pulled


def test_install_on_an_older_comfyui_and_manager_checkout_moves_both_to_the_pins_without_pull(host):
    host.existing_checkout("comfyui", host.app_dir("comfyui"), host.ups["comfyui"].commits[0])
    host.existing_checkout("comfyui-manager", host.manager_dir(),
                           host.ups["comfyui-manager"].commits[0])

    host.run("comfyui", "install")

    assert host.pulls() == []
    assert host.head(host.app_dir("comfyui")) == host.pins["comfyui"]
    assert host.head(host.manager_dir()) == host.pins["comfyui-manager"]


def test_install_on_an_older_aitoolkit_checkout_moves_it_to_the_pin_without_pull(host):
    host.existing_checkout("ai-toolkit", host.app_dir("ai-toolkit"), host.ups["ai-toolkit"].commits[0])

    host.run("ai-toolkit", "install")

    assert host.pulls() == []
    assert host.head(host.app_dir("ai-toolkit")) == host.pins["ai-toolkit"]


def test_install_on_a_checkout_newer_than_the_pin_moves_it_back_to_the_pin(host):
    host.existing_checkout("ai-toolkit", host.app_dir("ai-toolkit"), host.ups["ai-toolkit"].commits[2])

    host.run("ai-toolkit", "install")

    assert host.head(host.app_dir("ai-toolkit")) == host.pins["ai-toolkit"]


def test_install_fetches_a_pin_the_existing_checkout_has_never_seen(host):
    """The checkout was cloned before upstream had the pinned commit: it has to be fetched."""
    up = host.ups["ai-toolkit"]
    dest = host.app_dir("ai-toolkit")
    os.makedirs(os.path.dirname(dest))
    git("clone", up.bare, dest)
    git("-C", dest, "checkout", "-q", "--detach", up.commits[2])
    newest = up.commit("newest")
    host.pins["ai-toolkit"] = newest
    host.write_pins()

    host.run("ai-toolkit", "install")

    assert host.head(dest) == newest
    assert host.pulls() == []
    assert any(c[:1] == ["git"] and "fetch" in c for c in host.commands)


def test_recover_on_an_older_comfyui_checkout_moves_it_and_manager_to_the_pins_without_pull(host):
    host.existing_checkout("comfyui", host.app_dir("comfyui"), host.ups["comfyui"].commits[0])
    host.existing_checkout("comfyui-manager", host.manager_dir(),
                           host.ups["comfyui-manager"].commits[0])
    seal_test_venv(ComfyUIInstaller(host.state).venv_dir)  # an existing venv 4.4 sealed: kept

    host.run("comfyui", "recover")

    assert host.pulls() == []
    assert host.head(host.app_dir("comfyui")) == host.pins["comfyui"]
    assert host.head(host.manager_dir()) == host.pins["comfyui-manager"]
    assert host.state.get_app("comfyui")["commit"] == host.pins["comfyui"]


def test_recover_on_an_older_aitoolkit_checkout_moves_it_to_the_pin_without_pull(host):
    host.existing_checkout("ai-toolkit", host.app_dir("ai-toolkit"), host.ups["ai-toolkit"].commits[0])
    seal_test_venv(AIToolkitInstaller(host.state).venv_dir)  # an existing venv 4.4 sealed: kept

    host.run("ai-toolkit", "recover")

    assert host.pulls() == []
    assert host.head(host.app_dir("ai-toolkit")) == host.pins["ai-toolkit"]
    assert host.state.get_app("ai-toolkit")["commit"] == host.pins["ai-toolkit"]


# (f) a pin upstream doesn't have fails the install, naming app, repo and sha


@pytest.mark.parametrize("app,pin_key", [("comfyui", "comfyui"), ("comfyui", "comfyui-manager"),
                                          ("ai-toolkit", "ai-toolkit")])
def test_a_fresh_install_with_a_pin_missing_upstream_fails_naming_app_repo_and_sha(host, app, pin_key):
    host.pins[pin_key] = MISSING_SHA
    host.write_pins()

    with pytest.raises(RuntimeError) as err:
        host.run(app, "install")

    message = str(err.value)
    assert pin_key in message and host.ups[pin_key].bare in message and MISSING_SHA in message
    assert (host.state.get_app(app) or {}).get("status") != "installed"


@pytest.mark.parametrize("app", ["comfyui", "ai-toolkit"])
def test_an_existing_checkout_with_a_pin_missing_upstream_fails_and_says_so(host, app):
    old = host.ups[app].commits[0]
    host.existing_checkout(app, host.app_dir(app), old)
    host.pins[app] = MISSING_SHA
    host.write_pins()

    with pytest.raises(RuntimeError, match=MISSING_SHA) as err:
        host.run(app, "install")

    assert app in str(err.value) and host.ups[app].bare in str(err.value)
    assert host.pulls() == []
