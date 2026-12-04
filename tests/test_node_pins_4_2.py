"""4.2 part 3: custom nodes install at a profile's ``rev=``, and a node with no rev stays put.

The comfylib template's ``custom_node(url, rev=...)`` must end at that revision on a first clone
and on later runs after upstream moved, never pulling past it, still running every git step as
cloudgpu-app after trusting the checkout (and, since 4.4, resolving its requirements as
cloudgpu-app for the installer to install frozen into the sealed venv). A node given no rev clones the default branch head on
first install, and after that is left where it is with a warning naming the commit to pin
(today's silent ``git pull --ff-only`` is gone). A profile's older vendored comfylib keeps working.

No network: the node's upstream is a local repository reached by ``file://``, and sudo is the fake
from test_provision_as_app, which records who ran each git.
"""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

from cloudgpu.remote.arch import current_arch
from cloudgpu.templates.comfyui import comfylib
from tests.conftest import seal_test_venv
from tests.test_provision_as_app import (APP_USER, HELPER, PLANTED_PIP, REAL_GIT, Sandbox,
                                         executable, git)

PROFILE_COPY = Path(__file__).parent / "vendored_comfylib" / "profile_copy_comfylib.py"


def head(repo: Path) -> str:
    return subprocess.run([REAL_GIT, "-C", str(repo), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()


class Upstream:
    """A custom node's upstream repo with a few commits, and the env provisioning sets."""

    def __init__(self, tmp_path: Path, monkeypatch, sandbox: Sandbox, name: str = "node"):
        self.sandbox = sandbox
        self.origin = tmp_path / "origin" / name
        self.origin.mkdir(parents=True)
        git("init", "-q", "-b", "main", cwd=self.origin)
        (self.origin / "requirements.txt").write_text("somepackage\n")
        self.commits = [self.commit("first"), self.commit("second")]
        self.url = f"file://{self.origin}"
        apps, venvs = tmp_path / "apps", tmp_path / "venvs"
        self.dest = apps / "comfyui" / "custom_nodes" / name
        self.pip = venvs / current_arch() / "comfyui" / "bin" / "pip"
        # The venv as 4.4 leaves it, sealed; its pip answers cloudgpu-app's dry-run resolve.
        executable(self.pip, PLANTED_PIP.format(sandbox=sandbox.root))
        seal_test_venv(self.pip.parent.parent)
        monkeypatch.delenv("COMFYUI_DIR", raising=False)
        monkeypatch.setenv("CLOUDGPU_APPS_DIR", str(apps))
        monkeypatch.setenv("CLOUDGPU_VENVS_DIR", str(venvs))
        monkeypatch.setenv("CLOUDGPU_RUN_AS_APP", str(HELPER))
        monkeypatch.setenv("PATH", sandbox.path)

    def commit(self, label: str) -> str:
        (self.origin / f"{label}.txt").write_text(label + "\n")
        git("add", ".", cwd=self.origin)
        git("commit", "-qm", label, cwd=self.origin)
        return head(self.origin)

    def clone_as_base_did(self) -> None:
        """An existing checkout made the way the base code clones: shallow, at the head."""
        self.dest.parent.mkdir(parents=True, exist_ok=True)
        git("clone", "-q", "--depth", "1", self.url, str(self.dest))


@pytest.fixture
def sandbox(tmp_path):
    root = tmp_path / "sandbox"
    root.mkdir()
    return Sandbox(root)


@pytest.fixture
def up(tmp_path, monkeypatch, sandbox):
    return Upstream(tmp_path, monkeypatch, sandbox)


def git_calls(sandbox: Sandbox) -> list[str]:
    return [line for line in sandbox.log.splitlines() if line.startswith("git ran as")]


# --- (c) rev= ------------------------------------------------------------------------------


class TestRev:
    def test_first_clone_ends_at_an_older_rev(self, up, sandbox):
        first, second = up.commits
        assert comfylib.custom_node(up.url, rev=first) == up.dest
        assert head(up.dest) == first != second
        sandbox.assert_only_as_app("git")
        # 4.4: requirements resolved as cloudgpu-app, the frozen list installed by the installer
        sandbox.assert_pip_resolved_as_app_and_installed_frozen(up.dest / "requirements.txt")

    def test_later_run_after_upstream_moved_stays_at_rev(self, up, sandbox):
        first = up.commits[0]
        comfylib.custom_node(up.url, rev=first)
        up.commit("third")
        comfylib.custom_node(up.url, rev=first)
        assert head(up.dest) == first
        assert not (up.dest / "third.txt").exists()
        assert not any(" pull" in c for c in git_calls(sandbox)), sandbox.log

    def test_existing_shallow_checkout_moves_to_a_rev_behind_its_depth(self, up, sandbox):
        # The base code cloned --depth 1, so the first commit isn't in the checkout at all.
        up.clone_as_base_did()
        first = up.commits[0]
        comfylib.custom_node(up.url, rev=first)
        assert head(up.dest) == first
        sandbox.assert_only_as_app("git")

    def test_existing_checkout_moves_forward_to_a_new_rev(self, up, sandbox):
        comfylib.custom_node(up.url, rev=up.commits[0])
        third = up.commit("third")
        comfylib.custom_node(up.url, rev=third)
        assert head(up.dest) == third
        assert not any(" pull" in c for c in git_calls(sandbox)), sandbox.log

    def test_existing_checkout_is_trusted_before_any_git_on_it(self, up, sandbox):
        up.clone_as_base_did()
        sandbox.plant(up.dest / ".git" / "hooks" / "post-checkout", "hook")
        comfylib.custom_node(up.url, rev=up.commits[0])
        calls = git_calls(sandbox)
        trust = f"config --global --add safe.directory {up.dest}"
        assert calls[0].endswith(trust), calls
        assert all(f"ran as {APP_USER}" in c for c in calls), calls
        sandbox.assert_only_as_app("hook")
        assert str(up.dest) in (sandbox.root / "app-home" / ".gitconfig").read_text()

    def test_already_at_rev_needs_no_upstream(self, up, sandbox):
        # A second `up` changes no commit, and doesn't depend on the upstream being reachable.
        first = up.commits[0]
        comfylib.custom_node(up.url, rev=first)
        subprocess.run(["rm", "-rf", str(up.origin)], check=True)
        before = len(git_calls(sandbox))
        comfylib.custom_node(up.url, rev=first)
        assert head(up.dest) == first
        assert len(git_calls(sandbox)) == before, sandbox.log

    @pytest.mark.parametrize("existing", [False, True])
    def test_rev_not_upstream_fails_clearly(self, up, sandbox, capfd, existing):
        if existing:
            up.clone_as_base_did()
        missing = "0123456789abcdef0123456789abcdef01234567"
        with pytest.raises(SystemExit) as e:
            comfylib.custom_node(up.url, rev=missing)
        assert e.value.code != 0
        err = capfd.readouterr().err
        assert missing in err and "node" in err
        sandbox.assert_never_ran("pip")


# --- (d) no rev ----------------------------------------------------------------------------


class TestNoRev:
    def test_first_install_clones_the_default_head_and_says_it_is_unpinned(self, up, capfd):
        comfylib.custom_node(up.url)
        assert head(up.dest) == up.commits[-1]
        out = capfd.readouterr().out
        assert "unpinned" in out and f'rev="{up.commits[-1]}"' in out

    def test_existing_checkout_is_left_where_it_is(self, up, sandbox, capfd):
        up.clone_as_base_did()
        was = up.commits[-1]
        up.commit("third")
        comfylib.custom_node(up.url)
        assert head(up.dest) == was
        assert not (up.dest / "third.txt").exists()
        assert git_calls(sandbox) == [], sandbox.log  # no pull, no fetch
        out = capfd.readouterr().out
        assert "unpinned" in out and f'rev="{was}"' in out
        # requirements are still installed: resolved as cloudgpu-app, installed frozen (4.4)
        sandbox.assert_pip_resolved_as_app_and_installed_frozen(up.dest / "requirements.txt")


# --- (g) a profile's older vendored copy -----------------------------------------------------


def load_profile_copy():
    spec = importlib.util.spec_from_file_location("profile_copy_comfylib", PROFILE_COPY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestProfileCopy:
    def test_older_vendored_copy_still_runs_and_cant_move_a_pinned_node(
            self, tmp_path, monkeypatch, sandbox):
        # profiles/krea2 and profiles/qwen-image carry this older copy (no rev=, no run-as-app).
        # Both install the same node; once one profile pins it, the other's old copy must still
        # load and run its custom_node calls, and must not pull the shared node off its pin.
        old = load_profile_copy()
        assert "rev" not in old.custom_node.__code__.co_varnames
        pinned = Upstream(tmp_path, monkeypatch, sandbox, name="shared")
        fresh = Upstream(tmp_path, monkeypatch, sandbox, name="fresh")

        comfylib.custom_node(pinned.url, rev=pinned.commits[0])
        pinned.commit("third")
        assert old.custom_node(pinned.url) == pinned.dest      # update call runs, returns
        assert head(pinned.dest) == pinned.commits[0]

        assert old.custom_node(fresh.url) == fresh.dest        # clone call runs
        assert head(fresh.dest) == fresh.commits[-1]
