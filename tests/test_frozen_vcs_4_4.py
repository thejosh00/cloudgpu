"""Plan item 4.4-vcs: an app's own upstream git requirement (AI Toolkit's diffusers) installs,
frozen to its exact commit; custom nodes' requirements stay index-only (gate 027, "Fix it").

app_step is stubbed (tests.test_frozen_4_4.Step, and the faked host of
tests.test_pip_as_app_0_1_fix for AI Toolkit's install path): no sudo, pip, git or network.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import pytest

from cloudgpu.remote import frozen, service
from cloudgpu.remote.apps import aitoolkit
from cloudgpu.remote.apps.aitoolkit import AIToolkitInstaller
from cloudgpu.remote.frozen import NotFrozen, parse_report, resolve_as_app, write_frozen
from tests.test_frozen_4_4 import Step, item, report
from tests.test_pip_as_app_0_1_fix import CALLER, Host, app_on_disk

SHA = "c943837899b16cbae2f619b8dd4f7bb6f07dd81a"  # what AI Toolkit's requirements_base.txt names
DIFFUSERS = "github.com/huggingface/diffusers"
ALLOW = frozenset({DIFFUSERS})
LINE = f"diffusers @ git+https://{DIFFUSERS}.git@{SHA}"
UPSTREAM = Path(__file__).parent / "fixtures" / "aitoolkit-upstream-e811eda"
VENV = "/fs/venvs/arm64/ai-toolkit"


def git_item(name="diffusers", version="0.39.0.dev0", url=f"https://{DIFFUSERS}.git",
             commit=SHA, **extra):
    """A report item as pip writes one for ``git+<url>@<commit>`` (PEP 610 direct URL)."""
    vcs = {"vcs": "git", "requested_revision": commit, "commit_id": commit}
    if commit is None:
        del vcs["commit_id"], vcs["requested_revision"]
    return {"metadata": {"name": name, "version": version},
            "download_info": {"url": url, "vcs_info": vcs, **extra},
            "is_direct": True, "requested": True}


@pytest.fixture
def app_reqs(tmp_path):
    path = tmp_path / "apps" / "ai-toolkit" / ".cloudgpu-requirements.txt"
    path.parent.mkdir(parents=True)
    path.write_text(f"git+https://{DIFFUSERS}.git@{SHA}\nnumpy\n")
    return str(path)


@pytest.fixture
def node_reqs(tmp_path):
    path = tmp_path / "apps" / "comfyui" / "custom_nodes" / "node" / "requirements.txt"
    path.parent.mkdir(parents=True)
    path.write_text(f"git+https://{DIFFUSERS}.git@{SHA}\nnumpy\n")
    return str(path)


# -- 1. an app's allowlisted git requirement freezes to its exact commit and installs ------------

def test_app_git_item_freezes_to_its_commit(app_reqs):
    """Catches: AI Toolkit's git diffusers refused (the 2026-12-06 phase3-v7 `up` failure), or
    frozen to anything but the allowlisted repository at the commit pip resolved."""
    step = Step(report(item("numpy", "1.26.4"), git_item()))
    lines = resolve_as_app(VENV, app_reqs, vcs_allow=ALLOW, step=step)
    assert lines == [LINE, "numpy==1.26.4"]
    path = write_frozen(lines, vcs_allow=ALLOW)
    try:
        assert open(path).read() == f"{LINE}\nnumpy==1.26.4\n"
    finally:
        os.unlink(path)


def test_frozen_git_line_is_built_from_the_allowlist_not_the_report(app_reqs):
    """Catches: the report's own URL text (case, a trailing slash) copied into the frozen line."""
    step = Step(report(git_item(name="Diffusers", url="https://GitHub.com/HuggingFace/Diffusers")))
    assert resolve_as_app(VENV, app_reqs, vcs_allow=ALLOW, step=step) == [LINE]


def test_aitoolkit_install_installs_the_frozen_git_line(tmp_path):
    """Catches: AI Toolkit's installer not passing its allowlist (so a fresh `up` still stops at
    "Installing AI Toolkit requirements..."), or the frozen file ubuntu's pip installs holding
    anything but the pinned git line and name==version lines, without --no-deps."""
    installer = app_on_disk(tmp_path, AIToolkitInstaller, venv=False)
    host = Host(installer, [False, True])
    git_report = report(item("pyyaml", "6.0"), git_item())
    real_step, real_run = host.app_step, host.run
    frozen_files = []

    def app_step(cmd, **kw):
        result = real_step(cmd, **kw)
        if "--report" in cmd:
            result = subprocess.CompletedProcess(cmd, 0, git_report, "")
        return result

    def run(cmd, **kw):
        if "--no-deps" in cmd and "-r" in cmd:
            frozen_files.append((list(cmd), open(cmd[cmd.index("-r") + 1]).read()))
        return real_run(cmd, **kw)

    host.app_step, host.run = app_step, run
    with ExitStack() as stack:
        host.stubs(stack)
        installer.install()
    [(cmd, text)] = [f for f in frozen_files if "cloudgpu-frozen." in f[0][f[0].index("-r") + 1]]
    assert text == f"{LINE}\npyyaml==6.0\n"
    assert cmd[1:4] == ["install", "--no-deps", "-r"]
    assert any(f"{CALLER}: --no-deps -r " in s and "cloudgpu-frozen." in s for s in host.pip_steps())
    assert host.apps_requirements_given_to_caller() == []
    assert aitoolkit.VCS_ALLOW == ALLOW  # only diffusers: nothing else upstream is from git


# -- 2. custom nodes: a VCS URL is refused, even an allowlisted one ------------------------------

def test_custom_node_git_item_refused_even_allowlisted(node_reqs):
    """Catches: the app exception reaching custom nodes (no allowlist given means none applies)."""
    step = Step(report(item("numpy", "1.26.4"), git_item()))
    with pytest.raises(NotFrozen, match="diffusers 0.39.0.dev0") as e:
        resolve_as_app(VENV, node_reqs, step=step)
    message = str(e.value)
    assert node_reqs in message and "package index" in message
    assert "never in a custom node's" in message


def test_custom_node_install_passes_no_allowlist(node_reqs, monkeypatch):
    """Catches: install_requirements_as_app (what comfylib and ComfyUI's installer call for
    custom nodes) defaulting to an allowlist, so a node could install from git."""
    monkeypatch.setattr(service, "resolve_as_app",
                        lambda *a, **kw: frozen.resolve_as_app(
                            *a, **{**kw, "step": Step(report(git_item()))}))
    monkeypatch.setattr(service, "pip_install", lambda *a, **kw: pytest.fail("pip ran"))
    monkeypatch.setattr(service, "torch_index_url", lambda: None)
    with pytest.raises(NotFrozen, match="never in a custom node's"):
        service.install_requirements_as_app(VENV, node_reqs, timeout=60)


def test_write_frozen_refuses_a_git_line_without_the_allowlist(tmp_path, monkeypatch):
    """Catches: write_frozen passing a git line nobody allowlisted (its strict check is the last
    thing before ubuntu's pip)."""
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    with pytest.raises(NotFrozen, match="name==version"):
        write_frozen(["numpy==1.26.4", LINE])
    assert os.listdir(tmp_path) == []


# -- 3. refused for an app too ------------------------------------------------------------------

REFUSED_FOR_APP = {
    "other-repository": git_item(url="https://github.com/evil/diffusers.git"),
    "lookalike-repository": git_item(url="https://github.com/huggingface/diffusers-evil.git"),
    "lookalike-host": git_item(url="https://github.com.evil.example/huggingface/diffusers.git"),
    "extra-path": git_item(url="https://github.com/huggingface/diffusers/tree/main"),
    "userinfo": git_item(url="https://x@github.com/huggingface/diffusers.git"),
    "port": git_item(url="https://github.com:8443/huggingface/diffusers.git"),
    "query": git_item(url="https://github.com/huggingface/diffusers.git?x=1"),
    "no-commit (branch or tag)": git_item(commit=None),
    "short-commit": git_item(commit=SHA[:12]),
    "upper-case-commit": git_item(commit=SHA.upper()),
    "http": git_item(url=f"http://{DIFFUSERS}.git"),
    "ssh": git_item(url=f"ssh://git@{DIFFUSERS}.git"),
    "git-scheme": git_item(url=f"git://{DIFFUSERS}.git"),
    "file-scheme": git_item(url="file:///fs/apps/ai-toolkit/diffusers"),
    "not-git": {**git_item(), "download_info": {"url": f"https://{DIFFUSERS}",
                                                 "vcs_info": {"vcs": "hg", "commit_id": SHA}}},
    "subdirectory": git_item(subdirectory="src"),
    "bad-name": git_item(name="diffusers;x"),
    "local-dir": item("localpkg", "1.0", url="file:///fs/apps/ai-toolkit/x", dir_info={}),
    "editable": item("edpkg", "1.0", url="file:///fs/apps/x", dir_info={"editable": True}),
    "direct-archive": {**item("direct", "1.0", url="https://example.com/direct-1.0.tar.gz"),
                       "is_direct": True},
}


@pytest.mark.parametrize("bad", list(REFUSED_FOR_APP.values()), ids=list(REFUSED_FOR_APP))
def test_refused_for_an_app(app_reqs, bad):
    """Catches: the allowlist widened by a URL that only looks like it (another repository or
    host, credentials, a port), a git item without an exact commit, another scheme, or anything
    else that isn't an allowlisted git commit or an index package."""
    step = Step(report(item("numpy", "1.26.4"), bad))
    with pytest.raises(NotFrozen) as e:
        resolve_as_app(VENV, app_reqs, vcs_allow=ALLOW, step=step)
    message = str(e.value)
    assert app_reqs in message
    assert "an app's requirements must come from a package index" in message
    assert DIFFUSERS in message and "40-hex commit" in message


@pytest.mark.parametrize("line", [
    LINE.replace(SHA, SHA[:39]), LINE.replace("https", "http"), LINE.replace(DIFFUSERS, "github.com/evil/x"),
    LINE + "\nevil==1", LINE + " ; x", "-e " + LINE.split(" @ ")[1], LINE.replace(".git@", "@"),
])
def test_write_frozen_refuses_other_git_lines(line, tmp_path, monkeypatch):
    """Catches: write_frozen's check loosened to anything that merely starts like a pinned line."""
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    with pytest.raises(NotFrozen, match="name==version or an allowlisted git commit"):
        write_frozen(["numpy==1.26.4", line], vcs_allow=ALLOW)
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("allow", ["github.com/huggingface/diffusers", {"GitHub.com/x/y"},
                                   {"gitlab.com/x/y"}, {"github.com/x"}])
def test_allowlist_entries_are_checked(allow):
    """Catches: an allowlist that is one string (so `in` matches substrings) or not a plain
    lower-case GitHub repository."""
    with pytest.raises((TypeError, ValueError)):
        parse_report(report(), vcs_allow=allow)


# -- 4. AI Toolkit's real upstream requirements --------------------------------------------------

def _flattened(tmp_path) -> list[str]:
    """Run the installer's own flattening script on the upstream fixture, as cloudgpu-app would."""
    app = tmp_path / "ai-toolkit"
    app.mkdir()
    for name in ("requirements.txt", "requirements_base.txt"):
        (app / name).write_text((UPSTREAM / name).read_text())
    out = app / ".cloudgpu-requirements.txt"
    subprocess.run([sys.executable, "-I", "-c", aitoolkit._FLATTEN_REQUIREMENTS,
                    str(app / "requirements.txt"), str(out)], check=True)
    return [line.strip() for line in out.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")]


def _report_for(lines: list[str]) -> str:
    """A report shaped like pip's for these requirements: each index requirement at its pinned
    version (or 1.0), each git one as pip reports a git commit, plus a transitive dependency."""
    items = [item("tqdm", "4.67.1")]
    for line in lines:
        git = re.fullmatch(r"git\+(https://[^@]+)@([0-9a-f]{40})", line)
        if git:
            items.append(git_item(url=git[1], commit=git[2]))
            continue
        name = re.match(r"[A-Za-z0-9._-]+", line)[0]
        pinned = re.search(r"==([^;\s]+)", line)
        items.append(item(name, pinned[1] if pinned else "1.0"))
    return report(*items)


def test_aitoolkit_upstream_requirements_freeze(tmp_path):
    """Catches: AI Toolkit's current upstream requirements (git diffusers at a commit, everything
    else from the index, torchcodec's pin dropped) not freezing with its own allowlist, or a git
    requirement in them from a repository the allowlist doesn't cover."""
    lines = _flattened(tmp_path)
    assert f"git+https://{DIFFUSERS}.git@{SHA}" in lines
    assert not any(line.startswith("torchcodec") for line in lines)
    frozen_lines = parse_report(_report_for(lines), "AI Toolkit's", vcs_allow=aitoolkit.VCS_ALLOW)
    assert LINE in frozen_lines
    assert [x for x in frozen_lines if " @ " in x] == [LINE]
    assert len(frozen_lines) == len(lines) + 1  # every requirement, plus tqdm
    path = write_frozen(frozen_lines, vcs_allow=aitoolkit.VCS_ALLOW)
    os.unlink(path)


def test_module_docstring_says_what_is_allowed_and_why():
    doc = frozen.__doc__
    assert "4.4-vcs" in doc and "gate 027" in doc and "fixed commit" in doc
    assert "custom node" in doc.lower() and "gate 007" in doc
