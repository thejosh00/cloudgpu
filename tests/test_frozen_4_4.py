"""Plan item 4.4 (part 1): resolve requirements as cloudgpu-app, freeze them to name==version.

app_step is stubbed: no sudo, no pip, no network. The stub records every command and returns a
canned pip installation report, so these check what is asked of pip as cloudgpu-app and what the
installer's own Python keeps from the report.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess

import pytest

from cloudgpu.remote import frozen
from cloudgpu.remote.frozen import NotFrozen, resolve_as_app, write_frozen
from cloudgpu.remote.run_as_app import CouldNotRun

INDEX = "https://download.pytorch.org/whl/cu124"
PYPI = "https://files.pythonhosted.org/packages/ab/cd"


def item(name, version, url=None, **info):
    url = url or f"{PYPI}/{name}-{version}-py3-none-any.whl"
    return {"metadata": {"name": name, "version": version},
            "download_info": {"url": url, **(info or {"archive_info": {"hashes": {}}})},
            "is_direct": False, "requested": True}


def report(*items, version="1"):
    return json.dumps({"version": version, "pip_version": "24.0", "install": list(items)})


class Step:
    """A stand-in for app_step: records each call, answers with ``out``/``err``/``code``."""

    def __init__(self, out="", err="", code=0):
        self.out, self.err, self.code = out, err, code
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, cmd, **kw):
        self.calls.append((list(cmd), kw))
        return subprocess.CompletedProcess(cmd, self.code, self.out, self.err)


@pytest.fixture
def reqs(tmp_path):
    path = tmp_path / "apps" / "comfyui" / "custom_nodes" / "node" / "requirements.txt"
    path.parent.mkdir(parents=True)
    path.write_text("Foo_Bar>=1\nnumpy\n")
    return str(path)


VENV = "/fs/venvs/arm64/comfyui"


def test_resolves_as_app_with_dry_run_report_never_installs(reqs):
    step = Step(report(item("numpy", "1.26.4")))
    resolve_as_app(VENV, reqs, step=step)
    assert len(step.calls) == 1
    cmd, kw = step.calls[0]
    assert cmd[:2] == [f"{VENV}/bin/pip", "install"]
    assert "--dry-run" in cmd and "--quiet" in cmd
    assert cmd[cmd.index("--report") + 1] == "-"
    assert cmd[cmd.index("-r") + 1] == reqs
    assert kw["capture"] is True and kw["env"].keys() == {"PATH"} and kw["timeout"]
    assert "-c" not in cmd and "--extra-index-url" not in cmd


def test_default_step_is_app_step():
    from cloudgpu.remote.run_as_app import app_step
    assert resolve_as_app.__kwdefaults__["step"] is app_step


def test_constraints_and_index_passed(reqs):
    step = Step(report())
    resolve_as_app(VENV, reqs, constraints="/tmp/c.txt", index_url=INDEX, step=step)
    cmd = step.calls[0][0]
    assert cmd[cmd.index("-c") + 1] == "/tmp/c.txt"
    assert cmd[cmd.index("--extra-index-url") + 1] == INDEX
    assert "--dry-run" in cmd


def test_good_report_sorted_normalised_deduped(reqs):
    step = Step(report(item("Pillow", "10.4.0"), item("Foo_Bar.baz", "1.0rc1"),
                       item("numpy", "1.26.4"), item("numpy", "1.26.4"),
                       item("torch", "2.5.1+cu124", url=f"{INDEX}/torch-2.5.1.whl")))
    assert resolve_as_app(VENV, reqs, step=step) == [
        "foo-bar-baz==1.0rc1", "numpy==1.26.4", "pillow==10.4.0", "torch==2.5.1+cu124"]


def test_nothing_new_is_empty(reqs):
    assert resolve_as_app(VENV, reqs, step=Step(report())) == []


def bad(reqs, *items, match):
    step = Step(report(item("numpy", "1.26.4"), *items))
    with pytest.raises(NotFrozen, match=match) as e:
        resolve_as_app(VENV, reqs, step=step)
    assert "package index" in str(e.value)
    assert reqs in str(e.value)
    return str(e.value)


def test_vcs_refused(reqs):
    bad(reqs, item("evil", "0.1", url="https://github.com/x/evil.git",
                   vcs_info={"vcs": "git", "commit_id": "abc"}), match="evil 0.1")


def test_local_dir_refused(reqs):
    bad(reqs, item("localpkg", "1.0", url="file:///fs/apps/comfyui/x", dir_info={}),
        match="localpkg")


def test_editable_refused(reqs):
    bad(reqs, item("edpkg", "1.0", url="file:///fs/apps/x", dir_info={"editable": True}),
        match="edpkg")


def test_file_url_archive_refused(reqs):
    bad(reqs, item("wheelpkg", "1.0", url="file:///fs/apps/x/wheelpkg-1.0-py3-none-any.whl"),
        match="wheelpkg")


def test_direct_url_refused(reqs):
    direct = item("direct", "1.0", url="https://example.com/direct-1.0.tar.gz")
    direct["is_direct"] = True
    bad(reqs, direct, match="direct 1.0")


def test_other_scheme_refused(reqs):
    bad(reqs, item("ftppkg", "1.0", url="ftp://example.com/ftppkg-1.0.tar.gz"), match="ftppkg")


@pytest.mark.parametrize("name,version", [
    ("foo bar", "1.0"), ("foo;x", "1.0"), ("foo", "1.0; os_name=='nt'"), ("foo", "1.0 @ x"),
    ("foo", "1.0\nevil==2"), ("foo", "../1.0"), ("-e", "1.0"), ("foo", ""), (None, "1.0"),
    ("foo", 1.0), ("foo", "1.0/x"),
])
def test_malformed_name_or_version_refused(reqs, name, version):
    it = item("placeholder", "1.0")
    it["metadata"] = {"name": name, "version": version}
    bad(reqs, it, match="can't be installed")


@pytest.mark.parametrize("it", ["numpy==1", 3, {"metadata": "x"}, {"metadata": {}},
                                {"metadata": {"name": "a", "version": "1"}}])
def test_malformed_item_refused(reqs, it):
    bad(reqs, it, match="#2|a")


def test_two_versions_refused(reqs):
    bad(reqs, item("numpy", "2.0.0"), match="numpy")


def test_all_offenders_named(reqs):
    msg = bad(reqs, item("one", "1", url="file:///a"), item("two", "2", url="file:///b"),
              match="one")
    assert "two" in msg and "numpy" not in msg.split("can't be installed")[1].split(".")[0]


@pytest.mark.parametrize("out", ["", "not json", "[]", report(version="2"),
                                 json.dumps({"version": "1"}),
                                 "Collecting numpy\n" + report()])
def test_not_a_report_refused(reqs, out):
    with pytest.raises(NotFrozen, match="report"):
        resolve_as_app(VENV, reqs, step=Step(out))


def test_old_pip_says_too_old(reqs):
    step = Step(code=2, err="\nUsage: pip install [options]\n\nno such option: --report\n")
    with pytest.raises(NotFrozen, match="too old"):
        resolve_as_app(VENV, reqs, step=step)


def test_pip_failure_shows_stderr_tail(reqs):
    err = "\n".join(f"line {i}" for i in range(100)) + "\nERROR: No matching distribution for x"
    with pytest.raises(NotFrozen, match="No matching distribution") as e:
        resolve_as_app(VENV, reqs, step=Step(code=1, err=err))
    assert "line 0\n" not in str(e.value)


def test_could_not_run_propagates(reqs):
    def refused(cmd, **kw):
        raise CouldNotRun("couldn't run as 'cloudgpu-app'")
    with pytest.raises(CouldNotRun):
        resolve_as_app(VENV, reqs, step=refused)


def test_write_frozen_0644_and_contents(tmp_path):
    path = write_frozen(["numpy==1.26.4", "torch==2.5.1+cu124"])
    try:
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o644
        assert open(path).read() == "numpy==1.26.4\ntorch==2.5.1+cu124\n"
    finally:
        os.unlink(path)


@pytest.mark.parametrize("line", ["numpy", "numpy>=1", "numpy==1 ; x", "-e /fs/apps/x",
                                  "-r /fs/apps/req.txt", "x @ file:///fs/apps/x",
                                  "numpy==1\nevil==2", "--index-url=https://e", "", 3])
def test_write_frozen_rejects_bad_lines(line, monkeypatch, tmp_path):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    with pytest.raises(NotFrozen, match="name==version"):
        write_frozen(["numpy==1.26.4", line])
    assert os.listdir(tmp_path) == []  # nothing written


def test_frozen_file_has_no_requirements_path(reqs):
    step = Step(report(item("numpy", "1.26.4"), item("foo-bar", "1.0")))
    path = write_frozen(resolve_as_app(VENV, reqs, step=step))
    try:
        text = open(path).read()
    finally:
        os.unlink(path)
    assert text == "foo-bar==1.0\nnumpy==1.26.4\n"
    assert "/" not in text and os.path.dirname(reqs) not in text and "apps" not in text


def test_module_docstring_documents_gap():
    doc = frozen.__doc__
    assert "gate 007" in doc and "names" in doc and ".pth" in doc
