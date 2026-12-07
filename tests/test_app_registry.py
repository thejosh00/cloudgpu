"""One app registry (plan v2, 8.4): every list that names apps is a view of
``cloudgpu.remote.apps.registry.APPS``, so an app is added in one place."""

from __future__ import annotations

import cloudgpu.cli._init
import json
import os

import pytest
from click.testing import CliRunner

from cloudgpu import cli
from cloudgpu.local import apps, locks as local_locks, pins as local_pins
from cloudgpu.remote import __main__ as remote_main
from cloudgpu.remote import autoterminate as at
from cloudgpu.remote import locks as remote_locks
from cloudgpu.remote.apps import aitoolkit, comfyui
from cloudgpu.remote.pins import PINS_FILE

try:  # absent before 8.4: the fake-app test then fails on its first assertion, not on import
    from cloudgpu.remote.apps import registry
except ImportError:
    registry = None

R = at.Reading


class FakeInstaller:
    """Stands in for an AppInstaller; never instantiated here."""


@pytest.fixture
def fake_app(monkeypatch):
    """A fake app added to the registry and nowhere else."""
    assert registry is not None, "no app registry (cloudgpu.remote.apps.registry)"
    fake = registry.App(
        name="fakeapp",
        installer=FakeInstaller,
        ports=(7123,),
        is_service=True,
        sync_paths=("apps/fakeapp/out",),
        record_commits={"fakeapp": "commit"},
        lock_pins=("fakeapp",),
        activity=("read_fakeapp", "persistent_dir"),
    )
    monkeypatch.setattr(registry, "APPS", (*registry.APPS, fake))
    return fake


def test_a_fake_app_in_the_registry_alone_is_in_every_view(fake_app, tmp_path, monkeypatch):
    # Catches: a list that names apps by hand instead of reading the registry, so an app added
    # to the registry is missing from it (the bug 8.4 removes: five lists kept in step by hand).
    assert list(apps.AVAILABLE_APPS) == ["comfyui", "ai-toolkit", "fakeapp"]
    assert "fakeapp" in cloudgpu.cli._init.AVAILABLE_APPS
    r = CliRunner().invoke(cli.init, [str(tmp_path / "prof"), "--apps", "fakeapp"])
    assert r.exit_code == 0, r.output

    assert apps.app_ports(["comfyui", "fakeapp"]) == [8188, 7123]
    assert apps.service_apps(["fakeapp"]) == ["fakeapp"]
    assert apps.sync_paths({"sync": {"remote": "b"}}, ["fakeapp"], []) == ["apps/fakeapp/out"]

    assert remote_main.APP_INSTALLERS["fakeapp"] is FakeInstaller
    assert local_pins.RECORD_COMMITS["fakeapp"] == {"fakeapp": "commit"}
    assert remote_locks.LOCK_APPS["fakeapp"] == ("fakeapp",)
    assert local_locks.LOCK_APPS["fakeapp"] == ("fakeapp",)

    # The guard's sources: what `arm` records for the /etc copy, and what read_activity reads.
    assert at.app_activity()["fakeapp"] == ["read_fakeapp", "persistent_dir"]
    seen = {}
    monkeypatch.setattr(at, "read_gpu", lambda: R(at.IDLE, "0%"))
    monkeypatch.setattr(at, "read_comfyui", lambda: R(at.IDLE, "empty"))
    monkeypatch.setattr(at, "read_aitoolkit", lambda d: R(at.IDLE, "none"))
    monkeypatch.setattr(at, "read_fakeapp",
                        lambda d: seen.setdefault("dir", d) and R(at.ACTIVE, "fake busy"),
                        raising=False)
    reading = at.read_activity({"persistent_dir": str(tmp_path)})
    assert seen["dir"] == str(tmp_path)
    assert reading.state == at.ACTIVE and "fakeapp: fake busy" in reading.reason


# What b52e3e4 had, by hand, in each list.
B52_AVAILABLE_APPS = ["comfyui", "ai-toolkit"]
B52_PORTS = {"comfyui": (8188,), "ai-toolkit": (8675,)}
B52_SPECS = {
    "comfyui": dict(is_service=True, template_pkg="cloudgpu.templates.comfyui",
                    templates=("comfylib.py", "provision.py"),
                    sync_paths=("apps/comfyui/output", "apps/comfyui/input", "apps/comfyui/user")),
    "ai-toolkit": dict(is_service=True, template_pkg=None, templates=(),
                       sync_paths=("apps/ai-toolkit/datasets", "apps/ai-toolkit/output")),
}
B52_INSTALLERS = {"comfyui": comfyui.ComfyUIInstaller, "ai-toolkit": aitoolkit.AIToolkitInstaller}
B52_RECORD_COMMITS = {
    "comfyui": {"comfyui": "commit", "comfyui-manager": "manager_commit"},
    "ai-toolkit": {"ai-toolkit": "commit"},
}
B52_LOCK_APPS = {"comfyui": ("comfyui", "comfyui-manager"), "ai-toolkit": ("ai-toolkit",)}
B52_ACTIVITY_SOURCES = ["gpu", "comfyui", "ai-toolkit"]


def test_the_real_apps_views_are_what_they_were(monkeypatch, tmp_path):
    # Catches: the registry changing an app's order (comfyui is install's default), port,
    # service flag, templates, sync paths, installer, pins or activity sources.
    assert list(apps.AVAILABLE_APPS) == B52_AVAILABLE_APPS
    assert list(cloudgpu.cli._init.AVAILABLE_APPS) == B52_AVAILABLE_APPS
    assert list(apps.APPS) == B52_AVAILABLE_APPS
    for name, spec in apps.APPS.items():
        assert spec.name == name and spec.ports == B52_PORTS[name]
        for field, value in B52_SPECS[name].items():
            assert getattr(spec, field) == value, (name, field)
    assert apps.app_ports(["comfyui", "ai-toolkit"]) == [8188, 8675]
    assert dict(remote_main.APP_INSTALLERS) == B52_INSTALLERS
    assert list(remote_main.APP_INSTALLERS) == B52_AVAILABLE_APPS
    assert dict(local_pins.RECORD_COMMITS) == B52_RECORD_COMMITS
    assert dict(remote_locks.LOCK_APPS) == B52_LOCK_APPS

    called = {}
    for name in ("read_gpu", "read_comfyui"):
        monkeypatch.setattr(at, name, lambda n=name: called.setdefault(n, R(at.IDLE, "x")))
    monkeypatch.setattr(at, "read_aitoolkit",
                        lambda d: called.setdefault("read_aitoolkit", R(at.IDLE, d)))
    reading = at.read_activity({"persistent_dir": str(tmp_path)})
    assert set(called) == {"read_gpu", "read_comfyui", "read_aitoolkit"}
    assert [part.split(":")[0] for part in reading.reason.split("; ")] == B52_ACTIVITY_SOURCES
    assert str(tmp_path) in reading.reason


def test_every_pin_the_registry_names_is_in_pins_json():
    # Catches: an app's record or lock naming a pin remote/pins.json doesn't have, which would
    # only fail on an instance (KeyError in get_pin / lock_pins).
    with open(PINS_FILE) as f:
        pinned = set(json.load(f))
    named = {pin for pins in local_pins.RECORD_COMMITS.values() for pin in pins}
    named |= {pin for pins in remote_locks.LOCK_APPS.values() for pin in pins}
    assert named and named <= pinned, named - pinned


def test_the_comfyui_queue_url_uses_comfyuis_port():
    # Catches: the guard reading ComfyUI's queue on a port ComfyUI no longer listens on.
    assert at.COMFYUI_PORT == comfyui.COMFYUI_PORT
    assert at.COMFYUI_QUEUE_URL == f"http://127.0.0.1:{comfyui.COMFYUI_PORT}/queue"


def test_arm_records_the_app_readers_for_the_etc_copy(tmp_path, monkeypatch):
    # Catches: the standalone /etc copy (which can't import the registry) reading no app's
    # activity because arm didn't write the registry's readers into its config.
    installs = {}
    monkeypatch.setattr(at, "_sudo", lambda *cmd: None)
    monkeypatch.setattr(at, "_sudo_install", lambda c, dest, mode: installs.update({dest: c}))
    key = tmp_path / "k.env"
    key.write_text("LAMBDA_API_KEY=x\n")
    at.arm(1.0, "i-abc", str(key), "/lambda/nfs/fs1")
    conf = json.loads(installs[at.CONF_PATH])
    assert conf["activity"] == {"comfyui": ["read_comfyui"],
                                "ai-toolkit": ["read_aitoolkit", "persistent_dir"]}
    assert not os.path.exists(key)


def test_the_conf_decides_the_app_sources_and_a_bad_reader_name_is_unknown(monkeypatch):
    # Catches: the /etc copy ignoring the conf's readers, or calling a non-reader the conf names.
    monkeypatch.setattr(at, "read_gpu", lambda: R(at.IDLE, "0%"))
    monkeypatch.setattr(at, "terminate", lambda *a: pytest.fail("called a non-reader"))
    reading = at.read_activity({"persistent_dir": "/x",
                                "activity": {"other": ["terminate", "persistent_dir"]}})
    assert reading.state == at.UNKNOWN and "other: no activity reader 'terminate'" in reading.reason
