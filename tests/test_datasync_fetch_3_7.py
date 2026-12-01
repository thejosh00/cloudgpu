"""Item 3.7: the rclone download sends cloudgpu's own User-Agent.

downloads.rclone.org answers Python's default ``Python-urllib/3.x`` with 403, so the
real ``_fetch`` must send a header of its own. No network: ``urlopen`` is replaced by a
recorder that captures the request it is given and returns a local body.
"""

from __future__ import annotations

import io
import urllib.request

from cloudgpu.remote import datasync_setup as ds


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def test_fetch_sends_cloudgpu_user_agent(tmp_path, monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["req"] = req
        seen["timeout"] = timeout
        return _Response(b"zip-bytes")

    monkeypatch.setattr(ds.urllib.request, "urlopen", fake_urlopen)
    url = ds.rclone_url("amd64")
    dest = tmp_path / "rclone.zip"

    ds._fetch(url, str(dest))

    req = seen["req"]
    assert isinstance(req, urllib.request.Request), "a bare URL sends Python-urllib's User-Agent"
    ua = req.get_header("User-agent")
    assert ua, "no User-Agent header set"
    assert not ua.startswith("Python-urllib")
    assert ua.startswith("cloudgpu/")
    assert req.full_url == url
    assert seen["timeout"] == 120
    assert dest.read_bytes() == b"zip-bytes"
