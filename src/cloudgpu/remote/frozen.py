"""Resolve requirements as cloudgpu-app, freeze them to ``name==version`` (plan item 4.4). Stdlib-only.

A custom node's requirements.txt, and an app's requirements.txt when there is no package lock,
live under ``apps/``, which cloudgpu-app can write. Once the venvs are read-only to cloudgpu-app,
installs into them run as ubuntu, and nothing cloudgpu-app can write may be handed to pip running
as ubuntu: a requirements file (or a copy of one) can name local paths, VCS URLs, ``-e`` and
setup code, and pip runs whatever builds them.

So such a file is only ever resolved, never installed, and only as cloudgpu-app: the venv's pip
runs ``install --dry-run --report -`` through app_step, and its JSON installation report comes
back as data. Here, in the installer's own Python, each package in it is kept only if it is a
strictly valid ``name==version`` downloaded from a package index; anything else (a direct
reference, a VCS URL, a local directory, a file:// URL, an editable) refuses the whole set,
naming it. The kept list goes into a file the installer writes (write_frozen), which ubuntu then
installs with ``--no-deps``, so pip as ubuntu sees only exact names and versions from its index.

One exception, for an app's own requirements only (4.4-vcs, gate 027 "Fix it"): an app whose
installer passes ``vcs_allow`` may have a requirement from git, if pip's report shows it is a git
URL over https to a repository on that allowlist and gives its exact commit (40 hex). It is
frozen to ``name @ git+https://<repository>.git@<commit>``, built from the allowlist entry and the
commit alone, and installed with ``--no-deps`` like the rest. The allowlist lives in cloudgpu's own
code (AI Toolkit's: ``github.com/huggingface/diffusers``, which its upstream requirements install
from git), never in anything under ``apps/``. What ubuntu's pip builds is then upstream's code at a
fixed commit: the same trust as a package from the index, whose build also runs as ubuntu. Custom
nodes' requirements never get an allowlist, so a VCS URL there is refused, even an allowlisted one;
so is any other VCS URL, a branch or tag without a commit, a non-https scheme, a local path, a
direct archive URL and ``-e``, for apps and custom nodes alike.

Known limit (decided at gate 007, "As the item suggests, gap documented"): the package *names*
are still chosen by a file cloudgpu-app can write. This keeps setup code from that file, and local
and VCS references, away from ubuntu's pip, but any package on the index can be named, and once
installed its own files (a ``.pth`` in site-packages, for example) run whenever the venv's Python
starts, including as ubuntu on the next install.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Collection
from urllib.parse import urlsplit

from .run_as_app import app_step

# PEP 508 names, and PEP 440 versions (public and local), as fullmatch patterns: neither can hold
# a space, ``;``, ``@``, ``/``, a newline or anything else pip would read as more than a version.
_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_VERSION = re.compile(
    r"(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*"
    r"(?:[-_.]?(?:a|b|c|rc|alpha|beta|pre|preview)[-_.]?[0-9]*)?"
    r"(?:-[0-9]+|[-_.]?(?:post|rev|r)[-_.]?[0-9]*)?"
    r"(?:[-_.]?dev[-_.]?[0-9]*)?"
    r"(?:\+[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*)?",
    re.IGNORECASE,
)
_INDEX_SCHEMES = ("https", "http")
FROM_INDEX = ("custom node and app requirements must come from a package index "
              "(name and version, no direct references, VCS URLs, local paths or -e)")


# A git requirement's exact commit, and an allowlist entry's shape: a GitHub repository, as
# ``github.com/<owner>/<repo>``, lower case (4.4-vcs).
_COMMIT = re.compile(r"[0-9a-f]{40}")
_REPO = re.compile(r"github\.com/[a-z0-9_.-]+/[a-z0-9_.-]+")
_VCS_LINE = re.compile(r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?) @ git\+https://"
                       r"(?P<repo>github\.com/[a-z0-9_.-]+/[a-z0-9_.-]+)\.git@[0-9a-f]{40}")


def _app_rule(vcs_allow: Collection[str]) -> str:
    return ("an app's requirements must come from a package index (name and version, no direct "
            "references, local paths or -e), or from git over https at an exact 40-hex commit of "
            "a repository its installer allowlists (" + ", ".join(sorted(vcs_allow)) + "); "
            "no other VCS URLs")


NODE_VCS = ("a VCS URL is allowed only in an app's own requirements, from a repository its "
            "installer allowlists; never in a custom node's")


class NotFrozen(RuntimeError):
    """The requirements can't be frozen to ``name==version`` lines from a package index."""


def normalise(name: str) -> str:
    """A PEP 503 normalised name: lower case, runs of ``-``, ``_`` and ``.`` become ``-``."""
    return re.sub(r"[-_.]+", "-", name).lower()


def valid_name(name) -> bool:
    return isinstance(name, str) and _NAME.fullmatch(name) is not None


def valid_version(version) -> bool:
    return isinstance(version, str) and _VERSION.fullmatch(version) is not None


def _describe(item, n: int) -> str:
    """How to name a report item in a message: its name (and version, URL) if it has them."""
    if not isinstance(item, dict):
        return f"report item #{n}"
    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    info = item.get("download_info") if isinstance(item.get("download_info"), dict) else {}
    what = f"{meta.get('name', f'report item #{n}')}"
    if meta.get("version"):
        what += f" {meta['version']}"
    if info.get("url"):
        what += f" ({info['url']})"
    return what


def _git_repository(url) -> str | None:
    """``github.com/<owner>/<repo>`` (lower case) for a plain https git URL to a GitHub
    repository, else None: no user, password, port, query, fragment or extra path."""
    if not isinstance(url, str):
        return None
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    if parts.scheme != "https" or parts.netloc.lower() != "github.com" or port is not None \
            or parts.query or parts.fragment or "@" in url:
        return None
    path = parts.path[:-4] if parts.path.endswith(".git") else parts.path
    repo = ("github.com" + path).lower()
    return repo if _REPO.fullmatch(repo) else None


def _vcs_line(item, vcs_allow: Collection[str]) -> str | None:
    """``name @ git+https://<repository>.git@<commit>`` for a report item pip would build from a
    git commit of an allowlisted repository, else None. The line is made from the allowlist entry
    and the commit id alone, so nothing else in the report reaches it."""
    meta, info = item.get("metadata"), item.get("download_info")
    name = meta.get("name")
    vcs = info.get("vcs_info")
    if not vcs_allow or not valid_name(name) or set(info) != {"url", "vcs_info"} \
            or not isinstance(vcs, dict) or vcs.get("vcs") != "git":
        return None
    commit, repo = vcs.get("commit_id"), _git_repository(info.get("url"))
    if repo is None or repo not in vcs_allow or not isinstance(commit, str) \
            or not _COMMIT.fullmatch(commit):
        return None
    return f"{normalise(name)} @ git+https://{repo}.git@{commit}"


def _frozen_line(item, vcs_allow: Collection[str] = ()) -> str | None:
    """``name==version`` for a report item installed from a package index, else (only with
    ``vcs_allow``, an app's own) its pinned git line (_vcs_line), else None."""
    if not isinstance(item, dict):
        return None
    meta, info = item.get("metadata"), item.get("download_info")
    if not isinstance(meta, dict) or not isinstance(info, dict):
        return None
    if "vcs_info" in info:
        return _vcs_line(item, vcs_allow)
    if item.get("is_direct"):
        return None
    name, version = meta.get("name"), meta.get("version")
    if not valid_name(name) or not valid_version(version):
        return None
    if "vcs_info" in info or "dir_info" in info:
        return None
    url = info.get("url")
    if not isinstance(url, str) or urlsplit(url).scheme.lower() not in _INDEX_SCHEMES \
            or not urlsplit(url).netloc:
        return None
    return f"{normalise(name)}=={version}"


def parse_report(text: str, requirements: str = "the requirements", *,
                 vcs_allow: Collection[str] = ()) -> list[str]:
    """The sorted, de-duplicated ``name==version`` lines in a pip installation report (JSON,
    version "1"). Raises NotFrozen naming every item that isn't from a package index, or if
    ``text`` isn't such a report. Only data is read; nothing in the report is run.

    ``vcs_allow`` (``github.com/<owner>/<repo>`` entries) is for an app's own requirements only,
    passed by its installer from cloudgpu's code: an item pip would build from a git commit of one
    of those repositories is kept as its pinned git line (_vcs_line). Custom nodes pass none."""
    vcs_allow = _check_allowlist(vcs_allow)
    try:
        report = json.loads(text)
    except ValueError as e:
        raise NotFrozen(f"pip's report for {requirements} isn't JSON ({e})") from e
    if not isinstance(report, dict) or report.get("version") != "1" \
            or not isinstance(report.get("install"), list):
        raise NotFrozen(f"pip's report for {requirements} isn't an installation report "
                        f"version 1")
    lines: dict[str, str] = {}
    refused = []
    vcs_refused = False
    for n, item in enumerate(report["install"], 1):
        line = _frozen_line(item, vcs_allow)
        if line is None:
            refused.append(_describe(item, n))
            vcs_refused = vcs_refused or _is_vcs(item)
            continue
        name = re.split(r"==| @ ", line, maxsplit=1)[0]
        if lines.setdefault(name, line) != line:
            refused.append(f"{name} (two versions: {lines[name]} and {line})")
    if refused:
        if vcs_allow:
            rule = _app_rule(vcs_allow)
        else:
            rule = FROM_INDEX + (f"; {NODE_VCS}" if vcs_refused else "")
        raise NotFrozen(f"{requirements} can't be installed: " + "; ".join(refused)
                        + f". {rule}")
    return sorted(lines.values())


def _is_vcs(item) -> bool:
    info = item.get("download_info") if isinstance(item, dict) else None
    return isinstance(info, dict) and "vcs_info" in info


def _check_allowlist(vcs_allow: Collection[str]) -> frozenset[str]:
    """``vcs_allow`` as a frozenset, each entry exactly ``github.com/<owner>/<repo>``."""
    if isinstance(vcs_allow, str):
        raise TypeError("vcs_allow is a collection of repositories, not one string")
    bad = [r for r in vcs_allow if not isinstance(r, str) or not _REPO.fullmatch(r)]
    if bad:
        raise ValueError(f"not github.com/<owner>/<repo> in lower case: {bad!r}")
    return frozenset(vcs_allow)


def _tail(text: str, lines: int = 20) -> str:
    return "\n".join((text or "").strip().splitlines()[-lines:]) or "no output"


def resolve_as_app(venv_dir: str, requirements: str, *, constraints: str | None = None,
                   index_url: str | None = None, vcs_allow: Collection[str] = (), step=app_step,
                   timeout: float = 1800) -> list[str]:
    """Resolve ``requirements`` against the venv as cloudgpu-app, without installing anything,
    and return what would be installed as sorted ``name==version`` lines (empty if nothing new).

    ``requirements`` is cloudgpu-app-writable, so only cloudgpu-app's pip ever reads it, with
    ``--dry-run``; its report is parsed here as data (parse_report). ``constraints`` (a pip ``-c``
    file, as locks.node_constraints writes) and ``index_url`` (the torch CUDA index, as an extra
    index) shape the resolution as they would an install. ``vcs_allow`` is an app's own git
    allowlist (parse_report); custom nodes never pass one. Raises NotFrozen if pip is too old for
    ``--report``, can't resolve, or names anything not from a package index; CouldNotRun if the
    step can't run as cloudgpu-app.
    """
    pip = os.path.join(venv_dir, "bin", "pip")
    cmd = [pip, "install", "--dry-run", "--quiet", "--report", "-", "-r", requirements]
    if constraints:
        cmd += ["-c", constraints]
    if index_url:
        cmd += ["--extra-index-url", index_url]
    result = step(cmd, env={"PATH": os.environ.get("PATH", os.defpath)}, capture=True,
                  timeout=timeout, check=False)  # CouldNotRun propagates: never a fallback
    if result.returncode != 0:
        err = result.stderr or ""
        if "no such option: --report" in err or "no such option: --dry-run" in err:
            raise NotFrozen(f"The venv's pip ({pip}) is too old to resolve {requirements} "
                            f"without installing (it has no `install --dry-run --report`, pip "
                            f"22.2 or later); rebuild the venv to upgrade it")
        raise NotFrozen(f"pip couldn't resolve {requirements} (exit {result.returncode}):\n"
                        f"{_tail(err)}")
    return parse_report(result.stdout or "", requirements, vcs_allow=vcs_allow)


def write_frozen(lines: list[str], *, vcs_allow: Collection[str] = ()) -> str:
    """Write ``lines`` (each exactly ``name==version``, or, for a repository in ``vcs_allow``,
    ``name @ git+https://<repository>.git@<40-hex commit>``) to a new temp file, 0644, and return
    its path; the caller deletes it. Runs as the installer's user (not cloudgpu-app), so
    cloudgpu-app can't change what ubuntu's pip then installs from it. Raises NotFrozen, writing
    nothing, if a line is anything else."""
    vcs_allow = _check_allowlist(vcs_allow)
    bad = []
    for line in lines:
        if not isinstance(line, str):
            bad.append(repr(line))
            continue
        pinned = _VCS_LINE.fullmatch(line)
        if pinned and pinned["repo"] in vcs_allow:
            continue
        name, sep, version = line.partition("==")
        if not sep or not valid_name(name) or not valid_version(version):
            bad.append(repr(line))
    if bad:
        raise NotFrozen("not name==version"
                        + (" or an allowlisted git commit" if vcs_allow else "")
                        + ": " + ", ".join(bad))
    fd, path = tempfile.mkstemp(prefix="cloudgpu-frozen.", suffix=".txt")
    try:
        with os.fdopen(fd, "w") as f:
            f.write("".join(line + "\n" for line in lines))
        os.chmod(path, 0o644)
    except BaseException:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
    return path
