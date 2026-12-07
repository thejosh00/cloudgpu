"""8.7: README.md is true for main after 8.1-8.6b.

Reads README.md and checks every `cloudgpu ...` it tells someone to run (code-block lines,
the Commands tables and inline code spans) against the real click tree, the way
tests/test_skill_8_6a.py checks the skill: the command path exists, each option it names
exists, and a command that takes no arguments isn't shown with one (`status [host]`). Then
that the old flow and the old storage dir are gone and that idle termination, the skill's
place in the repo and the app registry are named.
"""
from __future__ import annotations

import re
import shlex
from pathlib import Path

import click
import pytest

from cloudgpu.cli import cli

REPO = Path(__file__).resolve().parent.parent
README = REPO / "README.md"

FORBIDDEN = ["cloudgpu setup", "cloudgpu recover", "config.json", ".cloudgpu/"]
REQUIRED = [
    "idle_terminate_minutes",
    "skills/launch-comfyui-instance",
    "src/cloudgpu/remote/apps/registry.py",
    "<persistent dir>/cloudgpu/",
]


def _text() -> str:
    return README.read_text()


def _snippets(text: str) -> list[str]:
    """Code-block lines (comments dropped) and inline code spans (which may wrap lines)."""
    blocks: list[str] = []
    prose: list[str] = []
    in_block = False
    for line in text.splitlines():
        if line.startswith("```"):
            in_block = not in_block
            prose.append("")
            continue
        if in_block:
            blocks.append(line.split("#", 1)[0])
        else:
            prose.append(line)
    spans = re.findall(r"`([^`]*)`", "\n".join(prose))
    return blocks + [" ".join(s.split()) for s in spans]


def _invocations(text: str) -> list[tuple[str, list[str]]]:
    out = []
    for s in _snippets(text):
        s = s.strip()
        if not s.startswith("cloudgpu "):
            continue
        # Usage notation: [optional], a|b, <placeholder>, a trailing "..." for repeats.
        cleaned = s.replace("[", " ").replace("]", " ").replace("|", " ").replace("...", " ")
        cleaned = cleaned.replace("<", "'<").replace(">", ">'")
        out.append((s, shlex.split(cleaned)[1:]))
    return out


def _resolve(words: list[str]) -> tuple[click.Command, list[str], str]:
    cmd: click.Command = cli
    path = ["cloudgpu"]
    rest = list(words)
    while isinstance(cmd, click.Group) and rest and not rest[0].startswith("-"):
        sub = cmd.commands.get(rest[0])
        assert sub is not None, f"`{' '.join(path + rest)}`: {' '.join(path)} has no command {rest[0]!r}"
        cmd, path = sub, path + [rest.pop(0)]
    return cmd, rest, " ".join(path)


def _options(cmd: click.Command) -> dict[str, click.Option]:
    ctx = click.Context(cmd, info_name=cmd.name)
    opts: dict[str, click.Option] = {}
    for p in cmd.get_params(ctx):
        if isinstance(p, click.Option):
            for o in [*p.opts, *p.secondary_opts]:
                opts[o] = p
    return opts


def _takes_arguments(cmd: click.Command) -> bool:
    return any(isinstance(p, click.Argument) for p in cmd.params)


def test_readme_names_cloudgpu_commands():
    paths = {_resolve(words)[2] for _, words in _invocations(_text())}
    for needed in ("cloudgpu up", "cloudgpu down", "cloudgpu provision", "cloudgpu status",
                   "cloudgpu ssh", "cloudgpu forward", "cloudgpu install"):
        assert needed in paths, f"README never shows `{needed}`"


def test_every_command_and_option_it_names_exists_on_the_cli():
    invocations = _invocations(_text())
    assert invocations, "found no `cloudgpu ...` in README"
    problems = []
    for shown, words in invocations:
        try:
            cmd, rest, path = _resolve(words)
        except AssertionError as e:
            problems.append(str(e))
            continue
        if isinstance(cmd, click.Group):
            # `cloudgpu lambda ...` / `cloudgpu lambda`: a reference to the group itself.
            if rest:
                problems.append(f"`{shown}`: `{path}` is a group, not a command")
            continue
        opts = _options(cmd)
        skip_value = False
        for word in rest:
            if word == "--":
                break
            if skip_value:
                skip_value = False
                continue
            if word.startswith("-"):
                flag = word.split("=", 1)[0]
                opt = opts.get(flag)
                if opt is None:
                    problems.append(f"`{shown}`: `{path}` has no option {flag}; it takes {sorted(opts)}")
                elif not opt.is_flag and "=" not in word:
                    skip_value = True
            elif not _takes_arguments(cmd):
                problems.append(f"`{shown}`: `{path}` takes no arguments, README gives it {word!r}")
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("word", FORBIDDEN)
def test_it_names_nothing_from_the_old_flow_or_old_storage_dir(word):
    assert word not in _text(), f"README still mentions {word!r}"


@pytest.mark.parametrize("word", REQUIRED)
def test_it_names_what_main_has_now(word):
    assert word in _text(), f"README never mentions {word!r}"


def test_idle_termination_is_in_the_config_example():
    toml_blocks = re.findall(r"```toml\n(.*?)```", _text(), re.S)
    assert any("idle_terminate_minutes" in b and "auto_terminate_hours" in b for b in toml_blocks), \
        "the config example doesn't show idle_terminate_minutes beside auto_terminate_hours"
