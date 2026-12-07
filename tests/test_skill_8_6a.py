"""8.6a: the launch-comfyui-instance skill lives in the repo as a thin wrapper around up/status/down.

Reads skills/launch-comfyui-instance/SKILL.md and checks it against the real click tree, so a
command or option that is renamed or removed later turns this red instead of leaving the skill
telling an agent to run something that no longer exists.
"""
from __future__ import annotations

import re
import shlex
from pathlib import Path

import click
import pytest

from cloudgpu.cli import cli

REPO = Path(__file__).resolve().parent.parent
SKILL_DIR = REPO / "skills" / "launch-comfyui-instance"
SKILL = SKILL_DIR / "SKILL.md"

FORBIDDEN = ["setup", "recover", "install --app", "poll_launch", "config.json", "~/.claude/skills"]


def _text() -> str:
    assert SKILL.is_file(), f"missing {SKILL}"
    return SKILL.read_text()


def _front_matter(text: str) -> dict[str, str]:
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    assert m, "SKILL.md has no front matter"
    fields = {}
    for line in m.group(1).splitlines():
        key, sep, value = line.partition(":")
        assert sep, f"front matter line isn't 'key: value': {line!r}"
        fields[key.strip()] = value.strip()
    return fields


def _invocations(text: str) -> list[list[str]]:
    """Every `cloudgpu ...` the skill tells someone to run: code-block lines and inline code spans."""
    snippets = []
    in_block = False
    for line in text.splitlines():
        if line.startswith("```"):
            in_block = not in_block
            continue
        if in_block:
            snippets.append(line.split("#", 1)[0])
        else:
            snippets.extend(re.findall(r"`([^`]*)`", line))
    out = []
    for s in snippets:
        s = s.strip()
        if s.startswith("cloudgpu "):
            out.append(shlex.split(s.replace("<", "'<").replace(">", ">'"))[1:])
    return out


def _resolve(words: list[str]) -> tuple[click.Command, list[str], str]:
    cmd: click.Command = cli
    path = ["cloudgpu"]
    rest = list(words)
    while isinstance(cmd, click.Group) and rest and not rest[0].startswith("-"):
        sub = cmd.commands.get(rest[0])
        assert sub is not None, f"`{' '.join(path + rest)}`: {' '.join(path)} has no command {rest[0]!r}"
        cmd, path = sub, path + [rest.pop(0)]
    assert not isinstance(cmd, click.Group), f"`{' '.join(path)}` is a group, not a command"
    return cmd, rest, " ".join(path)


def _accepted_options(cmd: click.Command) -> set[str]:
    ctx = click.Context(cmd, info_name=cmd.name)
    opts = set()
    for p in cmd.get_params(ctx):
        if isinstance(p, click.Option):
            opts.update(p.opts)
            opts.update(p.secondary_opts)
    return opts


def test_front_matter_names_the_skill_and_describes_it():
    fm = _front_matter(_text())
    assert fm.get("name") == "launch-comfyui-instance"
    desc = fm.get("description", "")
    assert desc, "description is empty"
    assert "cloudgpu up" in desc
    assert "ComfyUI" in desc and "Lambda" in desc


def test_it_tells_you_to_run_up_status_forward_ssh_and_down():
    used = {_resolve(words)[2] for words in _invocations(_text())}
    for needed in ("cloudgpu up", "cloudgpu status", "cloudgpu forward", "cloudgpu ssh", "cloudgpu down"):
        assert needed in used, f"the skill never says to run `{needed}`"


def test_every_command_and_option_it_names_exists_on_the_cli():
    invocations = _invocations(_text())
    assert invocations, "found no `cloudgpu ...` lines"
    for words in invocations:
        cmd, rest, path = _resolve(words)
        accepted = _accepted_options(cmd)
        for word in rest:
            if word == "--":
                break
            if word.startswith("-"):
                flag = word.split("=", 1)[0]
                assert flag in accepted, f"`{path}` has no option {flag}; it takes {sorted(accepted)}"


@pytest.mark.parametrize("word", FORBIDDEN)
def test_it_names_nothing_from_the_old_flow(word):
    assert word.lower() not in _text().lower(), f"SKILL.md still mentions {word!r}"


def test_no_scripts_beside_it():
    _text()
    assert not (SKILL_DIR / "scripts").exists()
    assert [p.name for p in SKILL_DIR.iterdir()] == ["SKILL.md"]
