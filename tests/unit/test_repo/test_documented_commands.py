"""Every ``oaeval`` command in the docs must parse with the current CLI (#539)."""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import typer
from typer.core import TyperGroup
from typer.main import get_command

from openagent_eval.cli.main import app

if TYPE_CHECKING:
    from collections.abc import Iterator

# Some Typer versions bundle Click, so take the class from Typer.
UsageError: Any = typer.BadParameter.__mro__[1]

ROOT = Path(__file__).resolve().parents[3]
# History, and a design that may differ from what was built.
SKIPPED = ("CHANGELOG.md", "changelog.d", "docs/rfcs")
FENCE = re.compile(r"^ *(```+|~~~+)(.*)$")
# "oaeval" at the start of a line, after a prompt, "uv run", variables or "&&".
COMMAND = re.compile(
    r"^(?:\$ )?(?:\w+=\S+ )*(?:.*(?:&&|;|then|if) )?(?:uv run )?(oaeval .+)$"
)
INLINE = re.compile(r"(?<!`)`(oaeval [^`\n]+)`(?!`)")
# What ends a command in a shell.
SHELL_OPERATORS = {"|", "||", "&&", ";", ">", ">>", "2>", "&"}


def _documents() -> list[Path]:
    paths = [*ROOT.glob("*.md"), ROOT / "llms.txt"]
    for folder in ("docs", "examples", "plugins"):
        paths += ROOT.joinpath(folder).rglob("*.md")
    return sorted(
        path
        for path in paths
        if not path.relative_to(ROOT).as_posix().startswith(SKIPPED)
    )


def _commands(text: str) -> Iterator[tuple[int, str, bool]]:
    """Yield (line number, command, whether it is in a code block)."""
    fence = ""
    pending = ""
    start = 0
    for number, line in enumerate(text.splitlines(), 1):
        if marker := FENCE.match(line):
            if not fence:
                fence = marker[1]
            elif marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
            pending = ""
            continue
        if not fence:
            for inline in INLINE.finditer(line):
                yield number, inline[1], False
            continue
        start = start if pending else number
        pending += line.strip()
        if pending.endswith("\\"):
            pending = pending[:-1].rstrip() + " "
            continue
        if match := COMMAND.match(pending):
            yield start, match[1], True
        pending = ""


def _arguments(command: str) -> list[str]:
    """Split a command as a shell does, up to a comment or an operator."""
    words = []
    for word in shlex.split(command, comments=True)[1:]:
        if word in SHELL_OPERATORS:
            break
        words.append(word.rstrip(";"))
    return words


def _problem(command: str, in_block: bool) -> str | None:
    """Parse *command* without running it and return what is wrong with it."""
    if re.search(r"<[\w -]+>|\[[\w -]+\]|\.\.\.|\u2026", command):
        return None  # a usage line with placeholders
    words = _arguments(command)
    current: Any = get_command(app)
    context: Any = None
    try:
        while True:
            context = current.make_context(current.name, words, parent=context)
            for option in current.params:
                values = context.params.get(option.name or "")
                if getattr(option, "multiple", False) and any(
                    "," in str(v) for v in values or ()
                ):
                    return f"{option.opts[0]} takes one value; repeat it for more"
            rest = [*context._protected_args, *context.args]
            if not isinstance(current, TyperGroup) or not rest:
                return None
            _, current, words = current.resolve_command(context, rest)
    except typer.Exit:
        return None  # --help or --version
    except UsageError as error:
        # Prose may name a command without its arguments.
        if type(error).__name__ == "MissingParameter" and not in_block:
            return None
        message = str(error.format_message())
        # The docs name example files, which don't have to exist here.
        return None if message.endswith("does not exist.") else message


@pytest.mark.parametrize(
    "path", _documents(), ids=lambda path: path.relative_to(ROOT).as_posix()
)
def test_documented_commands_parse(path: Path) -> None:
    problems = [
        f"{path.relative_to(ROOT)}:{line}: {command}\n    {problem}"
        for line, command, in_block in _commands(path.read_text(encoding="utf-8"))
        if (problem := _problem(command, in_block))
    ]
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize(
    "command",
    [
        "oaeval run --config config.yaml",
        "oaeval report latest --json",
        "oaeval compare a b --metrics x y",
        "oaeval compare a b --metrics x,y",
        "oaeval nosuch",
        "oaeval audit ./docs --output xml",
        "oaeval compare a",
    ],
)
def test_a_wrong_command_is_found(command: str) -> None:
    assert _problem(command, in_block=True)


def test_commands_are_found_in_a_document() -> None:
    text = (
        "Use `oaeval run` or ``x``.\n\n```bash\n# a comment\n"
        "$ oaeval run a.yaml \\\n    --dry-run  # comment\n"
        "KEY=1 uv run oaeval list | head\npip install x && oaeval doctor\n```\n"
        "`oaeval --json report latest`\n"
    )
    found = list(_commands(text))
    assert [(line, in_block) for line, _, in_block in found] == [
        (1, False),
        (5, True),
        (7, True),
        (8, True),
        (10, False),
    ]
    assert _arguments(found[1][1]) == ["run", "a.yaml", "--dry-run"]
    assert _arguments(found[2][1]) == ["list"]
