"""Debug messages are shown only with ``--verbose`` (#460)."""

from __future__ import annotations

import io
import logging
import subprocess
import sys
from contextlib import redirect_stderr
from typing import TYPE_CHECKING

import pytest
import typer
from loguru import logger
from typer.testing import CliRunner

from openagent_eval.cli.commands import diagnose_command, doctor_command
from openagent_eval.cli.main import app
from openagent_eval.cli.utils.logs import configure_logging

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def _restore_logging() -> Iterator[None]:
    yield
    restore = configure_logging(verbose=True)
    restore()


@pytest.mark.parametrize(
    ("args", "shown"),
    [
        (["doctor"], False),
        (["--verbose", "doctor"], True),
        (["doctor", "--verbose"], True),
        (["--verbose", "doctor", "--verbose"], True),
    ],
)
def test_debug_messages_need_verbose(
    args: list[str],
    shown: bool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    package = logging.getLogger("openagent_eval")
    original = (package.level, package.handlers.copy(), package.propagate)
    engine = logging.getLogger("openagent_eval.core.engine")

    def log_messages() -> None:
        logger.debug("a debug message")
        logger.warning("a warning")
        engine.debug("engine debug")
        engine.info("engine info")
        child = logging.getLogger("openagent_eval.core.test_child")
        monkeypatch.setattr(child, "level", logging.DEBUG)
        child.debug("child debug")
        engine.warning("engine warning")

    monkeypatch.setattr(
        "openagent_eval.cli.commands.doctor._check_config_files", log_messages
    )
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0
    assert "engine warning" not in result.stdout
    assert "engine warning" not in caplog.messages
    err = result.stderr
    assert ("a debug message" in err) is shown
    assert "a warning" in err
    assert err.count("engine debug") == int(shown)
    assert err.count("engine info") == int(shown)
    assert err.count("child debug") == int(shown)
    assert err.count("engine warning") == 1
    assert (package.level, package.handlers, package.propagate) == original


def test_importing_the_sdk_leaves_logging_alone() -> None:
    code = (
        "import logging; from loguru import logger; "
        "package = logging.getLogger('openagent_eval'); "
        "package.setLevel(logging.ERROR); import openagent_eval; "
        "import openagent_eval.core.engine; logger.debug('still here'); "
        "assert package.level == logging.ERROR and not package.handlers and package.propagate"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert "still here" in result.stderr


def test_direct_command_preserves_application_logging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = logging.getLogger("openagent_eval")
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    monkeypatch.setattr(package, "handlers", [handler])
    monkeypatch.setattr(package, "propagate", True)
    level = package.level

    with io.StringIO() as stream, redirect_stderr(stream):
        doctor_command(verbose=True, check_api=False)

    assert package.handlers == [handler]
    assert package.level == level
    assert package.propagate
    package.warning("after doctor")
    assert output.getvalue() == "after doctor\n"


def test_invalid_arguments_in_another_app_preserve_logging() -> None:
    other = typer.Typer()
    other.command()(diagnose_command)
    package = logging.getLogger("openagent_eval")
    original = (package.level, package.handlers.copy(), package.propagate)

    result = CliRunner().invoke(
        other, ["report.json", "--verbose", "--threshold", "bad"]
    )

    assert result.exit_code == 2
    assert (package.level, package.handlers, package.propagate) == original
