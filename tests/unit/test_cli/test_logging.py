"""Debug messages are shown only with ``--verbose`` (#460)."""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
from loguru import logger
from typer.testing import CliRunner

from openagent_eval.cli.main import app
from openagent_eval.cli.utils.logs import configure_logging

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def _restore_logging() -> Iterator[None]:
    yield
    configure_logging(verbose=True)


@pytest.mark.parametrize(
    ("args", "shown"),
    [
        (["doctor"], False),
        (["--verbose", "doctor"], True),
        (["doctor", "--verbose"], True),
    ],
)
def test_debug_messages_need_verbose(
    args: list[str], shown: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    CliRunner().invoke(app, args)

    logger.debug("a debug message")
    logger.warning("a warning")

    err = capsys.readouterr().err
    assert ("a debug message" in err) is shown
    assert "a warning" in err


def test_importing_the_sdk_leaves_logging_alone() -> None:
    code = (
        "from loguru import logger; import openagent_eval; "
        "import openagent_eval.core.engine; logger.debug('still here')"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert "still here" in result.stderr
