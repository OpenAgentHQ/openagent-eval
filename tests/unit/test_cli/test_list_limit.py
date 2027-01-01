"""``oaeval list`` must reject a limit below 1 (#745)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from openagent_eval.cli.main import app

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_list_rejects_limit_below_one(tmp_path: Path, limit: str) -> None:
    """A limit below 1 would silently hide reports."""
    result = CliRunner().invoke(
        app, ["list", "--output-dir", str(tmp_path), "--limit", limit]
    )

    assert result.exit_code == 2
    assert "limit" in result.output
