"""Tests for the ``oaeval mcp`` command."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from openagent_eval.cli.main import app

if TYPE_CHECKING:
    from pathlib import Path

    from openagent_eval.mcp.models import ServerSettings


def test_flags_become_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastmcp")
    seen: list[ServerSettings] = []
    monkeypatch.setattr("openagent_eval.mcp.server.serve", seen.append)

    result = CliRunner().invoke(
        app,
        ["mcp", "--project-dir", str(tmp_path), "--reports-dir", "runs"]
        + ["--max-items", "7", "--allow-agent-code", "--read-only"],
    )

    assert result.exit_code == 0, result.output
    assert seen[0].project_dir == tmp_path.resolve()
    assert seen[0].reports_dir == (tmp_path / "runs").resolve()
    assert (seen[0].max_items, seen[0].allow_agent_code) == (7, True)
    assert seen[0].read_only is True


def test_reports_folder_is_left_to_the_config_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("fastmcp")
    seen: list[ServerSettings] = []
    monkeypatch.setattr("openagent_eval.mcp.server.serve", seen.append)

    CliRunner().invoke(app, ["mcp", "--project-dir", str(tmp_path)])

    assert seen[0].reports_dir is None


def test_missing_extra_explains_how_to_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("server", "_fastmcp"):
        monkeypatch.delitem(sys.modules, f"openagent_eval.mcp.{name}", raising=False)
    monkeypatch.setitem(sys.modules, "fastmcp", None)

    result = CliRunner().invoke(app, ["mcp"])

    assert result.exit_code == 2
    assert result.stdout == ""
    assert "openagent-eval[mcp]" in result.stderr
