"""Config errors name their cause (#639)."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from openagent_eval.cli.main import app
from openagent_eval.config.discovery import broken_env_config
from openagent_eval.config.loader import load_config
from openagent_eval.exceptions import ConfigurationError

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("content", "kind"),
    [
        ("- dataset: data.json\n", "contains a list"),
        ("[]", "contains a list"),
        ("dataset", "contains plain text"),
        ("5", "contains a single value (5)"),
    ],
)
def test_config_that_is_not_a_mapping(tmp_path: Path, content: str, kind: str) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ConfigurationError) as error:
        load_config(path)

    assert "must be a mapping" in error.value.message
    assert error.value.message.endswith(kind)


def test_broken_env_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "config.yaml"
    monkeypatch.delenv("OAEVAL_CONFIG", raising=False)
    assert broken_env_config() is None
    monkeypatch.setenv("OAEVAL_CONFIG", "")
    assert broken_env_config() is None
    monkeypatch.setenv("OAEVAL_CONFIG", str(path))
    assert broken_env_config() == str(path)
    path.write_text("dataset: {path: d}", encoding="utf-8")
    assert broken_env_config() is None


def test_cli_names_a_broken_env_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config.yaml").write_text("dataset: {path: d}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(
        app, ["validate"], env={"OAEVAL_CONFIG": "missing[x].yaml"}
    )

    assert result.exit_code == 2
    # CI forces colours on
    output = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", result.stderr).split())
    assert "OAEVAL_CONFIG is set to missing[x].yaml, which isn't a file" in output
    assert "No configuration file found" not in output
