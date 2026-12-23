"""``oaeval validate`` must load the dataset, not only find the file (#460)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from openagent_eval.cli.main import app

if TYPE_CHECKING:
    from pathlib import Path


def _validate(tmp_path: Path, content: str) -> tuple[int, str]:
    dataset = tmp_path / "data.json"
    dataset.write_text(content, encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text(
        f"dataset:\n  path: {dataset.as_posix()}\n"
        "llm:\n  provider: mock\n  model: mock\n"
        "retriever:\n  provider: mock\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["validate", str(config)])
    return result.exit_code, " ".join(result.output.split())


def test_valid_dataset_reports_its_size(tmp_path: Path) -> None:
    code, output = _validate(tmp_path, '[{"question": "a"}, {"question": "b"}]')

    assert code == 0
    assert "(2 items)" in output


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ("{not json", "Invalid JSON"),
        ("[]", "Dataset is empty"),
        ('[{"q": "no question"}]', "Missing required field 'question'"),
    ],
)
def test_unloadable_dataset_fails(tmp_path: Path, content: str, reason: str) -> None:
    code, output = _validate(tmp_path, content)

    assert code == 2
    assert reason in output


@pytest.mark.parametrize(
    ("content", "detail"),
    [
        # Pydantic detail in square brackets must reach the summary literally
        ('[{"question": "a", "ground_truth": 5}]', "[type=string_type, input_value=5"),
        # Brackets that look like Rich markup must not crash the summary
        ('[{"question": "a", "ground_truth": ["[/x]"]}]', "[/x]"),
    ],
)
def test_error_details_are_printed_literally(
    tmp_path: Path, content: str, detail: str
) -> None:
    code, output = _validate(tmp_path, content)

    # Step 4 also prints the error, so check the summary that comes last
    summary = output.rsplit("Summary:", 1)[-1]
    assert code == 2
    assert detail in summary


def test_unreadable_dataset_fails_without_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _deny(*_args: object, **_kwargs: object) -> None:
        raise PermissionError("Permission denied")

    monkeypatch.setattr("openagent_eval.cli.commands.validate.load_dataset", _deny)
    code, output = _validate(tmp_path, '[{"question": "a"}]')

    assert code == 2
    assert "Dataset can't be loaded" in output
    assert "Permission denied" in output
