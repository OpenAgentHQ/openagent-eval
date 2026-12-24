"""``oaeval validate`` must load the dataset, not only find the file (#460)."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import pytest
import yaml
from typer.testing import CliRunner

from openagent_eval.cli.main import app

if TYPE_CHECKING:
    from pathlib import Path


def _plain(text: str) -> str:
    """Drop colour codes, which CI forces on."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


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
    return result.exit_code, " ".join(_plain(result.output).split())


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


def _validate_config(tmp_path: Path, **sections: Any) -> tuple[int, str]:
    config = tmp_path / "config.yaml"
    values = {
        "llm": {"provider": "mock", "model": "mock"},
        "retriever": {"provider": "mock"},
        **sections,
    }
    config.write_text(yaml.safe_dump(values), encoding="utf-8")
    result = CliRunner().invoke(app, ["validate", str(config)])
    assert result.exception is None or isinstance(result.exception, SystemExit)
    # Rich wraps long lines, so compare without whitespace
    return result.exit_code, "".join(_plain(result.output).split())


def test_dataset_path_with_brackets_is_printed_literally(tmp_path: Path) -> None:
    dataset = tmp_path / "qa[red].json"
    dataset.write_text('[{"question": "a"}]', encoding="utf-8")

    code, output = _validate_config(tmp_path, dataset={"path": str(dataset)})

    assert code == 0
    assert "qa[red].json(1items)" in output


def test_hub_dataset_path_is_printed_literally(tmp_path: Path) -> None:
    dataset = {"path": "org/data[x]", "format": "hf"}

    _, output = _validate_config(tmp_path, dataset=dataset)

    assert "HuggingFaceHubdataset:org/data[x](notdownloaded)" in output


def test_config_error_is_printed_literally(tmp_path: Path) -> None:
    """Step 1 names the config file."""
    config = tmp_path / "config[red].txt"
    config.write_text("", encoding="utf-8")

    result = CliRunner().invoke(app, ["validate", str(config)])

    assert result.exit_code == 2
    step_1 = "".join(_plain(result.output).split()).split("FAILED", 1)[1]
    assert "config[red].txt" in step_1.split("Summary:", 1)[0]


def test_missing_dataset_error_is_printed_literally(tmp_path: Path) -> None:
    """Steps 2 and 4 both print the path."""
    missing = str(tmp_path / "qa[red].json")

    code, output = _validate_config(tmp_path, dataset={"path": missing})

    assert code == 2
    step_2 = output.split("3.Checking", 1)[0]
    assert "qa[red].json" in step_2


@pytest.mark.parametrize(
    "sections",
    [
        {"metrics": {"generation": ["[/x]"]}},
        {"llm": {"provider": "mock", "model": "m[/x]"}},
        {"report": {"output_dir": "OUT[/x]"}},
    ],
    ids=["metric", "model", "output-dir"],
)
def test_config_values_are_printed_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sections: dict[str, Any]
) -> None:
    monkeypatch.chdir(tmp_path)
    dataset = tmp_path / "data.json"
    dataset.write_text('[{"question": "a"}]', encoding="utf-8")

    _, output = _validate_config(tmp_path, dataset={"path": str(dataset)}, **sections)

    assert "[/x]" in output
    assert "Summary:" in output
