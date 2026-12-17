"""Compare several configs on one dataset with a single `oaeval run` (#356)."""

import json
import shutil
from pathlib import Path

from rich.text import Text

from openagent_eval.cli.main import app

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "variant-comparison"


def _copy_example(tmp_path: Path) -> str:
    shutil.copytree(EXAMPLE, tmp_path / "examples" / EXAMPLE.name)
    return f"examples/{EXAMPLE.name}/config.yaml"


def test_run_ranks_variants_and_saves_each_report(runner, monkeypatch, tmp_path):
    config = _copy_example(tmp_path)
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["--json", "run", config])
    assert result.exit_code == 0, result.output
    plain = Text.from_ansi(result.output).plain
    payload = json.loads(plain[plain.index("{") :])

    assert payload["winner"] == "top-3"
    assert [r["name"] for r in payload["ranking"]] == ["top-3", "top-2", "top-1"]
    assert [r["rank"] for r in payload["ranking"]] == [1, 2, 3]
    for entry in payload["ranking"]:
        saved = json.loads(Path(entry["report_path"]).read_text(encoding="utf-8"))
        assert saved["metadata"]["variant"] == entry["name"]
        assert saved["summary"]["total_items"] == 2
    assert (
        Path(payload["comparison_path"])
        .read_text(encoding="utf-8")
        .count("WINNER: top-3")
        == 1
    )


def test_terminal_output_and_dry_run(runner, monkeypatch, tmp_path):
    config = _copy_example(tmp_path)
    monkeypatch.chdir(tmp_path)

    dry = runner.invoke(app, ["run", config, "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "Variants (3)" in Text.from_ansi(dry.output).plain
    assert not (tmp_path / "reports").exists()

    result = runner.invoke(app, ["run", config])
    assert result.exit_code == 0, result.output
    plain = Text.from_ansi(result.output).plain
    assert "Variant Comparison Report" in plain
    assert "WINNER: top-3" in plain
    assert len(list((tmp_path / "reports").glob("*.json"))) == 3


def test_invalid_variant_exits_with_an_error(runner, monkeypatch, tmp_path):
    config = _copy_example(tmp_path)
    path = tmp_path / config
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "{k: 3}", "{k: 3}\n    max_workers: 0"
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["run", config])
    assert result.exit_code == 1, result.output
    assert "Variant 'top-3'" in Text.from_ansi(result.output).plain
