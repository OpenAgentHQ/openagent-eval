"""``oaeval run`` for a config with ``variants``: run, save and rank each one."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.console import Console  # noqa: TC002 - For get_type_hints()
from rich.markup import escape

from openagent_eval.cli.utils.helpers import get_report_generator
from openagent_eval.config.models import Config  # noqa: TC001 - For get_type_hints()
from openagent_eval.core.variants import (
    VariantRunError,
    run_variants,
    variant_configs,
)
from openagent_eval.exceptions import ConfigurationError, OpenAgentEvalError
from openagent_eval.reports.comparison import ComparisonReport
from openagent_eval.reports.manager import ReportManager

_FORMAT_EXTENSIONS = {"markdown": ".md", "html": ".html"}

if TYPE_CHECKING:
    from openagent_eval.core.variants import VariantRun


def run_variant_comparison(
    config: Config,
    dataset_items: list[dict[str, Any]],
    console: Console,
    *,
    json_output: bool,
) -> None:
    """Evaluate every variant, save one report each plus the comparison.

    If a variant fails, the reports of the variants that finished before it
    are still saved, and their paths are part of the error.

    Raises:
        ConfigurationError: If a variant is invalid or its evaluation fails.
    """
    start = time.time()
    output_dir = Path(config.report.output_dir)
    try:
        run = asyncio.run(run_variants(config, dataset_items))
    except VariantRunError as e:
        raise ConfigurationError(
            message=_failure_message(e, output_dir, config.report.output.value)
        ) from e
    except OpenAgentEvalError as e:
        raise ConfigurationError(message=f"Variant run failed: {e}") from e
    except Exception as e:
        raise ConfigurationError(message=f"Variant run failed: {e}") from e

    report_paths = _save_reports(run, output_dir, config.report.output.value)
    comparison_path = ComparisonReport().generate_to_file(
        run.comparison, _comparison_path(output_dir)
    )
    elapsed = time.time() - start

    if json_output:
        console.print(
            json.dumps(
                _json_result(run, report_paths, comparison_path, elapsed), indent=2
            )
        )
        return
    console.print(escape(run.render()))
    console.print("\n[bold]Reports:[/bold]")
    for name, path in report_paths.items():
        console.print(f"  {escape(name)}: {path}")
    console.print(f"  comparison: {comparison_path}")


def _save_reports(
    run: VariantRun, output_dir: Path, format_name: str
) -> dict[str, Path]:
    """Save each variant's JSON report, plus ``report.output`` as a file.

    As in a single run, ``markdown`` and ``html`` are written next to the JSON
    report with the same name. ``terminal`` and ``json`` add no file: the
    ranking is printed and the saved reports are JSON already.
    """
    manager = ReportManager()
    ext = _FORMAT_EXTENSIONS.get(format_name)
    generator = get_report_generator(format_name) if ext else None
    paths: dict[str, Path] = {}
    for name, report in run.reports.items():
        paths[name] = manager.save_report(report, output_dir)
        if generator is not None:
            generator.generate_to_file(report, output_dir / f"{paths[name].stem}{ext}")
    return paths


def _comparison_path(output_dir: Path) -> Path:
    """A ``comparison-<time>.txt`` path that no earlier run has used."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = output_dir / f"comparison-{stamp}.txt"
    counter = 1
    while path.exists():
        path = output_dir / f"comparison-{stamp}-{counter}.txt"
        counter += 1
    return path


def _failure_message(error: VariantRunError, output_dir: Path, format_name: str) -> str:
    """The error, plus where the reports of the finished variants went."""
    message = f"Variant run failed: {error.message}"
    if not error.run.reports:
        return message
    paths = _save_reports(error.run, output_dir, format_name)
    saved = ", ".join(f"{name}: {path}" for name, path in paths.items())
    return f"{message}\nReports of the variants that finished were saved: {saved}"


def _json_result(
    run: VariantRun,
    report_paths: dict[str, Path],
    comparison_path: Path,
    elapsed: float,
) -> dict[str, object]:
    leaders = [r.name for r in run.ranking if r.rank == 1 and r.overall is not None]
    return {
        "status": "success",
        "elapsed_seconds": round(elapsed, 2),
        "winner": leaders[0] if len(leaders) == 1 else None,
        "ranking": [
            {**r.to_dict(), "report_path": str(report_paths[r.name])}
            for r in run.ranking
        ],
        "comparison_path": str(comparison_path),
    }


def describe_variants(config: Config, console: Console) -> None:
    """Print the variants for ``--dry-run``, checking each merged config."""
    console.print(f"\n[bold]Variants ({len(config.variants)}):[/bold]")
    try:
        built = variant_configs(config)
    except ConfigurationError as e:
        console.print(f"  [red]Error:[/red] {escape(e.message)}")
        return
    for (name, variant_config), variant in zip(built, config.variants, strict=True):
        changed = ", ".join(sorted(variant.overrides)) or "nothing"
        console.print(
            f"  [dim]{escape(name)}: LLM {variant_config.llm.provider} "
            f"({variant_config.llm.model}), overrides {escape(changed)}[/dim]"
        )
