"""``oaeval run`` for a config with ``variants``: run, save and rank each one."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from rich.markup import escape

from openagent_eval.core.variants import run_variants, variant_configs
from openagent_eval.exceptions import ConfigurationError, OpenAgentEvalError
from openagent_eval.reports.comparison import ComparisonReport
from openagent_eval.reports.manager import ReportManager

if TYPE_CHECKING:
    from rich.console import Console

    from openagent_eval.config.models import Config
    from openagent_eval.core.variants import VariantRun


def run_variant_comparison(
    config: Config, dataset_items: list[dict], console: Console, *, json_output: bool
) -> None:
    """Evaluate every variant, save one report each plus the comparison.

    Raises:
        ConfigurationError: If a variant is invalid or its evaluation fails.
    """
    start = time.time()
    try:
        run = asyncio.run(run_variants(config, dataset_items))
    except OpenAgentEvalError as e:
        raise ConfigurationError(message=f"Variant run failed: {e}") from e
    except Exception as e:
        raise ConfigurationError(message=f"Variant run failed: {e}") from e

    output_dir = Path(config.report.output_dir)
    manager = ReportManager()
    report_paths = {
        name: manager.save_report(report, output_dir)
        for name, report in run.reports.items()
    }
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    comparison_path = ComparisonReport().generate_to_file(
        run.comparison, output_dir / f"comparison-{stamp}.txt"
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
