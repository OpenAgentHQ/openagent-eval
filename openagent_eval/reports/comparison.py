"""Experiment comparison report generator.

This module provides comparison reporting for evaluating changes between
two experiment runs, showing metric deltas and statistical significance,
and for ranking two or more runs of the same dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openagent_eval.reports.base import (
    ExperimentComparison,
    MultiExperimentComparison,
    ReportGenerator,
)


@dataclass(frozen=True)
class RankedExperiment:
    """One run's place in a multi-run comparison.

    Attributes:
        rank: 1 for the best run. Runs with equal overall scores share a rank.
        name: The run's label.
        overall: Mean of the metrics every run scored, or ``None`` if there
            are none.
        metrics: Average score per metric for this run.
        errors: Number of failed items.
        items: Number of evaluated items.
    """

    rank: int
    name: str
    overall: float | None
    metrics: dict[str, float]
    errors: int
    items: int

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary."""
        return {
            "rank": self.rank,
            "name": self.name,
            "overall": self.overall,
            "metrics": self.metrics,
            "errors": self.errors,
            "items": self.items,
        }


def common_metrics(metric_averages: list[dict[str, float]]) -> list[str]:
    """Metrics scored in every run, so overall scores compare like with like."""
    if not metric_averages:
        return []
    shared = set(metric_averages[0])
    for averages in metric_averages[1:]:
        shared &= set(averages)
    return sorted(shared)


def rank_experiments(
    names: list[str],
    metric_averages: list[dict[str, float]],
    errors: list[int],
    items: list[int],
) -> list[RankedExperiment]:
    """Rank runs by their mean score over the metrics they all scored.

    Higher is better for every metric, since all scores are in [0, 1] with 1
    best. Ties are broken by fewer failed items, then by run order. Runs
    with no common metrics come last, unranked by score.
    """
    shared = common_metrics(metric_averages)
    overall = [
        sum(averages[m] for m in shared) / len(shared) if shared else None
        for averages in metric_averages
    ]
    order = sorted(
        range(len(names)),
        key=lambda i: (
            overall[i] is None,
            -(overall[i] or 0.0),
            errors[i],
            i,
        ),
    )
    ranked: list[RankedExperiment] = []
    for position, index in enumerate(order, start=1):
        previous = ranked[-1] if ranked else None
        tied = (
            previous is not None
            and previous.overall is not None
            and overall[index] is not None
            and abs(previous.overall - (overall[index] or 0.0)) <= 1e-9
            and previous.errors == errors[index]
        )
        ranked.append(
            RankedExperiment(
                rank=previous.rank if tied and previous else position,
                name=names[index],
                overall=overall[index],
                metrics=dict(sorted(metric_averages[index].items())),
                errors=errors[index],
                items=items[index],
            )
        )
    return ranked


class ComparisonReport(ReportGenerator):
    """Generate side-by-side experiment comparison reports.

    Compares two PipelineResult objects and shows:
    - Per-metric deltas (improvement/regression)
    - Overall score comparison
    - Statistical summary
    - Winner determination
    """

    def generate(  # type: ignore[override]
        self, report: ExperimentComparison | MultiExperimentComparison
    ) -> str:
        """Generate a comparison report string.

        Args:
            report: An ExperimentComparison (baseline vs experiment) or a
                MultiExperimentComparison (two or more runs, ranked).

        Returns:
            Formatted comparison report string.
        """
        if isinstance(report, MultiExperimentComparison):
            return self._generate_multi(report)
        if not isinstance(report, ExperimentComparison):
            raise TypeError(
                "ComparisonReport requires ExperimentComparison or "
                f"MultiExperimentComparison, got {type(report).__name__}"
            )

        lines: list[str] = []
        now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

        # Header
        lines.append("=" * 60)
        lines.append("  Experiment Comparison Report")
        lines.append("=" * 60)
        lines.append("")
        lines.append(f"  Generated: {now}")
        lines.append(f"  Baseline:  {report.baseline_name}")
        lines.append(f"  Experiment: {report.experiment_name}")
        lines.append("")

        # Compute metric averages for both
        baseline_metrics = self._extract_metric_averages(report.baseline_results)
        experiment_metrics = self._extract_metric_averages(report.experiment_results)

        # All metric names
        all_metrics = sorted(set(baseline_metrics) | set(experiment_metrics))

        if all_metrics:
            # Metrics comparison table
            lines.append("METRIC COMPARISON")
            lines.append("-" * 60)
            lines.append(
                f"  {'Metric':<30} {'Baseline':>10} {'Experiment':>10} {'Delta':>10}"
            )
            lines.append("  " + "-" * 58)

            improved = 0
            regressed = 0
            not_compared = 0
            for metric_name in all_metrics:
                base_opt = baseline_metrics.get(metric_name)
                exp_opt = experiment_metrics.get(metric_name)
                if base_opt is None or exp_opt is None:
                    # Scored on one side only (a different config, or every
                    # item skipped, e.g. a warm cache run). A missing side is
                    # not a 0.0 score, so it is shown but not compared.
                    not_compared += 1
                    base_txt = "n/a" if base_opt is None else f"{base_opt:.4f}"
                    exp_txt = "n/a" if exp_opt is None else f"{exp_opt:.4f}"
                    lines.append(
                        f"  {metric_name:<30} {base_txt:>10} {exp_txt:>10} {'n/a':>10}"
                    )
                    continue
                base_val = base_opt
                exp_val = exp_opt
                delta = exp_val - base_val

                if delta > 0.001:
                    indicator = "+"
                    improved += 1
                elif delta < -0.001:
                    indicator = ""
                    regressed += 1
                else:
                    indicator = "="

                lines.append(
                    f"  {metric_name:<30} {base_val:>10.4f} {exp_val:>10.4f} "
                    f"{indicator}{delta:>+9.4f}"
                )

            lines.append("")

            # Summary
            lines.append("SUMMARY")
            lines.append("-" * 60)
            lines.append(f"  Metrics improved:  {improved}")
            lines.append(f"  Metrics regressed: {regressed}")
            lines.append(
                "  Metrics unchanged: "
                f"{len(all_metrics) - improved - regressed - not_compared}"
            )
            if not_compared:
                lines.append(f"  Not compared:      {not_compared}")
            lines.append("")

            # Overall scores (common metrics only for fair comparison)
            if baseline_metrics and experiment_metrics:
                common_metrics = sorted(set(baseline_metrics) & set(experiment_metrics))
                if common_metrics:
                    base_overall = sum(
                        baseline_metrics[m] for m in common_metrics
                    ) / len(common_metrics)
                    exp_overall = sum(
                        experiment_metrics[m] for m in common_metrics
                    ) / len(common_metrics)
                    lines.append(f"  Baseline overall:    {base_overall:.4f}")
                    lines.append(f"  Experiment overall:  {exp_overall:.4f}")
                    overall_delta = exp_overall - base_overall
                    lines.append(f"  Overall delta:       {overall_delta:+.4f}")
                    lines.append("")

                    # Winner
                    if exp_overall > base_overall:
                        lines.append(f"  >> WINNER: {report.experiment_name}")
                    elif exp_overall < base_overall:
                        lines.append(f"  >> WINNER: {report.baseline_name}")
                    else:
                        lines.append("  >> TIE")
                else:
                    lines.append("  No common metrics to compare overall scores.")
                    lines.append("")
            elif baseline_metrics:
                lines.append(
                    f"  Baseline overall:    {sum(baseline_metrics.values()) / len(baseline_metrics):.4f}"
                )
                lines.append("")
            elif experiment_metrics:
                lines.append(
                    f"  Experiment overall:  {sum(experiment_metrics.values()) / len(experiment_metrics):.4f}"
                )
                lines.append("")
        else:
            lines.append("  No metrics available for comparison.")
            lines.append("")

        # Error comparison
        baseline_errors = len(report.baseline_results.errors)
        experiment_errors = len(report.experiment_results.errors)
        if baseline_errors or experiment_errors:
            lines.append("ERROR COMPARISON")
            lines.append("-" * 60)
            lines.append(f"  Baseline errors:  {baseline_errors}")
            lines.append(f"  Experiment errors: {experiment_errors}")
            lines.append("")

        # Result count comparison
        lines.append("RESULT COUNTS")
        lines.append("-" * 60)
        lines.append(f"  Baseline results:   {len(report.baseline_results.results)}")
        lines.append(f"  Experiment results: {len(report.experiment_results.results)}")
        lines.append("")
        lines.append("=" * 60)

        return "\n".join(lines)

    def rank(self, report: MultiExperimentComparison) -> list[RankedExperiment]:
        """Rank the runs of a multi-run comparison, best first."""
        return rank_experiments(
            report.names,
            [self._extract_metric_averages(r) for r in report.results],
            [len(r.errors) for r in report.results],
            [len(r.results) for r in report.results],
        )

    def _generate_multi(self, report: MultiExperimentComparison) -> str:
        """Render a ranking table for two or more runs."""
        ranked = self.rank(report)
        shared = common_metrics([r.metrics for r in ranked])
        all_metrics = sorted({m for r in ranked for m in r.metrics})
        now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        width = max([len("Variant"), *(len(r.name) for r in ranked)])

        lines = ["=" * 60, "  Variant Comparison Report", "=" * 60, ""]
        lines.append(f"  Generated: {now}")
        lines.append(f"  Variants:  {len(ranked)}")
        lines.append(
            "  Overall:   mean of "
            + (", ".join(shared) if shared else "no metric scored by every variant")
        )
        lines.append("")
        lines.append("RANKING")
        lines.append("-" * 60)
        lines.append(f"  {'#':>2}  {'Variant':<{width}}  {'Overall':>8}  {'Failed':>6}")
        for r in ranked:
            overall = "n/a" if r.overall is None else f"{r.overall:.4f}"
            lines.append(
                f"  {r.rank:>2}  {r.name:<{width}}  {overall:>8}  "
                f"{r.errors:>3}/{r.items:<2}"
            )
        lines.append("")
        if all_metrics:
            lines.append("METRICS")
            lines.append("-" * 60)
            lines.extend(self._metric_rows(ranked, all_metrics, shared))
            lines.append("")
        lines.append(self._winner_line(ranked))
        lines.append("=" * 60)
        return "\n".join(lines)

    @staticmethod
    def _metric_rows(
        ranked: list[RankedExperiment], all_metrics: list[str], shared: list[str]
    ) -> list[str]:
        """One row per metric, one column per variant in rank order."""
        name_width = max(len("Metric"), *(len(m) for m in all_metrics))
        widths = [max(9, len(r.name) + 1) for r in ranked]
        header = f"  {'Metric':<{name_width}}" + "".join(
            f"  {r.name:>{w}}" for r, w in zip(ranked, widths, strict=True)
        )
        rows = [header]
        for metric in all_metrics:
            scores = [r.metrics.get(metric) for r in ranked]
            best = max((v for v in scores if v is not None), default=None)
            cells = ""
            for value, w in zip(scores, widths, strict=True):
                text = "n/a" if value is None else f"{value:.4f}"
                text += "*" if value is not None and value == best else " "
                cells += f"  {text:>{w}}"
            marker = "" if metric in shared else "  (not in overall)"
            rows.append(f"  {metric:<{name_width}}{cells}{marker}")
        rows.append("  * best for that metric")
        return rows

    @staticmethod
    def _winner_line(ranked: list[RankedExperiment]) -> str:
        if not ranked or ranked[0].overall is None:
            return "  No metric was scored by every variant, so there is no winner."
        leaders = [r.name for r in ranked if r.rank == 1]
        if len(leaders) > 1:
            return f"  >> TIE: {', '.join(leaders)}"
        return f"  >> WINNER: {leaders[0]}"

    def generate_to_file(  # type: ignore[override]
        self,
        report: ExperimentComparison | MultiExperimentComparison,
        output_path: Path | str,
    ) -> Path:
        """Generate comparison report and write to file.

        Args:
            report: The two-run or multi-run comparison to write.
            output_path: Path to write the report file.

        Returns:
            Path to the written file.
        """
        path = Path(output_path)
        if path.suffix == "":
            path = path / "comparison.txt"
        elif path.suffix.lower() != ".txt":
            path = path.with_suffix(".txt")
        path = self._prepare_output_file(path)
        content = self.generate(report)
        path.write_text(content, encoding="utf-8")
        return path
