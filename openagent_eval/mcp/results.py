"""Turn saved reports into short, structured answers."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from openagent_eval.diagnosis.analyzer import DiagnosisAnalyzer
from openagent_eval.exceptions.mcp import MCPRequestError
from openagent_eval.mcp.models import (
    Comparison,
    Diagnosis,
    Failure,
    ItemChange,
    ItemDetail,
    MetricChange,
    ReportDetails,
    ReportOverview,
)
from openagent_eval.utils.metric_direction import (
    average_quality,
    lower_is_better_metrics,
    quality,
)
from openagent_eval.utils.summary import describe_measurement_failures

MAX_TEXT = 500
MAX_CONTEXTS = 5
MAX_CHANGED_ITEMS = 5
_SAME = 0.001

Report = dict[str, Any]
Item = dict[str, Any]


def overview(report: Report) -> ReportOverview:
    """Describe a run by its averages and measurement problems."""
    summary = report.get("summary") or {}
    llm = _config(report).get("llm") or {}
    # Reports made by the JSON generator keep the time in their metadata.
    exported_at = (report.get("metadata") or {}).get("timestamp")
    saved = len(_items(report))
    total = summary.get("total_items") or saved
    problems = describe_measurement_failures(summary)
    if saved < total:
        problems.append(
            f"Only {saved} of {total} items are in this report; the rest aren't shown"
        )
    return ReportOverview(
        report_id=str(report.get("report_id") or ""),
        created_at=str(report.get("created_at") or exported_at or ""),
        provider=llm.get("provider"),
        model=llm.get("model"),
        items=total,
        failed_items=len(report.get("errors") or []),
        metrics=summary.get("metrics_summary") or {},
        lower_is_better=sorted(lower_is_better_metrics(summary)),
        skipped_metrics=summary.get("skipped_metrics") or {},
        measurement_problems=problems,
    )


def details(report: Report, worst: int, metric: str | None = None) -> ReportDetails:
    """Describe a run and its ``worst`` lowest-scoring items.

    Items are ranked by ``metric``, or by the mean of the quality metrics.

    Raises:
        MCPRequestError: If no item was scored with ``metric``.
    """
    base = overview(report)
    items = _items(report)
    scored = {name for item in items for name in _metrics(item)}
    if metric is not None and metric not in scored:
        raise MCPRequestError(
            f"No item has a score for {metric!r}. "
            f"Scored metrics: {', '.join(sorted(scored)) or 'none'}"
        )
    names = {metric} if metric else scored - _call_metrics(report)
    lower = set(base.lower_is_better)

    ranked: list[tuple[float, int, Item]] = []
    for index, item in enumerate(items):
        score = _item_quality(item, names, lower)
        problem = _problem(item)
        if problem is None and (score is None or score >= 1.0):
            continue
        ranked.append((1.0 if score is None else score, index, item))
    ranked.sort(key=lambda entry: entry[:2])

    shown = [_detail(item) for _, _, item in ranked[:worst]]
    return ReportDetails(
        **base.model_dump(),
        worst_items=shown,
        more_items=len(ranked) - len(shown),
    )


def compare(baseline: Report, candidate: Report) -> Comparison:
    """Compare two runs on the items and metrics both of them scored."""
    before, after = _by_question(baseline), _by_question(candidate)
    shared = [key for key in before if key in after]
    base, cand = overview(baseline), overview(candidate)
    lower = set(base.lower_is_better) | set(cand.lower_is_better)

    changes = _metric_changes([(before[k], after[k]) for k in shared], lower)
    ignored = _call_metrics(baseline) | _call_metrics(candidate)
    names = {change.name for change in changes} - ignored
    moved: list[tuple[float, ItemChange]] = []
    for key in shared:
        old, new = _metrics(before[key]), _metrics(after[key])
        both = names & old.keys() & new.keys()
        was = average_quality({n: old[n] for n in both}, lower)
        now = average_quality({n: new[n] for n in both}, lower)
        if was is not None and now is not None and abs(now - was) > _SAME:
            text, _ = _cut(key[0])
            moved.append(
                (now - was, ItemChange(question=text, baseline=old, candidate=new))
            )
    moved.sort(key=lambda entry: entry[0])
    regressed = [change for delta, change in moved if delta < 0]
    improved = [change for delta, change in reversed(moved) if delta > 0]

    return Comparison(
        baseline=base,
        candidate=cand,
        metrics=changes,
        improved_count=len(improved),
        regressed_count=len(regressed),
        improved=improved[:MAX_CHANGED_ITEMS],
        regressed=regressed[:MAX_CHANGED_ITEMS],
        not_compared=_not_compared(before, after, {c.name for c in changes}),
    )


def diagnose(report: Report, limit: int) -> Diagnosis:
    """Attribute a run's failures to retrieval, generation, chunking or tools.

    Raises:
        MCPRequestError: If the report has no items, which would look healthy.
    """
    items = _items(report)
    if not items:
        raise MCPRequestError("This report has no items to diagnose")
    found = DiagnosisAnalyzer().analyze(items)
    failures = sorted(found.failures, key=lambda f: -f.confidence)
    base = overview(report)
    return Diagnosis(
        report_id=base.report_id,
        overall_health=found.overall_health,
        blame=found.blame_summary,
        failure_modes=found.failure_summary,
        failures=[
            Failure(
                question=_cut(f.question)[0],
                mode=f.mode.value,
                blame=f.blame.value,
                confidence=f.confidence,
                reason=_cut(f.reason)[0],
                step=f.step,
            )
            for f in failures[:limit]
        ],
        more_failures=max(0, len(failures) - limit),
        recommendations=found.recommendations,
        measurement_problems=base.measurement_problems,
    )


def _config(report: Report) -> dict[str, Any]:
    # Reports made by the JSON generator call this section "configuration".
    return report.get("config") or report.get("configuration") or {}


def _items(report: Report) -> list[Item]:
    return [item for item in report.get("results") or [] if isinstance(item, dict)]


def _metrics(item: Item) -> dict[str, float]:
    return {
        name: float(value)
        for name, value in (item.get("metrics") or {}).items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def _call_metrics(report: Report) -> set[str]:
    """Speed and cost metrics, which say nothing about answer quality."""
    configured = _config(report).get("metrics") or {}
    return {
        "latency",
        "token_count",
        "cost_estimate",
        *(configured.get("performance") or []),
        *(configured.get("cost") or []),
    }


def _item_quality(item: Item, names: set[str], lower: set[str]) -> float | None:
    scores = {name: s for name, s in _metrics(item).items() if name in names}
    return average_quality(scores, lower)


def _problem(item: Item) -> str | None:
    """Why this item's scores don't reflect the answer, if they don't."""
    metadata = item.get("metadata") or {}
    if metadata.get("failed"):
        return _cut(f"item failed: {metadata.get('error')}")[0]
    if metadata.get("retrieval_error"):
        return _cut(f"retrieval failed: {metadata['retrieval_error']}")[0]
    if errors := metadata.get("metric_errors"):
        return _cut(f"metrics failed: {', '.join(sorted(errors))}")[0]
    return None


def _cut(text: object) -> tuple[str, bool]:
    value = "" if text is None else str(text)
    if len(value) <= MAX_TEXT:
        return value, False
    return value[:MAX_TEXT] + "…", True


def _detail(item: Item) -> ItemDetail:
    contexts = item.get("contexts") or []
    question, cut_question = _cut(item.get("question"))
    answer, cut_answer = _cut(item.get("answer"))
    truth, cut_truth = _cut(item.get("ground_truth"))
    shown = [_cut(context) for context in contexts[:MAX_CONTEXTS]]
    return ItemDetail(
        question=question,
        answer=answer,
        ground_truth=truth if item.get("ground_truth") is not None else None,
        contexts=[text for text, _ in shown],
        metrics=_metrics(item),
        problem=_problem(item),
        truncated=cut_question
        or cut_answer
        or cut_truth
        or any(cut for _, cut in shown)
        or len(contexts) > MAX_CONTEXTS,
    )


def _by_question(report: Report) -> dict[tuple[str, int], Item]:
    """Index items by question, numbering repeats so each one keeps its match."""
    seen: dict[str, int] = defaultdict(int)
    indexed: dict[tuple[str, int], Item] = {}
    for item in _items(report):
        question = str(item.get("question") or "")
        indexed[question, seen[question]] = item
        seen[question] += 1
    return indexed


def _metric_changes(
    pairs: list[tuple[Item, Item]], lower: set[str]
) -> list[MetricChange]:
    scores: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for before, after in pairs:
        old, new = _metrics(before), _metrics(after)
        for name in old.keys() & new.keys():
            scores[name].append((old[name], new[name]))
    changes = []
    for name, values in sorted(scores.items()):
        was = sum(old for old, _ in values) / len(values)
        now = sum(new for _, new in values) / len(values)
        gain = quality(name, now, lower) - quality(name, was, lower)
        changes.append(
            MetricChange(
                name=name,
                baseline=was,
                candidate=now,
                change=now - was,
                result="same"
                if abs(gain) <= _SAME
                else ("better" if gain > 0 else "worse"),
                items_compared=len(values),
            )
        )
    return changes


def _not_compared(
    before: dict[tuple[str, int], Item],
    after: dict[tuple[str, int], Item],
    compared: set[str],
) -> list[str]:
    notes = []
    for label, only in (
        ("baseline", before.keys() - after.keys()),
        ("candidate", after.keys() - before.keys()),
    ):
        if only:
            notes.append(f"{len(only)} item(s) are only in the {label} run")
    every = {
        name for item in (*before.values(), *after.values()) for name in _metrics(item)
    }
    if missing := sorted(every - compared):
        notes.append(f"Not scored by both runs on any item: {', '.join(missing)}")
    return notes
