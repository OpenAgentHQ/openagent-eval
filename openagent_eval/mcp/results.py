"""Turn saved reports into short, structured answers."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any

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
from openagent_eval.mcp.saved import sendable_text
from openagent_eval.reports.comparison import comparison_metric_averages
from openagent_eval.utils.metric_direction import (
    average_quality,
    lower_is_better_metrics,
    quality,
)
from openagent_eval.utils.summary import describe_measurement_failures

if TYPE_CHECKING:
    from collections.abc import Callable

MAX_TEXT = 500
MAX_CONTEXTS = 5
MAX_CHANGED_ITEMS = 5
_SAME = 0.001

Report = dict[str, Any]
Item = dict[str, Any]
Pair = tuple[Item, Item]
# A metric's score in the baseline and the candidate run.
Scores = dict[str, tuple[float, float]]


def overview(report: Report) -> ReportOverview:
    """Describe a run by its averages and measurement problems."""
    summary = report.get("summary") or {}
    llm = _config(report).get("llm") or {}
    # Reports made by the JSON generator keep the time in their metadata.
    exported_at = (report.get("metadata") or {}).get("timestamp")
    items = _items(report)
    saved = len(items)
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
        metrics=_overview_metrics(report, summary, items),
        lower_is_better=sorted(lower_is_better_metrics(summary)),
        skipped_metrics=summary.get("skipped_metrics") or {},
        measurement_problems=[_cut(problem)[0] for problem in problems],
    )


def unreadable(report_id: str, created_at: str, reason: str) -> ReportOverview:
    """Describe a report file that can't be used, so a list can still show it."""
    return ReportOverview(
        report_id=sendable_text(report_id),
        created_at=sendable_text(created_at),
        provider=None,
        model=None,
        items=0,
        failed_items=0,
        metrics={},
        lower_is_better=[],
        skipped_metrics={},
        measurement_problems=[_cut(reason)[0]],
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
    """Compare two runs on the scores that both of them really measured."""
    base, cand = overview(baseline), overview(candidate)
    lower = set(base.lower_is_better) | set(cand.lower_is_better)
    pairs, notes = _pair_items(_items(baseline), _items(candidate))
    left_out: Counter[str] = Counter()
    scores = []
    for pair in pairs:
        shared, reasons = _comparable(*pair)
        scores.append(shared)
        left_out.update(reasons)
    notes += [f"{reason} on {count} item(s)" for reason, count in left_out.items()]
    if missing := _never_shared(baseline, candidate, pairs):
        notes.append(f"Not scored by both runs on any item: {', '.join(missing)}")

    ignored = _call_metrics(baseline) | _call_metrics(candidate)
    questions = [_cut(old.get("question"))[0] for old, _ in pairs]
    improved, regressed = _changed_items(questions, scores, ignored, lower)
    return Comparison(
        baseline=base,
        candidate=cand,
        metrics=_metric_changes(scores, lower),
        improved_count=len(improved),
        regressed_count=len(regressed),
        improved=improved[:MAX_CHANGED_ITEMS],
        regressed=regressed[:MAX_CHANGED_ITEMS],
        not_compared=[_cut(note)[0] for note in notes],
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
    return _numbers(item.get("metrics"))


def _overview_metrics(
    report: Report, summary: dict[str, Any], items: list[Item]
) -> dict[str, float]:
    """Full-run averages matching ``oaeval compare`` across older report formats."""
    averages = comparison_metric_averages(summary, items)
    if averages:
        return averages
    if (
        not items
        and "metrics_summary" not in summary
        and "metrics" not in summary
        and isinstance(report.get("metrics"), dict)
    ):
        return comparison_metric_averages({"metrics": report["metrics"]}, ())
    return averages


def _numbers(values: dict[str, Any] | None) -> dict[str, float]:
    return {
        name: float(value)
        for name, value in (values or {}).items()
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


def _pair_items(before: list[Item], after: list[Item]) -> tuple[list[Pair], list[str]]:
    """Match the items of two runs, and describe those that don't match.

    Items match if their question and ground truth are the same. What is left
    is matched by question alone, in case the ground truth was corrected.
    """
    same, before, after = _match(before, after, _question_and_truth)
    relabelled, before, after = _match(before, after, _question)
    notes = [
        f"{len(only)} item(s) are only in the {label} run"
        for label, only in (("baseline", before), ("candidate", after))
        if only
    ]
    if relabelled:
        notes.append(
            f"{len(relabelled)} item(s) have a different ground truth in the two "
            "runs, so their scores can change even if the answers didn't"
        )
    return same + relabelled, notes


def _question(item: Item) -> str:
    return str(item.get("question") or "")


def _question_and_truth(item: Item) -> str:
    return repr((_question(item), item.get("ground_truth")))


def _match(
    before: list[Item], after: list[Item], key: Callable[[Item], str]
) -> tuple[list[Pair], list[Item], list[Item]]:
    """Pair items with the same key, in order. Also returns those left over."""
    waiting: dict[str, list[Item]] = defaultdict(list)
    for item in reversed(after):
        waiting[key(item)].append(item)
    pairs, unmatched = [], []
    for item in before:
        candidates = waiting[key(item)]
        if candidates:
            pairs.append((item, candidates.pop()))
        else:
            unmatched.append(item)
    paired = {id(item) for _, item in pairs}
    return pairs, unmatched, [item for item in after if id(item) not in paired]


def _comparable(before: Item, after: Item) -> tuple[Scores, list[str]]:
    """The scores both runs measured in the same way, and why others aren't."""
    old, new = before.get("metadata") or {}, after.get("metadata") or {}
    sides = (("baseline", old, new), ("candidate", new, old))
    for label, own, _ in sides:
        if own.get("failed"):
            return {}, [f"Evaluation failed in the {label} run"]
    for label, own, other in sides:
        # If both failed, both answered from the dataset's context.
        if own.get("retrieval_error") and not other.get("retrieval_error"):
            return {}, [f"Retrieval failed only in the {label} run"]

    reasons = []
    was, now = _metrics(before), _metrics(after)
    scores = {name: (was[name], now[name]) for name in was if name in now}
    for label, own, _ in sides:
        for name in own.get("metric_errors") or {}:
            if scores.pop(name, None) is not None:
                reasons.append(f"{name} failed in the {label} run")
    methods, new_methods = old.get("metric_methods"), new.get("metric_methods")
    for name in list(scores):
        first, second = (methods or {}).get(name), (new_methods or {}).get(name)
        if first and second and first != second:
            del scores[name]
            reasons.append(
                f"{name} was scored by {first} in the baseline run and by "
                f"{second} in the candidate run"
            )
    return scores, reasons


def _never_shared(baseline: Report, candidate: Report, pairs: list[Pair]) -> list[str]:
    """Metrics that no matching pair of items has a score for in both runs."""
    items = (*_items(baseline), *_items(candidate))
    scored = {name for item in items for name in _metrics(item)}
    shared = {
        name for old, new in pairs for name in _metrics(old) if name in _metrics(new)
    }
    return sorted(scored - shared)


def _changed_items(
    questions: list[str], scores: list[Scores], ignored: set[str], lower: set[str]
) -> tuple[list[ItemChange], list[ItemChange]]:
    """Items whose mean quality went up, and down, largest change first."""
    moved: list[tuple[float, ItemChange]] = []
    for question, shared in zip(questions, scores, strict=True):
        old = {name: pair[0] for name, pair in shared.items()}
        new = {name: pair[1] for name, pair in shared.items()}
        was = average_quality({n: old[n] for n in old.keys() - ignored}, lower)
        now = average_quality({n: new[n] for n in new.keys() - ignored}, lower)
        if was is not None and now is not None and abs(now - was) > _SAME:
            change = ItemChange(question=question, baseline=old, candidate=new)
            moved.append((now - was, change))
    moved.sort(key=lambda entry: entry[0])
    regressed = [change for delta, change in moved if delta < 0]
    improved = [change for delta, change in reversed(moved) if delta > 0]
    return improved, regressed


def _metric_changes(items: list[Scores], lower: set[str]) -> list[MetricChange]:
    scores: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for shared in items:
        for name, pair in shared.items():
            scores[name].append(pair)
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
