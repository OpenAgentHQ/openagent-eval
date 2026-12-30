"""Report manager for persisting and loading evaluation reports."""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from stat import S_ISDIR, S_ISREG
from typing import TYPE_CHECKING, Any, cast

from openagent_eval.core.engine import EvaluationReport
from openagent_eval.core.pipeline import EvaluationResult, PipelineResult
from openagent_eval.exceptions import ConfigurationError
from openagent_eval.reports._config import report_config

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@dataclass(frozen=True)
class MetricHistoryPoint:
    """One completed run's aggregate score and UTC timestamp."""

    report_id: str
    created_at: datetime
    value: float


class ReportManager:
    """Manage report persistence in a local output directory.

    Reports are stored as ``{report_id}.json`` files.  The manager
    provides helpers to save, load, list, and retrieve the most recent
    report.
    """

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #

    def save_report(
        self,
        report: EvaluationReport,
        output_dir: Path,
        report_id: str | None = None,
    ) -> Path:
        """Persist an evaluation report as JSON.

        Args:
            report: The evaluation report to save.
            output_dir: Directory where reports are stored.
            report_id: Optional identifier.  If *None* a UUID is generated.

        Returns:
            The path of the saved file.

        Raises:
            ConfigurationError: If *output_dir* cannot be created.
        """
        report_id = report_id or str(uuid.uuid4())
        output_dir = self._ensure_dir(output_dir)

        payload = {
            "report_id": report_id,
            "created_at": _next_save_time().isoformat(),
            "config": report_config(report.config.model_dump()),
            "summary": report.summary,
            "metadata": report.metadata,
            "results": [
                {
                    "question": r.question,
                    "answer": r.answer,
                    "ground_truth": r.ground_truth,
                    "contexts": r.contexts,
                    "metrics": r.metrics,
                    "metadata": r.metadata,
                }
                for r in report.result.results
            ],
            "errors": report.result.errors,
        }

        path = output_dir / f"{report_id}.json"
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return path

    def load_report(
        self,
        report_id: str,
        output_dir: Path,
    ) -> dict[str, Any]:
        """Load a previously saved report by its ID.

        Args:
            report_id: The identifier of the report to load.
            output_dir: Directory where reports are stored.

        Returns:
            The deserialized report payload as a dictionary.

        Raises:
            FileNotFoundError: If the report file does not exist.
        """
        path = output_dir / f"{report_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"Report not found: {report_id}")
        return cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))

    def list_reports(
        self,
        output_dir: Path,
        *,
        require_dated: bool = False,
        unorderable: list[Path] | None = None,
    ) -> list[dict[str, str]]:
        """List all reports in the output directory.

        Args:
            output_dir: Directory where reports are stored.
            require_dated: Only include saved reports with a nonempty report
                ID and valid creation timestamp.
            unorderable: If supplied, collect unreadable JSON paths and, when
                require_dated is true, saved reports with invalid timestamps.

        Returns:
            A list of dicts with ``report_id`` and ``created_at`` keys,
            ordered by creation time (newest first).
        """
        output_dir = self._ensure_dir(output_dir)
        reports: list[dict[str, str]] = []

        for path, data in self._stored_reports(output_dir, unorderable=unorderable):
            # Deleting by position still needs the report's own created_at.
            created_at = data.get("created_at") if require_dated else _report_time(data)
            if require_dated:
                payload_id = data.get("report_id")
                if not isinstance(payload_id, str) or not payload_id.strip():
                    # The manager's saved report format includes its ID.
                    # Other JSON objects are not candidates for positional deletion.
                    continue
                if parse_report_created_at(created_at) is None:
                    if unorderable is not None:
                        unorderable.append(path)
                    continue
            reports.append(
                {
                    # load_report opens reports by file name, so list that.
                    "report_id": path.stem,
                    "created_at": created_at if isinstance(created_at, str) else "",
                }
            )

        # The report ID breaks ties, so equal times don't depend on disk order.
        reports.sort(
            key=lambda r: (_created_sort_key(r["created_at"]), r["report_id"]),
            reverse=True,
        )
        return reports

    def metric_history(self, metric: str, output_dir: Path) -> list[MetricHistoryPoint]:
        """Read a metric from saved summaries in chronological order."""
        points = []
        for path, data in self._stored_reports(output_dir):
            summary = data.get("summary")
            metrics = (
                summary.get("metrics_summary") if isinstance(summary, dict) else None
            )
            value = metrics.get(metric) if isinstance(metrics, dict) else None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue

            timestamp = _report_time(data)
            if not isinstance(timestamp, str):
                continue
            try:
                created_at = datetime.fromisoformat(timestamp)
                if created_at.tzinfo is None:
                    created_at = created_at.replace(tzinfo=UTC)
                created_at = created_at.astimezone(UTC)
                score = float(value)
            except (ValueError, OverflowError):
                continue
            if math.isfinite(score):
                report_id = data.get("report_id") or path.stem
                points.append(MetricHistoryPoint(str(report_id), created_at, score))
        return sorted(points, key=lambda point: (point.created_at, point.report_id))

    @staticmethod
    def _stored_reports(
        output_dir: Path, *, unorderable: list[Path] | None = None
    ) -> Iterator[tuple[Path, dict[str, Any]]]:
        for path in output_dir.glob("*.json"):
            try:
                if unorderable is not None:
                    mode = path.lstat().st_mode
                    if S_ISDIR(mode):
                        continue
                    if not S_ISREG(mode):
                        unorderable.append(path)
                        continue
                with path.open(encoding="utf-8") as stream:
                    data = json.load(stream)
            except (ValueError, OSError):
                # A run can be incomplete, unreadable or removed while listing
                # reports. On Windows, opening a directory is a PermissionError.
                if unorderable is not None:
                    try:
                        is_directory = path.is_dir()
                    except OSError:
                        is_directory = False
                    if not is_directory:
                        unorderable.append(path)
                continue
            if isinstance(data, dict):
                yield path, data

    def get_latest_report(self, output_dir: Path) -> dict[str, Any]:
        """Return the most recent report.

        Args:
            output_dir: Directory where reports are stored.

        Returns:
            The deserialized report payload of the newest report.

        Raises:
            FileNotFoundError: If no reports exist in the directory.
        """
        output_dir = self._ensure_dir(output_dir)
        # Return the newest file's own data, even if its report_id field
        # doesn't match its file name. max() over the iterator keeps only the
        # current newest report in memory, not the whole history.
        newest = max(
            self._stored_reports(output_dir),
            key=lambda entry: (
                _created_sort_key(_report_time(entry[1])),
                entry[0].stem,
            ),
            default=None,
        )
        if newest is None:
            raise FileNotFoundError(f"No reports found in {output_dir}")
        _, data = newest
        return data

    # ------------------------------------------------------------------ #
    # Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _ensure_dir(path: Path) -> Path:
        """Create the directory if it does not exist and return it.

        Raises:
            ConfigurationError: If the directory cannot be created.
        """
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ConfigurationError(
                message=f"Cannot create output directory: {path}",
                details={"path": str(path), "error": str(exc)},
            ) from exc
        return path

    # ------------------------------------------------------------------ #
    # Convenience: reconstruct an EvaluationReport from a saved dict      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def reconstruct(data: dict[str, Any]) -> EvaluationReport:
        """Reconstruct an ``EvaluationReport`` from a saved dictionary.

        This is useful when loading a report and passing it to report
        generators that expect the full dataclass.

        Raises:
            ValueError: If the ``config`` section is missing from the data.
        """
        from openagent_eval.config.models import Config

        config = data.get("config") or data.get("configuration")
        if not config:
            raise ValueError(
                "Cannot reconstruct EvaluationReport: 'config' section is missing from data"
            )
        config = Config(**config)

        results = [
            EvaluationResult(
                question=r.get("question", ""),
                answer=r.get("answer", ""),
                ground_truth=r.get("ground_truth"),
                contexts=r.get("contexts", []),
                metrics=r.get("metrics", {}),
                metadata=r.get("metadata", {}),
            )
            for r in data.get("results", [])
        ]

        pipeline_result = PipelineResult(
            results=results,
            summary=data.get("summary", {}),
            errors=data.get("errors", []),
        )

        return EvaluationReport(
            config=config,
            result=pipeline_result,
            summary=data.get("summary", {}),
            metadata=data.get("metadata", {}),
        )


_last_save_time = datetime.min.replace(tzinfo=UTC)


def _next_save_time() -> datetime:
    """The current time, always later than the previous save.

    The system clock can return the same value twice in a row, which would
    lose the order in which reports were saved.
    """
    global _last_save_time
    _last_save_time = max(
        datetime.now(UTC), _last_save_time + timedelta(microseconds=1)
    )
    return _last_save_time


def _report_time(data: dict[str, Any]) -> object:
    """When a report was made, or None if it doesn't say."""
    created_at = data.get("created_at")
    if created_at is None and isinstance(data.get("metadata"), dict):
        # The JSON report generator stores the timestamp in metadata.
        return data["metadata"].get("timestamp")
    return created_at


def parse_report_created_at(created_at: object) -> datetime | None:
    """Read a report's creation time in UTC, or return None if invalid.

    Timestamps without a time zone are read as UTC, as in ``metric_history``,
    so reports saved with different offsets sort by the moment they were made.
    """
    if isinstance(created_at, str):
        try:
            parsed = datetime.fromisoformat(created_at)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            # Converting a time near datetime.min or max can overflow.
            return parsed.astimezone(UTC)
        except (ValueError, OverflowError):
            pass
    return None


def _created_sort_key(created_at: object) -> datetime:
    """Order reports by creation time, treating invalid timestamps as oldest."""
    return parse_report_created_at(created_at) or datetime.min.replace(tzinfo=UTC)
