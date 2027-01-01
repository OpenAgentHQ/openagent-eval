"""Settings and tool results for the MCP server."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class ServerSettings(BaseModel):
    """Limits the user sets when starting the server. Tools can't change them."""

    project_dir: Path
    reports_dir: Path | None = Field(
        None, description="Follows the project's config when not set"
    )
    max_items: int = Field(50, ge=1)
    allow_agent_code: bool = False
    read_only: bool = False


class RunRequest(BaseModel):
    """What a worker process needs to run one evaluation."""

    run_id: str
    config_path: Path
    limit: int | None = None
    reports_dir: Path
    settings: ServerSettings


class ConfigCheck(BaseModel):
    """What an evaluation would do, and whether the server allows it."""

    config_path: str
    pipeline: str
    provider: str
    model: str
    retriever: str | None = Field(description="Null for agent runs, which use none")
    metrics: list[str]
    items: int | None = Field(description="Null when the dataset isn't loaded yet")
    missing_api_keys: list[str]
    problems: list[str]
    can_run: bool


class ReportOverview(BaseModel):
    """One saved run in a few lines."""

    report_id: str
    created_at: str
    provider: str | None
    model: str | None
    items: int
    failed_items: int
    metrics: dict[str, float]
    lower_is_better: list[str]
    skipped_metrics: dict[str, int]
    measurement_problems: list[str]


class ItemDetail(BaseModel):
    """One evaluated item, with long text cut."""

    question: str
    answer: str
    ground_truth: str | None
    contexts: list[str]
    metrics: dict[str, float]
    problem: str | None
    truncated: bool


class ReportDetails(ReportOverview):
    """A saved run and its lowest-scoring items."""

    worst_items: list[ItemDetail]
    more_items: int = Field(description="Other items below a perfect score")


class MetricChange(BaseModel):
    """How one metric moved, over the items both runs scored."""

    name: str
    baseline: float
    candidate: float
    change: float
    result: Literal["better", "worse", "same"]
    items_compared: int


class ItemChange(BaseModel):
    """An item whose scores changed between two runs."""

    question: str
    baseline: dict[str, float]
    candidate: dict[str, float]


class Comparison(BaseModel):
    """Two runs compared on the items and metrics they share."""

    baseline: ReportOverview
    candidate: ReportOverview
    metrics: list[MetricChange]
    improved_count: int
    regressed_count: int
    improved: list[ItemChange]
    regressed: list[ItemChange]
    not_compared: list[str]


class Failure(BaseModel):
    """One diagnosed failure."""

    question: str
    mode: str
    blame: str
    confidence: float
    reason: str
    step: int | None = None


class Diagnosis(BaseModel):
    """Which component caused the failures in a run."""

    report_id: str
    overall_health: float
    blame: dict[str, int]
    failure_modes: dict[str, int]
    failures: list[Failure]
    more_failures: int
    recommendations: list[str]
    measurement_problems: list[str]


class RunStatus(BaseModel):
    """The state of an evaluation this server started."""

    run_id: str
    state: Literal["running", "finished", "failed", "cancelled"]
    done: int = 0
    total: int | None = None
    error: str | None = None
    log_tail: str | None = None
    report: ReportOverview | None = None
