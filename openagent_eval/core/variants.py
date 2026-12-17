"""Evaluate several configurations on the same dataset in one run.

Each variant in ``config.variants`` overrides parts of the base config. All
variants share the dataset, metrics and report settings. Every variant runs
through its own ``Engine``, and the results are ranked with
``ComparisonReport``.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from openagent_eval.config.models import Config
from openagent_eval.core.engine import Engine, EvaluationReport
from openagent_eval.exceptions import ConfigurationError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from openagent_eval.reports.base import MultiExperimentComparison
    from openagent_eval.reports.comparison import RankedExperiment

# reports.base imports core.engine, so the report classes are imported where
# they're used to avoid a circular import.

EngineFactory = Callable[[str, Config], Engine]


@dataclass
class VariantRun:
    """The reports of a multi-variant run and their ranking.

    Attributes:
        reports: One evaluation report per variant, keyed by name, in run order.
        ranking: Variants ranked best first.
    """

    reports: dict[str, EvaluationReport] = field(default_factory=dict)
    ranking: list[RankedExperiment] = field(default_factory=list)

    @property
    def comparison(self) -> MultiExperimentComparison:
        """The runs as a ``MultiExperimentComparison`` for reporting."""
        from openagent_eval.reports.base import MultiExperimentComparison

        return MultiExperimentComparison(
            names=list(self.reports),
            results=[report.result for report in self.reports.values()],
        )

    def render(self) -> str:
        """The ranking as a text comparison report."""
        from openagent_eval.reports.comparison import ComparisonReport

        return ComparisonReport().generate(self.comparison)


def _deep_merge(base: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def variant_configs(config: Config) -> list[tuple[str, Config]]:
    """Build the full config of each variant, in the order listed.

    Raises:
        ConfigurationError: If there are no variants, or a variant's merged
            config isn't valid.
    """
    if not config.variants:
        raise ConfigurationError(
            "No variants to compare: add a 'variants' list to the config.",
            field="variants",
        )
    base = config.model_dump(exclude={"variants"})
    built: list[tuple[str, Config]] = []
    for variant in config.variants:
        try:
            built.append((variant.name, Config(**_deep_merge(base, variant.overrides))))
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
                for err in e.errors()
            )
            raise ConfigurationError(
                f"Variant {variant.name!r} is not a valid config: {problems}",
                field="variants",
            ) from e
    return built


def _default_engine(name: str, config: Config) -> Engine:
    del name
    return Engine(config)


async def run_variants(
    config: Config,
    dataset: list[dict[str, Any]],
    *,
    engine_factory: EngineFactory = _default_engine,
) -> VariantRun:
    """Evaluate every variant on *dataset* and rank them.

    Variant configs are all validated before anything runs. Variants then
    run one after another; each one's items still run in parallel when
    ``parallel`` is on.

    Args:
        config: Base config with a ``variants`` list.
        dataset: Items every variant is evaluated on.
        engine_factory: Builds the engine for a variant, from its name and
            config. Pass one to inject providers or agents in the SDK.

    Returns:
        Each variant's report, with ``metadata["variant"]`` set, and the ranking.
    """
    run = VariantRun()
    for name, variant_config in variant_configs(config):
        engine = engine_factory(name, variant_config)
        try:
            report = await engine.run(dataset)
        finally:
            engine.shutdown()
        report.metadata["variant"] = name
        run.reports[name] = report
    from openagent_eval.reports.comparison import ComparisonReport

    run.ranking = ComparisonReport().rank(run.comparison)
    return run
