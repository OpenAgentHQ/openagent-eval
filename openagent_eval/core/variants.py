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
from openagent_eval.exceptions import ConfigurationError, OpenAgentEvalError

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
    """Merge *overrides* into a copy of *base*, section by section.

    A section that names a different ``provider`` than the base replaces the
    base section, so settings meant for one provider don't leak into another.
    """
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        current = merged.get(key)
        if (
            isinstance(value, dict)
            and isinstance(current, dict)
            and not _switches_provider(current, value)
        ):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _switches_provider(base: Mapping[str, Any], override: Mapping[str, Any]) -> bool:
    return "provider" in override and override["provider"] != base.get("provider")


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


class VariantRunError(OpenAgentEvalError):
    """A variant couldn't be set up or failed while it ran.

    Attributes:
        variant: Name of the variant that failed.
        run: Reports of the variants that finished before it, in run order.
            Empty when the failure happened while setting variants up.
    """

    def __init__(self, message: str, *, variant: str, run: VariantRun) -> None:
        """Initialize the error with the failing variant and the finished runs."""
        super().__init__(message=message, details={"variant": variant})
        self.variant = variant
        self.run = run


async def _build_engines(
    configs: list[tuple[str, Config]], engine_factory: EngineFactory | None
) -> list[tuple[str, Engine]]:
    """Build every variant's engine, shutting down the built ones on failure."""
    engines: list[tuple[str, Engine]] = []
    for name, variant_config in configs:
        try:
            engine = (
                await Engine.create(variant_config)
                if engine_factory is None
                else engine_factory(name, variant_config)
            )
            engines.append((name, engine))
        except Exception as e:
            for _, engine in engines:
                await engine.aclose()
            raise VariantRunError(
                f"Variant {name!r} could not be set up: {e}",
                variant=name,
                run=VariantRun(),
            ) from e
    return engines


async def run_variants(
    config: Config,
    dataset: list[dict[str, Any]],
    *,
    engine_factory: EngineFactory | None = None,
) -> VariantRun:
    """Evaluate every variant on *dataset* and rank them.

    Every variant's config is validated and its engine built before anything
    runs, so a bad config or a provider that can't be created fails before
    any items are evaluated. Variants then run one after another; each one's
    items still run in parallel when ``parallel`` is on.

    Args:
        config: Base config with a ``variants`` list.
        dataset: Items every variant is evaluated on.
        engine_factory: Builds the engine for a variant, from its name and
            config. Pass one to inject providers or agents in the SDK.

    Returns:
        Each variant's report, with ``metadata["variant"]`` set, and the ranking.

    Raises:
        ConfigurationError: If a variant's merged config isn't valid.
        VariantRunError: If a variant's engine can't be built, or a variant
            fails while running. Its ``run`` holds the variants that finished.
    """
    engines = await _build_engines(variant_configs(config), engine_factory)
    run = VariantRun()
    try:
        for name, engine in engines:
            try:
                report = await engine.run(dataset)
                await engine.aclose()
            except Exception as e:
                raise VariantRunError(
                    f"Variant {name!r} failed: {e}", variant=name, run=run
                ) from e
            report.metadata["variant"] = name
            run.reports[name] = report
    finally:
        # Shutting down twice is harmless; this covers the engines that
        # never ran because an earlier variant failed.
        for _, engine in engines:
            await engine.aclose()
    from openagent_eval.reports.comparison import ComparisonReport

    run.ranking = ComparisonReport().rank(run.comparison)
    return run
