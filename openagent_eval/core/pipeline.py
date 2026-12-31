"""Evaluation pipeline for OpenAgent Eval.

The pipeline orchestrates the full RAG evaluation flow:

    Dataset → Question → Retriever → Retrieved Docs → LLM → Answer → Metrics → Reports

It is provider-agnostic: the retriever and LLM are injected (or built from the
``Config`` by the ``Engine``), and metrics are resolved from the metric
registry. Each item is evaluated independently so the loop can run in parallel.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import inspect
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

from openagent_eval.core.cache import ResponseCache, build_response_cache
from openagent_eval.core.executor import TokenBucketRateLimiter
from openagent_eval.exceptions import CacheError, MetricExecutionError
from openagent_eval.metrics.nli.judge import nli_item_cache
from openagent_eval.metrics.retrieval import NDCG, PrecisionAtK, RecallAtK
from openagent_eval.providers.models import TokenUsage
from openagent_eval.providers.pricing import get_model_pricing
from openagent_eval.utils.metric_direction import worst_score

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from openagent_eval.config.models import Config
    from openagent_eval.metrics.base import BaseMetric

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


# Usage returned for a cache hit. ``_evaluate_item`` checks for this exact
# instance to price the item at $0 instead of treating zero tokens as unknown.
_CACHE_HIT_USAGE = TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)

# Metrics that measure the model call itself. A failed item made no usable
# call, so these give it no score instead of a placeholder that a gate could
# read as a real measurement. The configured ``performance`` and ``cost``
# metrics are treated the same way.
_CALL_METRICS = frozenset({"latency", "token_count", "cost_estimate"})
_RETRIEVAL_FAILED_SKIP_REASON = "Not scored: retrieval failed"
_FAILED_ITEM_SKIP_REASON = "Not scored: item failed"


class _ItemTimeoutError(MetricExecutionError):
    """An item went over ``config.timeout``, which stops the whole run.

    Kept separate so the per-item error handling can let it through.
    ``Pipeline.execute`` raises it as a plain ``MetricExecutionError``.
    """


class _ScoringStoppedError(MetricExecutionError):
    """The run ended while an item was being scored, so it has no result."""


@dataclass
class EvaluationResult:
    """Result of evaluating a single item."""

    question: str
    answer: str
    ground_truth: str | None = None
    contexts: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineResult:
    """Result of the entire evaluation pipeline."""

    results: list[EvaluationResult] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    errors: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class _CacheStats:
    """Cache counters and log state for one ``execute`` run."""

    hits: int = 0
    misses: int = 0
    write_warned: bool = False


class _RunScorer:
    """The scoring thread and stop flag of one ``execute`` run."""

    def __init__(self) -> None:
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="oaeval-score")
        self.stopped = threading.Event()

    def close(self) -> None:
        """Drop queued items and let no further metric start.

        Doesn't wait for a metric in progress, which can't be interrupted.
        After a full run nothing is left to stop.
        """
        self.stopped.set()
        self.pool.shutdown(wait=False, cancel_futures=True)


class Pipeline:
    """Evaluation pipeline that orchestrates the evaluation process."""

    #: Result metadata keys the pipeline writes itself.
    _RESERVED_METADATA_KEYS: ClassVar[frozenset[str]] = frozenset(
        {
            "failed",
            "error",
            "error_type",
            "retrieval_error",
            "latency_ms",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "estimated_cost_usd",
            "cached",
            "metric_errors",
            "metric_methods",
            "metric_skipped",
        }
    )

    def __init__(
        self,
        config: Config,
        retriever: Any | None = None,
        llm: Any | None = None,
        metrics: list[tuple[str, BaseMetric]] | None = None,
        executor: Any | None = None,
        retriever_error: str | None = None,
    ) -> None:
        """Initialize the pipeline.

        Args:
            config: The evaluation configuration.
            retriever: Optional injected ``Retriever`` (else built by ``Engine``).
            llm: Optional injected ``LLMProvider`` (else built by ``Engine``).
            metrics: Optional list of ``(name, metric)`` tuples (else built by ``Engine``).
            executor: Optional ``Executor`` used for parallel item evaluation.
            retriever_error: Why the configured retriever could not be built.
                Every item then counts as a retrieval failure.
        """
        self.config = config
        self._retriever = retriever
        self._llm = llm
        self._metrics: list[tuple[str, BaseMetric]] = metrics or []
        self._executor = executor
        self._retriever_error = retriever_error
        self._k = self._resolve_k()
        self._retriever_supports_ground_truth_contexts: bool | None = None
        # Generation checks the current config before using the cache. Build
        # it now when caching is on, so a bad backend fails before the run.
        self._cache: ResponseCache | None = (
            build_response_cache(config) if config.cache else None
        )
        self._rate_limiter = self._resolve_rate_limiter()
        # Held while an item is scored, so runs that overlap on this pipeline
        # never use its metrics at the same time.
        self._scoring_lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #

    async def execute(
        self,
        dataset: list[dict[str, Any]],
        on_item_done: Callable[[int, int], None] | None = None,
    ) -> PipelineResult:
        """Execute the evaluation pipeline over a dataset.

        Args:
            dataset: List of dataset items (dicts) to evaluate.
            on_item_done: Called after each item with the number of items done
                and the total. An exception it raises ends the run.

        Returns:
            PipelineResult with evaluation results and summary.

        Raises:
            ConfigurationError: If caching was turned on after construction
                and the cache backend can't be built.
            MetricExecutionError: If an item goes over ``config.timeout``.
        """
        if self.config.cache:
            # Build a cache enabled after construction once, here, so a bad
            # backend fails the run instead of every item. Then clear state
            # from an earlier run, such as a Redis outage, so this run tries
            # the cache again.
            self._response_cache().reset()
        cache_stats = _CacheStats()
        result = PipelineResult()
        items = list(dataset)

        try:
            result.results = await self._evaluate_items(
                items, result, cache_stats, on_item_done
            )
        except _ItemTimeoutError as e:
            raise MetricExecutionError(message=e.message, details=e.details) from None

        result.summary = self._compute_summary(
            result.results, result.errors, cache_stats
        )
        return result

    # ------------------------------------------------------------------ #
    # Item evaluation                                                     #
    # ------------------------------------------------------------------ #

    async def _evaluate_items(
        self,
        items: list[dict[str, Any]],
        result: PipelineResult,
        cache_stats: _CacheStats,
        on_item_done: Callable[[int, int], None] | None = None,
    ) -> list[EvaluationResult]:
        """Evaluate every item, scoring them one at a time on a single thread.

        Metrics are synchronous, so scoring on the event loop would hold up
        the model calls in flight and add to their latency. One thread for the
        whole run also keeps metrics that aren't thread-safe working. If the
        run ends early, the metrics that haven't started yet don't run.
        """
        scorer = _RunScorer()
        done = 0

        async def evaluate(item: dict[str, Any]) -> EvaluationResult:
            nonlocal done
            evaluated = await self._evaluate_item(item, result, cache_stats, scorer)
            done += 1
            if on_item_done is not None:
                on_item_done(done, len(items))
            return evaluated

        try:
            if self.config.parallel and self._executor is not None and len(items) > 1:
                # Each item applies the timeout itself, so don't time it twice.
                results: list[EvaluationResult] = await self._executor.gather(
                    [evaluate(item) for item in items],
                    apply_timeout=False,
                )
                return results
            return [await evaluate(item) for item in items]
        finally:
            scorer.close()

    async def _evaluate_item(
        self,
        item: dict[str, Any],
        result: PipelineResult,
        cache_stats: _CacheStats | None = None,
        scorer: _RunScorer | None = None,
    ) -> EvaluationResult:
        """Evaluate a single dataset item end-to-end.

        Retrieval and generation failures are contained per-item: the item is
        still returned (with empty answer/contexts and zeroed metrics) and the
        failure is recorded in ``result.errors`` rather than aborting the run.
        Only going over ``config.timeout`` aborts it. The timeout covers
        retrieval and generation, not scoring or waiting to be scored.
        ``scorer`` is the run's scoring thread and stop flag.
        """
        question = item.get("question", "")
        ground_truth = item.get("ground_truth")
        context = item.get("context")
        gt_contexts = item.get("ground_truth_contexts", []) or []
        try:
            # 1. Retrieval and generation
            (
                contexts,
                retrieval_error,
                (answer, token_usage, latency_ms),
            ) = await self._with_item_timeout(
                self._retrieve_and_generate(
                    question, context, gt_contexts, ground_truth, cache_stats
                )
            )

            # 2. Metrics
            cached = token_usage is _CACHE_HIT_USAGE
            (
                metrics,
                metric_errors,
                metric_methods,
                metric_skipped,
            ) = await self._run_in_scorer(
                scorer,
                functools.partial(
                    self._run_metrics,
                    item,
                    answer,
                    contexts,
                    latency_ms,
                    token_usage,
                    cached=cached,
                    metrics=self._scorable_metrics(retrieval_error),
                    retrieval_k=(
                        self._k
                        if self._retriever is not None and retrieval_error is None
                        else None
                    ),
                ),
            )
            if retrieval_error is not None:
                for name in self._retrieval_metric_names():
                    metric_skipped[name] = _RETRIEVAL_FAILED_SKIP_REASON

            provider_name = getattr(self._llm, "name", None)
            model_name = getattr(self._llm, "model_name", None) or self.config.llm.model
            item_cost_usd = (
                0.0
                if cached
                else _estimate_item_cost_usd(
                    token_usage.prompt_tokens if token_usage else None,
                    token_usage.completion_tokens if token_usage else None,
                    provider_name,
                    model_name,
                )
            )

            return EvaluationResult(
                question=question,
                answer=answer,
                ground_truth=ground_truth,
                contexts=contexts,
                metrics=metrics,
                metadata={
                    **self._dataset_metadata(item),
                    # Kept so `oaeval diagnose` can find the failing step.
                    **{
                        trace: item[trace]
                        for trace in ("expected_tool_calls", "actual_tool_calls")
                        if item.get(trace) is not None
                    },
                    "latency_ms": latency_ms,
                    "prompt_tokens": token_usage.prompt_tokens if token_usage else None,
                    "completion_tokens": token_usage.completion_tokens
                    if token_usage
                    else None,
                    "total_tokens": token_usage.total_tokens if token_usage else None,
                    "estimated_cost_usd": item_cost_usd,
                    "cached": cached,
                    "metric_errors": metric_errors,
                    "metric_methods": metric_methods,
                    "metric_skipped": metric_skipped,
                    "retrieval_error": retrieval_error,
                },
            )
        except (_ItemTimeoutError, _ScoringStoppedError):
            raise
        except Exception as e:  # pragma: no cover - defensive boundary
            return self._failed_result(item, result, e)

    async def _with_item_timeout(self, work: Awaitable[_T]) -> _T:
        """Await ``work``, limited to ``config.timeout`` seconds.

        A ``TimeoutError`` that ``work`` raises itself passes through, so it
        stays a failure of that item.

        Raises:
            _ItemTimeoutError: If the time ran out, even if ``work`` hid the
                cancellation behind another error or a result.
        """
        timeout = self.config.timeout
        scope = asyncio.timeout(timeout)
        try:
            async with scope:
                value = await work
        except Exception:
            if not scope.expired():
                raise
        if scope.expired():
            raise _ItemTimeoutError(
                message=f"Task timed out after {timeout}s",
                details={"timeout": timeout},
            )
        return value

    async def _retrieve_and_generate(
        self,
        question: str,
        context: str | None,
        gt_contexts: list[str],
        ground_truth: str | None,
        cache_stats: _CacheStats | None,
    ) -> tuple[list[str], str | None, tuple[str, Any, float | None]]:
        """Return the contexts, the retrieval error and the generation result."""
        cancels = _cancel_requests()
        contexts, retrieval_error = await self._retrieve(question, context, gt_contexts)
        _raise_if_cancelled(since=cancels)
        generated = await self._generate(question, contexts, ground_truth, cache_stats)
        return contexts, retrieval_error, generated

    def _dataset_metadata(self, item: dict[str, Any]) -> dict[str, Any]:
        """Return the item's own metadata, safe to merge into its result.

        Reports read run status from keys such as ``failed``, so a dataset
        field with a reserved name is kept as ``dataset_<name>``. If the item
        already has a field with that name, the prefix is repeated.
        """
        metadata = item.get("metadata") or {}
        renamed = {}
        for key, value in metadata.items():
            name = key
            if key in self._RESERVED_METADATA_KEYS:
                name = f"dataset_{key}"
                while name in metadata:
                    name = f"dataset_{name}"
            renamed[name] = value
        return renamed

    def _failed_result(
        self, item: dict[str, Any], result: PipelineResult, error: Exception
    ) -> EvaluationResult:
        """Record a failed item and return its placeholder result.

        Quality metrics get their worst score and metrics of the model call
        itself are skipped, since a failed item made no usable call.
        """
        call_metrics = self._call_metric_names()
        lower = self._lower_is_better_metrics()
        result.errors.append(
            {
                "item": {k: v for k, v in item.items() if k != "metadata"},
                "error": str(error),
                "error_type": type(error).__name__,
            }
        )
        return EvaluationResult(
            question=item.get("question", ""),
            answer="",
            ground_truth=item.get("ground_truth"),
            contexts=[],
            metrics={
                name: worst_score(name, lower)
                for name, _ in self._metrics
                if name not in call_metrics
            },
            metadata={
                **self._dataset_metadata(item),
                "failed": True,
                "error": str(error),
                "error_type": type(error).__name__,
                "metric_skipped": {
                    name: _FAILED_ITEM_SKIP_REASON
                    for name, _ in self._metrics
                    if name in call_metrics
                },
            },
        )

    def _call_metric_names(self) -> frozenset[str]:
        """Names of configured metrics that measure the model call itself."""
        names = set(_CALL_METRICS)
        metrics_config = getattr(self.config, "metrics", None)
        for category in ("performance", "cost"):
            names.update(getattr(metrics_config, category, None) or [])
        return frozenset(names)

    def _retrieval_metric_names(self) -> frozenset[str]:
        """Configured metrics that score what the retriever returned."""
        configured = getattr(self.config.metrics, "retrieval", None) or []
        return frozenset(name for name, _ in self._metrics if name in configured)

    def _scorable_metrics(
        self, retrieval_error: str | None
    ) -> list[tuple[str, BaseMetric]]:
        """Leave out retrieval metrics when there was no retrieval to score.

        The fallback contexts come from the dataset, so scoring them would
        report the dataset's quality as the retriever's.
        """
        if retrieval_error is None:
            return self._metrics
        skipped = self._retrieval_metric_names()
        return [(name, metric) for name, metric in self._metrics if name not in skipped]

    # ------------------------------------------------------------------ #
    # Steps                                                               #
    # ------------------------------------------------------------------ #

    def _supports_ground_truth_contexts(self) -> bool:
        """Return whether the injected retriever accepts ``ground_truth_contexts``.

        The result is cached on the pipeline instance because it is computed
        with reflection and must not run inside the per-item retrieval hot loop.
        A retriever is treated as supporting the parameter if its bound
        ``retrieve`` method has a parameter named ``ground_truth_contexts`` or
        accepts arbitrary keyword arguments (``**kwargs``).
        """
        if self._retriever_supports_ground_truth_contexts is not None:
            return self._retriever_supports_ground_truth_contexts

        if self._retriever is None:
            self._retriever_supports_ground_truth_contexts = False
            return False

        retrieve_method = getattr(self._retriever, "retrieve", None)
        if retrieve_method is None:
            self._retriever_supports_ground_truth_contexts = False
            return False

        try:
            sig = inspect.signature(retrieve_method)
        except (ValueError, TypeError) as e:
            logger.warning(
                "Could not inspect signature of %r (%s: %s); "
                "assuming no ground_truth_contexts support",
                retrieve_method,
                type(e).__name__,
                e,
            )
            self._retriever_supports_ground_truth_contexts = False
            return False

        for param in sig.parameters.values():
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                self._retriever_supports_ground_truth_contexts = True
                return True
            if param.name == "ground_truth_contexts":
                self._retriever_supports_ground_truth_contexts = True
                return True

        self._retriever_supports_ground_truth_contexts = False
        return False

    async def _retrieve(
        self,
        question: str,
        context: str | None,
        gt_contexts: list[str],
    ) -> tuple[list[str], str | None]:
        """Retrieve contexts for a question, or fall back to dataset context.

        Returns the contexts and, when the retriever failed, the reason. The
        reason is kept in the item's metadata and counted in the summary's
        ``retrieval_failures``, which fails ``oaeval test``. It is deliberately
        NOT recorded in ``result.errors``: engine.py derives ``successful_evaluations`` from
        ``len(results) - len(errors)``, and an entry here has no paired
        placeholder result, so recording it would mis-count a healthy run
        as failed.
        """
        if self._retriever is not None:
            try:
                if self._supports_ground_truth_contexts():
                    docs = await self._retriever.retrieve(
                        question, k=self._k, ground_truth_contexts=gt_contexts
                    )
                else:
                    docs = await self._retriever.retrieve(question, k=self._k)
                return [doc.content for doc in docs], None
            except Exception as e:
                if _is_being_cancelled():
                    raise
                # Retrieval failure -> fall back to any dataset-provided context.
                logger.warning(
                    "Retrieval failed for question %r (%s: %s); "
                    "falling back to dataset-provided context",
                    question,
                    type(e).__name__,
                    e,
                )
                fallback = [context] if context else []
                return fallback, f"{type(e).__name__}: {e}"

        return [context] if context else [], self._retriever_error

    async def _generate(
        self,
        question: str,
        contexts: list[str],
        ground_truth: str | None,
        cache_stats: _CacheStats | None = None,
    ) -> tuple[str, Any, float | None]:
        """Generate an answer for a question using the configured LLM."""
        prompt = self._build_prompt(question, contexts)
        if self._llm is None:
            return "", None, None

        provider_name = str(
            getattr(self._llm, "name", None) or self.config.llm.provider or ""
        )
        model_name = str(
            getattr(self._llm, "model_name", None) or self.config.llm.model or ""
        )

        settings = self._cache_settings(ground_truth) if self.config.cache else None
        cache = self._response_cache() if settings is not None else None
        if cache_stats is None:
            cache_stats = _CacheStats()
        if cache is not None:
            start = time.perf_counter()
            # Backends may do network I/O (Redis), so keep it off the loop.
            cached = await asyncio.to_thread(
                cache.get, provider_name, model_name, prompt, settings=settings
            )
            if cached is not None:
                cached_content, _ = cached
                cache_stats.hits += 1
                hit_latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
                # Cache hits consume zero fresh LLM API tokens. The shared
                # instance marks the item as cached, so it is priced at $0.
                return cached_content, _CACHE_HIT_USAGE, hit_latency_ms
            cache_stats.misses += 1

        if self._rate_limiter is not None:
            await self._rate_limiter.acquire()
        response = await self._llm.generate_with_usage(
            prompt, ground_truth=ground_truth
        )
        if cache is not None:
            try:
                await asyncio.to_thread(
                    cache.set,
                    provider_name,
                    model_name,
                    prompt,
                    response.content,
                    usage=response.usage,
                    latency_ms=response.latency_ms,
                    settings=settings,
                )
            except (CacheError, OSError, ValueError, TypeError) as exc:
                # Warn once per run; a broken cache would otherwise log per item.
                level = logging.DEBUG if cache_stats.write_warned else logging.WARNING
                cache_stats.write_warned = True
                logger.log(
                    level,
                    "Could not write response cache in %s (%s)",
                    cache.describe(),
                    type(exc).__name__,
                )
        return response.content, response.usage, response.latency_ms

    def _response_cache(self) -> ResponseCache:
        """Return the response cache, building it if caching was turned on later."""
        if self._cache is None:
            self._cache = build_response_cache(self.config)
        return self._cache

    def _cache_settings(self, ground_truth: str | None) -> dict[str, Any]:
        """Collect generation defaults from the configured or injected provider."""
        settings: dict[str, Any] = {"ground_truth": ground_truth}
        # Two servers can expose different models under the same alias.
        if self.config.llm.base_url:
            settings["base_url"] = self.config.llm.base_url
        for name in ("temperature", "max_tokens"):
            default = getattr(self.config.llm, name)
            value = getattr(self._llm, name, getattr(self._llm, f"_{name}", default))
            settings[name] = (
                value if value is None or isinstance(value, (int, float)) else default
            )
        return settings

    async def _run_in_scorer(
        self, scorer: _RunScorer | None, run_metrics: Callable[..., _T]
    ) -> _T:
        """Score one item in the scoring thread and return the outcome.

        ``run_metrics`` sees the caller's context variables and is passed the
        run's stop flag as ``stopped``. Without a ``scorer``, the event loop's
        default thread pool is used and there is no flag.
        """
        context = contextvars.copy_context()

        def score() -> _T:
            # Waiting for another run happens here, not on the event loop.
            with self._scoring_lock:
                return context.run(
                    run_metrics, stopped=scorer.stopped if scorer else None
                )

        try:
            return await asyncio.get_running_loop().run_in_executor(
                scorer.pool if scorer else None, score
            )
        except asyncio.CancelledError:
            # The run is ending. Stop now: it may still wait a while for other
            # items to clean up before it closes the scorer.
            if scorer is not None:
                scorer.stopped.set()
            raise

    def _run_metrics(
        self,
        item: dict[str, Any],
        answer: str,
        contexts: list[str],
        latency_ms: float | None,
        token_usage: Any | None,
        *,
        cached: bool = False,
        provider: str | None = None,
        model: str | None = None,
        metrics: list[tuple[str, Any]] | None = None,
        retrieval_k: int | None = None,
        stopped: threading.Event | None = None,
    ) -> tuple[dict[str, float], dict[str, str], dict[str, str], dict[str, str]]:
        """Run every configured metric (or only ``metrics``) and collect scores.

        A metric that returns ``metadata["skipped"] = True`` gives no score
        for the item: it is left out of ``scores`` (and so out of the run
        averages and threshold gates) and its reason is kept in ``skipped``.
        A metric that raises gets its worst score.

        Returns:
            Scores, errors, scoring methods and skip reasons keyed by metric
            name.

        Raises:
            _ScoringStoppedError: If ``stopped`` was set before a metric
                started. The item's partial scores are dropped.
        """
        scores: dict[str, float] = {}
        errors: dict[str, str] = {}
        methods: dict[str, str] = {}
        skipped: dict[str, str] = {}

        prompt_tokens = token_usage.prompt_tokens if token_usage else 0
        completion_tokens = token_usage.completion_tokens if token_usage else 0
        provider_name = provider or getattr(self._llm, "name", None)
        model_name = (
            model or getattr(self._llm, "model_name", None) or self.config.llm.model
        )
        traces = {
            field: item[field]
            for field in ("expected_tool_calls", "actual_tool_calls")
            if field in item
        }

        with nli_item_cache():
            for name, metric in self._metrics if metrics is None else metrics:
                if stopped is not None and stopped.is_set():
                    raise _ScoringStoppedError(
                        message="Scoring stopped because the run ended",
                        metric_name=name,
                    )
                try:
                    # Custom subclasses may supply their own cutoff.
                    cutoff = {}
                    if retrieval_k is not None and type(metric) in (
                        PrecisionAtK,
                        RecallAtK,
                        NDCG,
                    ):
                        cutoff["k"] = retrieval_k
                    result = metric.evaluate(
                        question=item.get("question", ""),
                        answer=answer,
                        ground_truth=item.get("ground_truth"),
                        contexts=contexts,
                        retrieved_contexts=contexts,
                        ground_truth_contexts=item.get("ground_truth_contexts") or [],
                        latency_ms=latency_ms,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        provider=provider_name,
                        model=model_name,
                        metadata=item.get("metadata", {}),
                        cached=cached,
                        **traces,
                        **cutoff,
                    )
                    if result.metadata.get("skipped") is True:
                        skipped[name] = result.reason or "not scored"
                        continue
                    scores[name] = result.score
                    method = result.metadata.get("method")
                    if isinstance(method, str):
                        methods[name] = method
                except Exception as e:
                    scores[name] = worst_score(name, self._lower_is_better_metrics())
                    errors[name] = str(e)

        return scores, errors, methods, skipped

    # ------------------------------------------------------------------ #
    # Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _build_prompt(self, question: str, contexts: list[str]) -> str:
        """Build a simple RAG prompt from the question and retrieved contexts."""
        if contexts:
            joined = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
            return f"Context:\n{joined}\n\nQuestion: {question}\n\nAnswer:"
        return f"Question: {question}\n\nAnswer:"

    def _resolve_k(self) -> int:
        """Resolve the retrieval ``k`` from retriever settings (default 5)."""
        settings = self.config.retriever.settings if self.config.retriever else {}
        try:
            return int(settings.get("k", 5))
        except (TypeError, ValueError):
            return 5

    def _resolve_rate_limiter(self) -> TokenBucketRateLimiter | None:
        """Resolve the per-provider rate limiter from executor or LLM config."""
        provider = self.config.llm.provider
        if self._executor is not None and hasattr(self._executor, "get_rate_limiter"):
            limiter = self._executor.get_rate_limiter(provider)
            if isinstance(limiter, TokenBucketRateLimiter):
                return limiter
        rate = self.config.llm.rate_limit
        if rate is None:
            return None
        if self._executor is not None and hasattr(
            self._executor, "configure_rate_limit"
        ):
            configured = self._executor.configure_rate_limit(provider, rate)
            if isinstance(configured, TokenBucketRateLimiter):
                return configured
        return TokenBucketRateLimiter(rate=rate)

    def _compute_summary(
        self,
        results: list[EvaluationResult],
        errors: list[dict[str, Any]],
        cache_stats: _CacheStats,
    ) -> dict[str, Any]:
        """Compute summary statistics from evaluation results.

        Args:
            results: List of evaluation results.
            errors: List of per-item errors recorded during execution.
            cache_stats: Cache hits and misses for this execution.

        Returns:
            Summary statistics dictionary.
        """
        if not results:
            return {
                "total": 0,
                "errors": len(errors),
                "total_tokens": 0,
                "total_estimated_cost_usd": 0.0,
                "unpriced_items": 0,
                "skipped_metrics": {},
                "metric_errors": {},
                "retrieval_failures": 0,
                "retrieval_error": None,
                "lower_is_better_metrics": self._lower_is_better_metrics(),
            }

        metric_sums: dict[str, float] = {}
        metric_counts: dict[str, int] = {}

        for result in results:
            for metric_name, score in result.metrics.items():
                metric_sums[metric_name] = metric_sums.get(metric_name, 0.0) + score
                metric_counts[metric_name] = metric_counts.get(metric_name, 0) + 1

        metric_averages = {
            name: metric_sums[name] / metric_counts[name]
            for name in metric_sums
            if metric_counts[name] > 0
        }

        skipped_metrics: dict[str, int] = {}
        for result in results:
            item_skipped = result.metadata.get("metric_skipped")
            if not isinstance(item_skipped, dict):
                continue
            for metric_name in item_skipped:
                skipped_metrics[metric_name] = skipped_metrics.get(metric_name, 0) + 1

        metric_errors: dict[str, int] = {}
        for result in results:
            item_errors = result.metadata.get("metric_errors")
            for metric_name in item_errors if isinstance(item_errors, dict) else ():
                metric_errors[metric_name] = metric_errors.get(metric_name, 0) + 1
        retrieval_errors = [
            str(error)
            for r in results
            if (error := r.metadata.get("retrieval_error")) is not None
        ]

        total_tokens = sum((r.metadata.get("total_tokens") or 0) for r in results)
        item_costs = [self._result_cost_usd(r) for r in results]
        priced_costs = [cost for cost in item_costs if cost is not None]
        unpriced_items = len(item_costs) - len(priced_costs)
        # Unknown costs are not counted as $0: the total covers priced items
        # only, and is None when no item could be priced.
        total_estimated_cost_usd = sum(priced_costs) if priced_costs else None
        latencies: list[float] = [
            float(latency)
            for r in results
            if (latency := r.metadata.get("latency_ms")) is not None
        ]
        avg_latency = sum(latencies) / len(latencies) if latencies else None

        total_cache_lookups = cache_stats.hits + cache_stats.misses
        cache_hit_rate = (
            cache_stats.hits / total_cache_lookups if total_cache_lookups > 0 else 0.0
        )

        return {
            "total": len(results),
            "errors": len(errors),
            "metrics": metric_averages,
            "total_tokens": total_tokens,
            "total_estimated_cost_usd": total_estimated_cost_usd,
            "unpriced_items": unpriced_items,
            "average_latency_ms": avg_latency,
            "cache_hits": cache_stats.hits,
            "cache_misses": cache_stats.misses,
            "cache_hit_rate": cache_hit_rate,
            "skipped_metrics": skipped_metrics,
            "metric_errors": metric_errors,
            "retrieval_failures": len(retrieval_errors),
            "retrieval_error": retrieval_errors[0] if retrieval_errors else None,
            "lower_is_better_metrics": self._lower_is_better_metrics(),
        }

    def _lower_is_better_metrics(self) -> list[str]:
        """Names of configured metrics for which 0.0 is the best score."""
        return sorted(
            name
            for name, metric in self._metrics
            if getattr(metric, "higher_is_better", True) is False
        )

    def _result_cost_usd(self, result: EvaluationResult) -> float | None:
        """Return the item's USD cost, or None when it can't be priced."""
        if "estimated_cost_usd" in result.metadata:
            recorded = result.metadata["estimated_cost_usd"]
            return float(recorded) if isinstance(recorded, (int, float)) else None
        provider_name = result.metadata.get("provider") or self.config.llm.provider
        model_name = result.metadata.get("model") or self.config.llm.model
        return _estimate_item_cost_usd(
            result.metadata.get("prompt_tokens"),
            result.metadata.get("completion_tokens"),
            str(provider_name) if provider_name else None,
            str(model_name) if model_name else None,
        )


def _cancel_requests() -> int:
    """How many times the current task was asked to stop."""
    task = asyncio.current_task()
    return task.cancelling() if task is not None else 0


def _raise_if_cancelled(*, since: int) -> None:
    """Stop if a provider, agent or tool swallowed a cancellation.

    Raising it again lets the item timeout report itself, and a caller's
    cancel end the run. ``since`` is an earlier ``_cancel_requests`` count.
    """
    if _cancel_requests() > since:
        raise asyncio.CancelledError


def _is_being_cancelled() -> bool:
    """Whether the current task was asked to stop, such as by the item timeout.

    Code that catches a provider's or tool's errors checks this, because some
    of them turn a cancellation into an ordinary exception.
    """
    return _cancel_requests() > 0


def _estimate_item_cost_usd(
    prompt_tokens: int | None,
    completion_tokens: int | None,
    provider: str | None,
    model: str | None,
) -> float | None:
    """Estimate one item's USD cost, or None when it is unknown.

    The cost is unknown when the model has no pricing entry, or when a paid
    provider reported no token usage (several adapters substitute zero counts
    when the API returns none). Free providers such as ``mock`` cost $0.
    """
    pricing = get_model_pricing(provider, model)
    if pricing is None:
        return None
    if pricing.prompt_per_1k == 0 and pricing.completion_per_1k == 0:
        return 0.0
    prompt = int(prompt_tokens or 0)
    completion = int(completion_tokens or 0)
    if prompt <= 0 and completion <= 0:
        return None
    return pricing.estimate_cost(prompt, completion)
