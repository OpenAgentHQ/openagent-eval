"""pytest plugin for OpenAgent Eval CI/CD integration.

This plugin allows users to run RAG evaluations as pytest tests
with threshold-based gating for CI/CD pipelines.

Usage in pytest:
    # In conftest.py or test file
    import pytest
    from openagent_eval.cicd import OAEvalPlugin

    def test_rag_evaluation():
        result = OAEvalPlugin.run_evaluation("config.yaml")
        assert result.passed, f"Evaluation failed: {result.summary}"

Usage via pytest plugin:
    # In pytest.ini or pyproject.toml
    [tool.pytest.ini_options]
    addopts = "-p openagent_eval.cicd.plugin"

    # Or via command line, running an evaluation as one more test
    pytest -p openagent_eval.cicd.plugin --oaeval-config config.yaml \\
        --oaeval-threshold faithfulness:gte:0.8
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openagent_eval.cicd.models import CICDConfig, EvaluationGate, ThresholdConfig
from openagent_eval.cicd.thresholds import EvaluationResult, ThresholdEvaluator
from openagent_eval.utils.summary import describe_measurement_failures

if TYPE_CHECKING:
    from collections.abc import Generator


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add custom command line options for OpenAgent Eval."""
    group = parser.getgroup("oaeval", "OpenAgent Eval CI/CD")
    group.addoption(
        "--oaeval-config",
        action="store",
        default=None,
        help="Evaluate this OpenAgent Eval configuration as one more test",
    )
    group.addoption(
        "--oaeval-threshold",
        action="append",
        default=[],
        metavar="METRIC:OP:VALUE",
        help=(
            "Add a threshold gate. Format: metric_name:operator:value. "
            "Operators: gt, gte, lt, lte, eq, neq. "
            "Example: faithfulness:gte:0.8"
        ),
    )
    group.addoption(
        "--oaeval-fail-on-error",
        action="store_true",
        default=True,
        help="Fail test on evaluation errors (default: True)",
    )
    group.addoption(
        "--oaeval-timeout",
        action="store",
        type=int,
        default=300,
        help="Timeout in seconds for evaluation (default: 300)",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Configure the OpenAgent Eval plugin."""
    # Register custom markers
    config.addinivalue_line(
        "markers",
        "oaeval: mark test as an OpenAgent Eval CI/CD test",
    )

    import pytest

    config_path = config.getoption("--oaeval-config")
    thresholds = config.getoption("--oaeval-threshold")
    if thresholds and not config_path:
        raise pytest.UsageError("--oaeval-threshold needs --oaeval-config")
    try:
        gates = [parse_threshold_gate(threshold) for threshold in thresholds]
    except ValueError as err:
        raise pytest.UsageError(f"--oaeval-threshold: {err}") from err
    if config_path:
        config_path = str(config.invocation_params.dir / config_path)

    config._oaeval_config = CICDConfig(  # type: ignore[attr-defined]
        config_path=config_path,
        fail_on_error=config.getoption("--oaeval-fail-on-error"),
        timeout=config.getoption("--oaeval-timeout"),
        gates=gates,
    )


def pytest_collection_finish(session: pytest.Session) -> None:
    """Add the ``--oaeval-config`` evaluation as one more test.

    Runs once ``-k``, ``-m`` and ``--lf`` have picked their tests, so they
    can't silently drop the gate.
    """
    cicd_config: CICDConfig = session.config._oaeval_config  # type: ignore[attr-defined]
    if cicd_config.config_path:
        session.items.append(_create_gate_item(session, cicd_config))


def _create_gate_item(session: pytest.Session, cicd_config: CICDConfig) -> pytest.Item:
    """Create the test item that runs the evaluation and checks its gates."""
    # Defined here because the module must import without pytest installed.
    import pytest

    class EvaluationGateItem(pytest.Item):
        def runtest(self) -> None:
            result = OAEvalPlugin.run_evaluation_from_config(cicd_config)
            if not result.passed:
                pytest.fail(describe_failure(result), pytrace=False)

        def reportinfo(self) -> tuple[str, None, str]:
            return str(cicd_config.config_path), None, self.name

    item: pytest.Item = EvaluationGateItem.from_parent(session, name="oaeval-gate")
    return item


def parse_threshold_gate(threshold: str) -> EvaluationGate:
    """Parse ``metric:operator:value`` into a gate.

    Raises:
        ValueError: If the format, operator or value is invalid.
    """
    parts = threshold.split(":")
    if len(parts) != 3:
        raise ValueError(
            f"Invalid threshold format: {threshold}. Expected: metric:operator:value"
        )
    metric_name, operator_str, value_str = parts
    try:
        value = float(value_str)
    except ValueError as err:
        raise ValueError(f"Invalid threshold value: {value_str}") from err
    return EvaluationGate(
        name=f"gate_{metric_name}",
        thresholds=[
            ThresholdConfig(metric=metric_name, operator=operator_str, value=value)
        ],
    )


def describe_failure(result: EvaluationResult) -> str:
    """List every reason an evaluation did not pass."""
    reasons = [result.summary["error"]] if "error" in result.summary else []
    reasons.extend(result.summary.get("failures", []))
    for gate in result.gate_results:
        reasons.extend(gate.failure_reasons)
    return "\n".join(["OpenAgent Eval gate failed:", *(f"  {r}" for r in reasons)])


def _uses_retriever(eval_config: Any) -> bool:
    """Whether the config itself names a retriever or a retrieval metric."""
    configured: set[str] = getattr(eval_config, "model_fields_set", set())
    if "retriever" in configured:
        return True
    metrics = getattr(eval_config, "metrics", None)
    requested: set[str] = getattr(metrics, "model_fields_set", set())
    return "retrieval" in requested and bool(getattr(metrics, "retrieval", None))


def _run_failures(eval_config: Any, summary: dict[str, Any]) -> list[str]:
    """List what stopped the run from measuring everything it was asked to.

    An unavailable retriever counts only if the config names one or asks for
    retrieval metrics: a generation-only config gets a default retriever it
    never asked for.
    """
    failures: list[str] = []
    if failed_items := summary.get("failed_evaluations", 0):
        failures.append(f"Evaluation failed for {failed_items} item(s)")
    if not _uses_retriever(eval_config):
        summary = {**summary, "retrieval_failures": 0}
    failures.extend(describe_measurement_failures(summary))
    return failures


class OAEvalPlugin:
    """pytest plugin for OpenAgent Eval CI/CD integration.

    This plugin provides:
    - Threshold-based test gating
    - Integration with pytest exit codes
    - CI/CD-friendly output
    """

    @staticmethod
    def run_evaluation(
        config_path: str | Path,
        thresholds: list[str] | None = None,
        timeout: int = 300,
        *,
        fail_on_error: bool = True,
    ) -> EvaluationResult:
        """Run an evaluation and return results.

        Args:
            config_path: Path to evaluation configuration file.
            thresholds: List of threshold strings (metric:operator:value).
            timeout: Timeout in seconds.
            fail_on_error: Fail when individual dataset items fail evaluation.

        Returns:
            EvaluationResult with pass/fail status and details.
        """
        # Parse thresholds
        cicd_config = CICDConfig(
            config_path=str(config_path),
            timeout=timeout,
            fail_on_error=fail_on_error,
        )

        if thresholds:
            cicd_config.gates.extend(parse_threshold_gate(t) for t in thresholds)

        return OAEvalPlugin.run_evaluation_from_config(cicd_config)

    @staticmethod
    def run_evaluation_from_config(cicd_config: CICDConfig) -> EvaluationResult:
        """Run an evaluation using the configured gates and timeout."""
        from openagent_eval.config.loader import load_config
        from openagent_eval.config.validator import validate_metric_selection
        from openagent_eval.core.engine import Engine

        if not cicd_config.config_path:
            raise ValueError("config_path is required in CICDConfig")
        config_path = Path(cicd_config.config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        eval_config = load_config(str(config_path))
        validate_metric_selection(eval_config.metrics)
        timeout = cicd_config.timeout
        start_time = time.time()

        try:
            # Create engine and run
            engine = Engine(eval_config)

            # Load dataset
            from openagent_eval.cli.utils.helpers import load_dataset_for_run

            dataset_items = load_dataset_for_run(eval_config)

            # Apply the timeout inside the loop that owns the evaluation.
            # Timing out Future.result() alone leaves the worker running
            # and executor shutdown waits for it to finish.
            def run_with_timeout() -> Any:
                return asyncio.run(
                    asyncio.wait_for(engine.run(dataset_items), timeout=timeout)
                )

            # Run async evaluation. Use get_running_loop() instead of
            # get_event_loop(): after any completed asyncio.run() in the
            # process, the event-loop policy holds no current loop
            # (asyncio.run calls set_event_loop(None) on completion), so
            # get_event_loop() raises RuntimeError before is_running() is
            # ever reached — and the broad `except Exception` below then
            # swallowed it into an error summary (issue #261).
            # get_running_loop() only asks whether a loop is running right
            # now, independent of the policy's current-loop state.
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                result = run_with_timeout()
            else:
                # We're already inside a live async context; offload to a
                # thread and run it there, preserving the timeout.
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor() as pool:
                    result = pool.submit(run_with_timeout).result()

            # Extract metrics from summary
            metrics = result.summary.get("metrics_summary", {})

            # Flatten metrics if needed
            flat_metrics: dict[str, Any] = {}
            for key, value in metrics.items():
                if isinstance(value, dict):
                    for sub_key, sub_value in value.items():
                        flat_metrics[f"{key}_{sub_key}"] = sub_value
                else:
                    flat_metrics[key] = value

            # Also add top-level summary metrics
            flat_metrics["total_items"] = result.summary.get("total_items", 0)
            flat_metrics["successful_evaluations"] = result.summary.get(
                "successful_evaluations", 0
            )
            flat_metrics["failed_evaluations"] = result.summary.get(
                "failed_evaluations", 0
            )

            duration = time.time() - start_time

        except Exception as e:
            duration = time.time() - start_time
            error = (
                f"Evaluation timed out after {timeout}s"
                if isinstance(e, TimeoutError)
                else str(e)
            )
            # Create a failed result
            return EvaluationResult(
                passed=False,
                gate_results=[],
                summary={
                    "error": error,
                    "duration_seconds": duration,
                },
            )

        # Evaluate thresholds
        evaluator = ThresholdEvaluator(cicd_config)
        eval_result = evaluator.evaluate_all_gates(flat_metrics)
        failures = _run_failures(eval_config, result.summary)
        if cicd_config.fail_on_error and failures:
            eval_result.passed = False
            eval_result.summary["failures"] = failures
        # Expose the plugin's threshold-target mapping so downstream
        # consumers (e.g. the `oaeval test` threshold path) can evaluate
        # gates against it. This is the engine's metric set plus the
        # execution counts (total_items, successful_evaluations,
        # failed_evaluations) that the plugin already supports as gate
        # targets, so it is a superset of the engine summary's own
        # `metrics_summary`, not the same set.
        eval_result.summary["metrics_summary"] = flat_metrics
        eval_result.summary["duration_seconds"] = duration

        return eval_result


def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, Any, None]:
    """Create test report for OpenAgent Eval tests."""
    outcome = yield
    report = outcome.get_result()

    # Store oaeval results in report
    if hasattr(item, "_oaeval_result"):
        report.oaeval_result = item._oaeval_result


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Setup hook for OpenAgent Eval tests."""
    # Check if this is an oaeval test
    if "oaeval" in item.keywords:
        # Mark as oaeval test
        item._is_oaeval_test = True  # type: ignore[attr-defined]


# Apply pytest hook decorator only when pytest is available.  This keeps the
# module importable on clean installs that do not include pytest.
if sys.modules.get("pytest") is not None:
    import pytest

    pytest_runtest_setup = pytest.hookimpl(tryfirst=True)(pytest_runtest_setup)
    # First, so plugins that read the collected tests here see the gate too.
    pytest_collection_finish = pytest.hookimpl(tryfirst=True)(pytest_collection_finish)
    # ``pytest_runtest_makereport`` yields, so pytest must call it as a
    # wrapper. As a plain hook, its generator object became the test report
    # and every test run with ``-p openagent_eval.cicd.plugin`` crashed.
    pytest_runtest_makereport = pytest.hookimpl(hookwrapper=True)(
        pytest_runtest_makereport
    )


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Called after whole test run finished."""
    # Store final status for CI/CD
    session._oaeval_exitstatus = exitstatus  # type: ignore[attr-defined]
