"""Group selection for partial and empty metrics configurations."""

import itertools

import pytest
from pydantic import ValidationError

from openagent_eval.config.models import Config, MetricsConfig
from openagent_eval.config.validator import validate_metric_selection
from openagent_eval.exceptions import ConfigurationError

GROUPS = ("retrieval", "generation", "performance", "cost", "agent")


def test_explicit_groups():
    config = MetricsConfig(retrieval=["mrr"])
    assert config.retrieval == ["mrr"]
    assert config.generation == config.cost == config.performance == config.agent == []


@pytest.mark.parametrize(
    "groups",
    list(
        itertools.chain.from_iterable(
            itertools.combinations(GROUPS, count) for count in range(1, 6)
        )
    ),
)
def test_every_explicit_group_subset(groups):
    supplied = {name: [f"metric-{name}"] for name in groups}
    config = MetricsConfig(**supplied)
    assert {name: getattr(config, name) for name in GROUPS} == {
        name: supplied.get(name, []) for name in GROUPS
    }
    assert MetricsConfig.model_validate_json(config.model_dump_json()) == config


def test_empty_and_missing_sections_keep_defaults():
    data = {
        "dataset": {"path": "fake.json"},
        "llm": {"provider": "fake", "model": "fake"},
    }
    default = Config.model_validate(data).metrics
    assert Config.model_validate({**data, "metrics": {}}).metrics == default
    assert (
        default.generation
        and default.retrieval
        and default.performance
        and default.cost
    )


def test_explicit_empty_group_does_not_enable_defaults():
    data = {"retrieval": []}
    config = MetricsConfig.model_validate(data)
    assert all(getattr(config, name) == [] for name in GROUPS)
    assert data == {"retrieval": []}


def test_config_nested_validation_and_explicit_empty():
    config = Config.model_validate(
        {
            "dataset": {"path": "fake.json"},
            "llm": {"provider": "fake", "model": "fake"},
            "metrics": {"generation": []},
        }
    )
    assert all(getattr(config.metrics, name) == [] for name in GROUPS)
    with pytest.raises(ValidationError):
        MetricsConfig(generation=None)
    with pytest.raises(ValidationError):
        MetricsConfig(generation="faithfulness")


@pytest.mark.parametrize(
    "data",
    [
        {"generation": ["exact_match"], "retreival": ["mrr"]},
        {"retreival": ["mrr"]},
        {"generation": [], "retreival": ["mrr"]},
    ],
)
def test_unknown_group_is_rejected(data):
    with pytest.raises(ValidationError, match="retreival"):
        MetricsConfig.model_validate(data)


@pytest.mark.parametrize(
    "states", list(itertools.product(range(3), repeat=len(GROUPS)))
)
def test_metric_selection_all_group_states(states):
    # Each group may be omitted, explicitly empty, or contain a metric.
    data = {
        group: ([] if state == 1 else [f"metric-{group}"])
        for group, state in zip(GROUPS, states, strict=True)
        if state
    }
    metrics = MetricsConfig.model_validate(data)
    assert MetricsConfig.model_validate_json(metrics.model_dump_json()) == metrics
    if not any(states) or 2 in states:
        validate_metric_selection(metrics)
    else:
        with pytest.raises(ConfigurationError, match="At least one metric"):
            validate_metric_selection(metrics)
