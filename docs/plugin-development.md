# Plugin Development Guide

## Overview

OpenAgent Eval provides a plugin system that allows developers to extend the framework without modifying the core codebase. Plugins are discovered through Python entry points, making it easy to add new functionality such as custom metrics, LLM providers, dataset loaders, retrievers, and report generators.

This guide walks through creating a plugin from scratch using the included `WordCountMetric` example and explains how to register, test, and use your own plugins.

## Plugin Architecture

The plugin system is based on Python entry points across five groups: `openagent_eval.metrics`, `openagent_eval.providers`, `openagent_eval.retrievers`, `openagent_eval.dataset_loaders`, and `openagent_eval.report_generators`. Evaluation runs only look up LLM providers and retrievers from these entry points.

The framework currently supports:

- Custom Metrics
- LLM Providers
- Retriever Providers
- Dataset Loaders
- Report Generators

Each plugin should inherit from the appropriate base class and expose a unique `name` and `description`.

## Creating a Custom Metric

This example demonstrates how to create a custom metric using the `WordCountMetric` example included with OpenAgent Eval.

### Step 1: Create a Metric Class

Create a Python file for your metric and inherit from `BaseMetric`.

```python
from openagent_eval.metrics.base import BaseMetric, MetricResult

class WordCountMetric(BaseMetric):
    name = "word_count"
    description = "Counts the number of words in the answer"
```

### Step 2: Implement the `evaluate()` Method

The `evaluate()` method contains the logic used to calculate the metric score. It is called in a worker thread, so it can be slow. One engine (or pipeline) never calls two metrics at the same time, even when its runs overlap, so a metric doesn't need to be thread-safe. This doesn't cover an instance that you share between engines: make that one thread-safe or give each engine its own. If a run ends early, the metric in progress finishes in the background and the remaining metrics don't start.

```python
def evaluate(self, **kwargs) -> MetricResult:
    answer = kwargs.get("answer", "")
    words = answer.split()
    word_count = len(words)

    return MetricResult(
        score=min(word_count / 100.0, 1.0),
        reason=f"Answer contains {word_count} words",
        metadata={"word_count": word_count},
    )
```

If a lower score is better, as for an error rate, set `higher_is_better = False` on the class. Reports then mark the metric, comparisons and overall scores count it as `1 - score`, and a failed item or a metric that raises scores 1.0 instead of 0.0. Threshold gates still compare the raw score.

### Step 3: Validate Inputs

Optionally validate user inputs before evaluation.

```python
def validate_inputs(self, **kwargs):
    answer = kwargs.get("answer")
    if answer is not None and not isinstance(answer, str):
        raise ValueError("Answer must be a string")
```

After registering the plugin, the metric becomes available automatically when OpenAgent Eval loads plugins.

## Registering a Custom LLM Provider

To create a custom LLM provider, inherit from the appropriate provider base class and implement the required methods such as `generate()` and `get_token_count()`.

Each provider should define a unique `name` and `description`. Once registered through Python entry points, the provider will be discovered automatically by OpenAgent Eval.

The entry-point name is what `llm.provider` refers to in `config.yaml`, and an installed provider takes precedence over a built-in one with the same name. See [Adding an LLM provider](providers/adding-provider.md) for a full example.

## Configuring Entry Points

OpenAgent Eval discovers plugins using Python entry points defined in the package configuration across five groups:

- `openagent_eval.metrics` — Custom evaluation metrics
- `openagent_eval.providers` — Custom LLM providers
- `openagent_eval.retrievers` — Custom retrievers
- `openagent_eval.dataset_loaders` — Custom dataset loaders
- `openagent_eval.report_generators` — Custom report generators

Add your plugin entry point inside `pyproject.toml` under the group that matches your plugin type. For a custom metric like `WordCountMetric`:

```toml
[project.entry-points."openagent_eval.metrics"]
word_count = "my_plugin.metrics:WordCountMetric"
```

After installing the package, the plugin is available to entry-point discovery. Evaluation runs only look up LLM providers and retrievers from these entry points.

## Load-Time Validation

Every plugin is checked when it is loaded, before it is registered or used. A plugin passes when:

- The entry point resolves to a class, not a function or an instance.
- The class subclasses the base class for its group:

| Entry point group | Base class |
| --- | --- |
| `openagent_eval.metrics` | `openagent_eval.metrics.base.BaseMetric` |
| `openagent_eval.providers` | `openagent_eval.providers.base.llm.LLMProvider` |
| `openagent_eval.retrievers` | `openagent_eval.providers.base.retriever.Retriever` |
| `openagent_eval.dataset_loaders` | `openagent_eval.datasets.base.BaseDatasetLoader` |
| `openagent_eval.report_generators` | `openagent_eval.reports.base.ReportGenerator` |

- It implements every abstract method of that base class.
- It defines `name` and `description` class attributes.
- Its `plugin_api_version`, if set, is not newer than the version this release supports (`openagent_eval.plugins.PLUGIN_API_VERSION`, currently `1`).

A plugin that fails a check is logged with the reason and skipped, so one broken plugin doesn't stop the rest. A retriever or LLM provider named in `config.yaml` that fails a check stops the run with a `ProviderError` that gives the reason. Such a retriever doesn't need `name` or `description`; an LLM provider does. To make any failure raise, load plugins in strict mode:

```python
from openagent_eval.core.registry import Registry
from openagent_eval.plugins import PluginManager

PluginManager(Registry()).initialize(strict=True)  # raises PluginValidationError
```

To check a plugin class in your own tests:

```python
from openagent_eval.plugins import validate_plugin_class

validate_plugin_class("metrics", "word_count", WordCountMetric)
```

Declare the plugin API version your plugin was written for, so a future release can tell you if it needs updating:

```python
class WordCountMetric(BaseMetric):
    name = "word_count"
    description = "Counts the number of words in the answer"
    plugin_api_version = 1
```

## Testing Your Plugin Locally

Before publishing a plugin, test it locally to ensure that it works correctly with OpenAgent Eval.

### Step 1: Install the Plugin Locally

Install your plugin package in editable mode:

```bash
pip install -e .
```

This allows you to make changes to the plugin code without reinstalling the package.

### Step 2: Verify Plugin Discovery

Start OpenAgent Eval and check whether the plugin is discovered successfully.

You can verify that:

- The plugin name appears in the available plugins list
- The plugin loads without import errors
- The metric or provider behaves as expected

### Step 3: Run Tests

Create tests for your plugin functionality and run them using:

```bash
pytest
```

Testing helps ensure that plugin behavior remains stable when the framework changes.

## Best Practices

Follow these practices when developing plugins for OpenAgent Eval:

- Keep plugins independent from the core framework code.
- Use clear and unique names for plugins, metrics, and providers.
- Provide meaningful descriptions explaining the purpose of the plugin.
- Validate inputs before processing data.
- Add tests to verify plugin behavior.
- Handle errors gracefully and provide useful error messages.
- Keep plugin dependencies minimal to avoid compatibility issues.
- Follow the existing coding style and project conventions.

## Common Pitfalls

While developing plugins, avoid these common issues:

- Forgetting to register the plugin through Python entry points.
- Using duplicate plugin names that conflict with existing plugins.
- Incorrect import paths in the plugin configuration.
- Missing required methods from the base plugin class.
- Not validating inputs before processing data.
- Adding unnecessary dependencies that make installation difficult.
- Not writing tests before integrating the plugin with OpenAgent Eval.
- Ignoring error handling, which can make debugging difficult.
