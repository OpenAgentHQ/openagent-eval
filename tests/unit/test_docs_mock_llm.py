"""Validate mock LLM configurations shown in the provider documentation."""

import ast
import re
import textwrap
from pathlib import Path

import pytest
import yaml

from openagent_eval.config.models import (
    Config,
    EmbedderConfig,
    LLMConfig,
    RetrieverConfig,
)

DOCS = Path(__file__).resolve().parents[2] / "docs"
PYTHON_EXAMPLES = [
    p
    for p in sorted((DOCS / "providers" / "retrievers").glob("*.md"))
    if p.name != "index.md"
] + [
    DOCS / "providers" / "embedders" / "mock.md",
    DOCS / "providers" / "embedders" / "sentence_transformers.md",
]
YAML_EXAMPLES = [
    DOCS / "providers" / "index.md",
    DOCS / "providers" / "llm" / "api-key-setup.md",
    DOCS / "examples.md",
]


def _config_value(node: ast.expr) -> object:
    """Evaluate only literal values and configuration constructors from an example."""
    constructors = {
        "Config": Config,
        "RetrieverConfig": RetrieverConfig,
        "EmbedderConfig": EmbedderConfig,
    }
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        assert node.func.id in constructors
        assert not node.args and all(
            keyword.arg is not None for keyword in node.keywords
        )
        return constructors[node.func.id](
            **{keyword.arg: _config_value(keyword.value) for keyword in node.keywords}
        )
    return ast.literal_eval(node)


@pytest.mark.parametrize(
    "path", PYTHON_EXAMPLES, ids=lambda p: str(p.relative_to(DOCS))
)
def test_python_mock_llm_examples_validate(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    blocks = re.findall(r"(?ms)^\s*```python[^\n]*\n(.*?)^\s*```", text)
    examples = []
    for block in blocks:
        if "config = Config(" not in block:
            continue
        tree = ast.parse(textwrap.dedent(block))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "config"
                    for target in node.targets
                )
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "Config"
            ):
                examples.append(_config_value(node.value))
    assert examples, f"No configuration example found in {path}"
    assert all(
        isinstance(config, Config) and config.llm.provider == "mock"
        for config in examples
    )


@pytest.mark.parametrize("path", YAML_EXAMPLES, ids=lambda p: str(p.relative_to(DOCS)))
def test_yaml_mock_llm_examples_validate(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    blocks = re.findall(r"(?ms)^\s*```yaml[^\n]*\n(.*?)^\s*```", text)
    examples = []
    for block in blocks:
        data = yaml.safe_load(textwrap.dedent(block))
        if (
            isinstance(data, dict)
            and isinstance(data.get("llm"), dict)
            and data["llm"].get("provider") == "mock"
        ):
            examples.append(data["llm"])
    assert examples, f"No mock LLM example found in {path}"
    for example in examples:
        LLMConfig.model_validate(example)
