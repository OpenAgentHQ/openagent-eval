"""Validate mock LLM configurations shown in the provider documentation."""

import ast
import re
import textwrap
from pathlib import Path

import pytest
import yaml

from openagent_eval.config.models import LLMConfig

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


@pytest.mark.parametrize(
    "path", PYTHON_EXAMPLES, ids=lambda p: str(p.relative_to(DOCS))
)
def test_python_mock_llm_examples_validate(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    matches = re.findall(r'llm=(\{[^\n]*"provider": "mock"[^\n]*\})', text)
    assert matches, f"No mock LLM example found in {path}"
    for example in matches:
        LLMConfig.model_validate(ast.literal_eval(example))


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
