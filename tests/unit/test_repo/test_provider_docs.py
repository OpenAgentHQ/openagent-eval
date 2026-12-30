"""Keep the shared references in sync with the LLM provider registry."""

import re
from pathlib import Path

import pytest

from openagent_eval.providers.factory import _LLM_PROVIDERS

DOCS = Path(__file__).resolve().parents[3] / "docs"


@pytest.mark.parametrize("guide", ["config-reference.md", "quickstart.md", "api.md"])
def test_builtin_llm_providers_are_documented(guide: str) -> None:
    text = (DOCS / guide).read_text(encoding="utf-8")
    missing = _LLM_PROVIDERS.keys() - set(re.findall(r"\w+", text.casefold()))
    assert not missing, f"{guide} omits LLM providers {missing}"


@pytest.mark.parametrize(
    "guide", ["config-reference.md", "quickstart.md", "providers/llm/index.md"]
)
def test_temperature_table_covers_bedrock(guide: str) -> None:
    lines = (DOCS / guide).read_text(encoding="utf-8").splitlines()
    row = next(
        line
        for line in lines
        if line.startswith(("| `temperature`", "| `llm.temperature`"))
    )
    assert "Bedrock" in row
    assert "`null`" in row
    assert "`1.0`" in row


def test_environment_guide_distinguishes_aws_credentials_from_api_keys() -> None:
    guide = (DOCS / "environment-variables.md").read_text(encoding="utf-8")
    assert "providers/llm/bedrock.md" in guide
    assert "`llm.api_key`" in guide
    assert "`AWS_REGION`" in guide
