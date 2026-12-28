"""The changelog check and Towncrier must accept the same entry types."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[3]


def test_changelog_check_accepts_the_types_towncrier_knows() -> None:
    """A type missing from Towncrier would be dropped from the release notes."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    known = [entry["name"].lower() for entry in config["tool"]["towncrier"]["type"]]

    workflow = (ROOT / ".github/workflows/changelog.yml").read_text(encoding="utf-8")
    match = re.search(r"types='([^']+)'", workflow)

    assert match is not None, "the changelog check must list the entry types"
    assert match.group(1).split("|") == known
