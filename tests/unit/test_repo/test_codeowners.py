"""Checks that `.github/CODEOWNERS` stays in sync with the repository layout."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
CODEOWNERS = REPO_ROOT / ".github" / "CODEOWNERS"
PACKAGE = REPO_ROOT / "openagent_eval"
OWNER_PATTERN = re.compile(
    r"^@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:/[A-Za-z0-9._-]+)?$"
)


def _rules() -> list[tuple[str, list[str]]]:
    rules: list[tuple[str, list[str]]] = []
    for line in CODEOWNERS.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        pattern, *owners = stripped.split()
        rules.append((pattern, owners))
    return rules


def _package_modules() -> list[str]:
    return sorted(
        path.name
        for path in PACKAGE.iterdir()
        if path.is_dir() and (path / "__init__.py").exists()
    )


def test_codeowners_file_exists() -> None:
    assert CODEOWNERS.is_file()


def test_default_rule_comes_first() -> None:
    rules = _rules()
    assert rules, "CODEOWNERS has no rules"
    assert rules[0][0] == "*", (
        "the catch-all rule must come first so module rules override it"
    )


def test_every_rule_has_valid_owners() -> None:
    for pattern, owners in _rules():
        assert owners, f"{pattern} has no owner"
        for owner in owners:
            assert OWNER_PATTERN.match(owner), (
                f"{pattern} has an invalid owner {owner!r}"
            )


def test_every_rule_points_at_an_existing_path() -> None:
    for pattern, _ in _rules():
        if pattern == "*":
            continue
        assert (REPO_ROOT / pattern.strip("/")).exists(), f"{pattern} does not exist"


@pytest.mark.parametrize("module", _package_modules())
def test_every_package_module_has_an_owner(module: str) -> None:
    patterns = {pattern for pattern, _ in _rules()}
    assert f"/openagent_eval/{module}/" in patterns, (
        f"openagent_eval/{module}/ has no CODEOWNERS entry"
    )
