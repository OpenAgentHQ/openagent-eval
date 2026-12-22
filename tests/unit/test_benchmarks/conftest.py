"""Fixtures for community benchmark tests."""

from __future__ import annotations

from typing import Any

import pytest

from tests.unit.test_benchmarks.helpers import make_report


@pytest.fixture
def report() -> dict[str, Any]:
    """A report with enough items to submit."""
    return make_report()
