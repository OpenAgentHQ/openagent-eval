"""Checks that the setup guides install the extras the test suite needs."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SETUP_GUIDES = [
    REPO_ROOT / "CONTRIBUTING.md",
    REPO_ROOT / "DEVELOPMENT.md",
    REPO_ROOT / "docs" / "contributing.md",
    REPO_ROOT / "QUICKSTART.md",
    REPO_ROOT / "CONTEXT.md",
]
# A plain `uv sync` does not install numpy, which two unit test modules import.
REQUIRED_EXTRAS = ("--extra corpus", "--extra bm25")
SYNC_LINE = re.compile(r"^\s*uv sync\b(?P<args>[^#\n]*)", re.MULTILINE)


def test_setup_guides_sync_required_extras() -> None:
    offenders: list[str] = []
    for guide in SETUP_GUIDES:
        text = guide.read_text(encoding="utf-8")
        for match in SYNC_LINE.finditer(text):
            args = match.group("args")
            missing = [extra for extra in REQUIRED_EXTRAS if extra not in args]
            if missing:
                line_no = text.count("\n", 0, match.start()) + 1
                offenders.append(
                    f"{guide.relative_to(REPO_ROOT)}:{line_no} "
                    f"'uv sync{args.rstrip()}' lacks {', '.join(missing)}"
                )
    assert not offenders, "setup guides install too little:\n" + "\n".join(offenders)


def test_required_extras_provide_numpy_and_bm25() -> None:
    # The two test modules import numpy (via the corpus and bm25 retrievers)
    # and rank_bm25 (via bm25). Check that the extras the guides name ship them.
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    extras = pyproject["project"]["optional-dependencies"]
    corpus = " ".join(extras["corpus"]).lower()
    bm25 = " ".join(extras["bm25"]).lower()
    assert "numpy" in corpus, "the corpus extra no longer provides numpy"
    assert "rank-bm25" in bm25, "the bm25 extra no longer provides rank-bm25"
