"""Checks that llms.txt, also published at the site root, links to real pages."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DOCS = REPO_ROOT / "docs"
RAW_DOCS_URL = "https://raw.githubusercontent.com/OpenAgentHQ/openagent-eval/main/docs/"
LINK = re.compile(r"^- \[[^\]]+\]\((?P<url>[^)]+)\)", re.MULTILINE)


def test_llms_txt_links_to_existing_pages() -> None:
    urls = LINK.findall((REPO_ROOT / "llms.txt").read_text(encoding="utf-8"))
    assert urls, "llms.txt has no links"
    broken = [
        url
        for url in urls
        if not url.startswith(RAW_DOCS_URL)
        or not (DOCS / url.removeprefix(RAW_DOCS_URL)).is_file()
    ]
    assert not broken, "llms.txt links to missing pages:\n" + "\n".join(broken)
