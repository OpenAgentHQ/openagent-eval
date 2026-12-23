"""Files a loader can't read must raise ``InvalidDatasetError``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from openagent_eval.config.models import DatasetConfig
from openagent_eval.datasets.factory import load_dataset
from openagent_eval.exceptions import InvalidDatasetError

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("data.json", '[{"question": "café?"}]'),
        ("data.jsonl", '{"question": "café?"}'),
        ("data.csv", "question\ncafé?\n"),
    ],
)
def test_non_utf8_file(tmp_path: Path, name: str, text: str) -> None:
    path = tmp_path / name
    path.write_bytes(text.encode("cp1252"))

    with pytest.raises(InvalidDatasetError, match="not valid UTF-8"):
        load_dataset(DatasetConfig(path=str(path)))


def test_password_protected_pdf(tmp_path: Path) -> None:
    pypdf = pytest.importorskip("pypdf")
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.encrypt("secret", algorithm="RC4-128")
    path = tmp_path / "locked.pdf"
    with path.open("wb") as f:
        writer.write(f)

    with pytest.raises(InvalidDatasetError, match="password-protected"):
        load_dataset(DatasetConfig(path=str(path)))
