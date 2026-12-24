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


@pytest.mark.parametrize("name", ["data.json", "data.jsonl", "data.csv"])
def test_non_utf8_message_has_no_byte_position(tmp_path: Path, name: str) -> None:
    # The bad byte sits well past the first chunk a CSV reader decodes, so a
    # chunk-relative position would be wrong. The message must not carry one.
    if name == "data.json":
        text = '[{"question": "' + "a" * 60000 + 'café?"}]'
    elif name == "data.jsonl":
        text = '{"question": "' + "a" * 60000 + 'café?"}'
    else:
        text = "question\n" + "a" * 60000 + "café?\n"
    path = tmp_path / name
    path.write_bytes(text.encode("cp1252"))

    with pytest.raises(InvalidDatasetError) as exc_info:
        load_dataset(DatasetConfig(path=str(path)))

    message = exc_info.value.message
    assert "not valid UTF-8" in message
    assert "byte" not in message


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


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            "cryptography>=3.1 is required for AES algorithm",
            "the PDF is encrypted. Save a copy without a password, "
            "or install `cryptography` if it opens without one",
        ),
        # Other optional dependencies raise the same type, so keep their message.
        ("brotli is required for BrotliDecode.", "brotli is required"),
    ],
)
def test_pdf_missing_optional_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: str, expected: str
) -> None:
    pypdf = pytest.importorskip("pypdf")

    def fail(*args: object, **kwargs: object) -> None:
        raise pypdf.errors.DependencyError(error)

    monkeypatch.setattr(pypdf, "PdfReader", fail)
    path = tmp_path / "locked.pdf"
    path.write_bytes(b"%PDF-1.7")

    with pytest.raises(InvalidDatasetError) as exc_info:
        load_dataset(DatasetConfig(path=str(path)))

    assert expected in exc_info.value.message
    assert ("encrypted" in exc_info.value.message) == ("AES" in error)
