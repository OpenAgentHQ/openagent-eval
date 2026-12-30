"""CSV, JSON and JSONL files may start with a UTF-8 byte-order mark."""

import codecs
from pathlib import Path

import pytest

from openagent_eval.config.models import DatasetConfig
from openagent_eval.datasets.factory import load_dataset

FILES = {
    "data.csv": b'question,ground_truth\r\n"Caf\xc3\xa9?",yes\r\n',
    "data.json": b'[{"question": "Caf\xc3\xa9?", "ground_truth": "yes"}]',
    "data.jsonl": b'{"question": "Caf\xc3\xa9?", "ground_truth": "yes"}\n',
}


@pytest.mark.parametrize("prefix", [codecs.BOM_UTF8, b""], ids=["bom", "no-bom"])
@pytest.mark.parametrize("name", list(FILES))
def test_loads_with_and_without_byte_order_mark(
    tmp_path: Path, name: str, prefix: bytes
) -> None:
    path = tmp_path / name
    path.write_bytes(prefix + FILES[name])

    items = load_dataset(DatasetConfig(path=str(path)))

    assert items == [{"question": "Café?", "ground_truth": "yes"}]
