import json
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[3]
NOTEBOOK = ROOT / "examples" / "rag_lab_beginner.ipynb"


def code_cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]


def test_rag_lab_is_clean_and_compiles():
    for cell in code_cells():
        assert cell["outputs"] == []
        assert cell["execution_count"] is None
        source = "".join(cell["source"])
        if source.startswith("%%writefile"):
            source = source.split("\n", 1)[1]
        compile(source, cell["id"], "exec")


def test_rag_lab_docs():
    docs = ROOT / "docs" / "examples"
    assert NOTEBOOK.name in (docs / "rag-lab.md").read_text(encoding="utf-8")
    assert "rag-lab.md" in (docs / "index.md").read_text(encoding="utf-8")
    assert "examples/rag-lab.md" in (ROOT / "mkdocs.yml").read_text(encoding="utf-8")


def test_comparison_rejects_swapped_scores_with_identical_means():
    source = next(
        "".join(cell["source"])
        for cell in code_cells()
        if "def compare(sdk, cli, k)" in "".join(cell["source"])
    )
    scope = {}
    exec(source, scope)
    metrics = {str(i): 0.5 for i in range(10)}
    report = {
        "errors": [],
        "config": {
            "retriever": {"settings": {"k": 1}},
            "llm": {"provider": "local_onnx"},
        },
        "summary": {
            "successful_evaluations": 12,
            "metric_errors": 0,
            "skipped_metrics": 0,
            "retrieval_failures": 0,
            "metrics_summary": metrics,
        },
        "results": [
            {
                "question": str(i),
                "ground_truth": "ref",
                "answer": "answer",
                "contexts": ["source"],
                "metrics": {**metrics, "0": float(i % 2)},
            }
            for i in range(12)
        ],
    }
    cli = deepcopy(report)
    assert scope["compare"](report, cli, 1) == metrics
    first, second = cli["results"][:2]
    first["metrics"], second["metrics"] = second["metrics"], first["metrics"]
    with pytest.raises(AssertionError, match="metrics"):
        scope["compare"](report, cli, 1)


@pytest.mark.parametrize(
    ("answer", "context", "expected"),
    [
        ("It takes 7 days", "It takes 5 days", 0.0),
        ("The fee is -2.5", "The fee is 2.5", 0.0),
        ("Shipping is free", "Shipping is not free", 0.0),
        ("Shipping is not free", "Shipping is free", 0.0),
        ("Delivery takes 5 days", "Shipping takes 5 days", 0.75),
        ("", "Shipping is free", 0.0),
    ],
)
def test_lab_faithfulness_fallback(answer, context, expected, tmp_path, monkeypatch):
    import runpy

    monkeypatch.chdir(tmp_path)
    source = next(
        "".join(cell["source"])
        for cell in code_cells()
        if "Path('checks.py').write_text" in "".join(cell["source"])
    )
    exec(source, {"Path": Path})
    checks = runpy.run_path("checks.py")
    assert checks["expected_faithfulness"](answer, [context]) == expected
