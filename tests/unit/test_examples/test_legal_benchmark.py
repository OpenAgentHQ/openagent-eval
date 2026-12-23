"""Tests for the legal benchmark example built from CUAD."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from openagent_eval.config.models import DatasetConfig
from openagent_eval.datasets.factory import load_dataset

EXAMPLE = Path(__file__).parents[3] / "examples" / "legal-benchmark"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        f"legal_benchmark_{name}", EXAMPLE / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _collapse(text: str) -> str:
    return " ".join(text.split())


@pytest.fixture(scope="module")
def builder():
    return _load("build_dataset")


@pytest.fixture(scope="module")
def corpus() -> list[dict]:
    return json.loads((EXAMPLE / "data" / "corpus.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def questions() -> list[dict]:
    return json.loads((EXAMPLE / "data" / "qa.json").read_text(encoding="utf-8"))


LAW = (
    "This Agreement shall be governed by and construed in accordance with\n"
    "the laws of the State of Delaware."
)
RECITALS = "The parties agree to work together. " * 20


def _cuad(title: str, spans: dict[str, list[str]], context: str) -> dict:
    return {
        "data": [
            {
                "title": title,
                "paragraphs": [
                    {
                        "context": context,
                        "qas": [
                            {
                                "id": f"{title}__{category}",
                                "answers": [
                                    {"text": s, "answer_start": context.index(s)}
                                    for s in texts
                                ],
                            }
                            for category, texts in spans.items()
                        ],
                    }
                ],
            }
        ]
    }


class TestSplitPassages:
    def test_passages_cover_all_text_in_order_within_the_limit(self, builder):
        text = f"{RECITALS}\n\n{LAW}\n\n{RECITALS}"
        spans = builder.split_passages(text, limit=300)

        assert all(0 < end - start <= 300 for start, end in spans)
        joined = " ".join(text[start:end] for start, end in spans)
        assert _collapse(joined) == _collapse(text)

    def test_prefers_a_blank_line_to_a_sentence_end(self, builder):
        text = "First clause. More of it.\n\nSecond clause. " + "word " * 20
        start, end = builder.split_passages(text, limit=40)[0]
        assert text[start:end] == "First clause. More of it."

    def test_text_without_any_break_still_splits(self, builder):
        spans = builder.split_passages("x" * 1000, limit=300)
        assert [end - start for start, end in spans] == [300, 300, 300, 100]


class TestBuild:
    def test_answer_across_a_line_break_matches_its_passage(self, builder):
        context = f"{RECITALS}\n\n{LAW}"
        cuad = _cuad("T", {"Governing Law": [LAW]}, context)

        corpus, questions = builder.build(cuad, contracts={"T": "Test Agreement"})

        assert len(questions) == 1
        item = questions[0]
        assert item["question"] == "Which law governs the Test Agreement?"
        assert item["ground_truth"] == _collapse(LAW)
        assert item["ground_truth"] in item["ground_truth_contexts"][0]
        assert item["ground_truth_contexts"][0] in [d["content"] for d in corpus]
        assert all(d["content"].startswith("Test Agreement\n") for d in corpus)

    def test_label_split_between_passages_is_not_asked(self, builder):
        long_label = "The licence covers every product and service. " * 60
        cuad = _cuad("T", {"License Grant": [long_label]}, long_label)

        _, questions = builder.build(cuad, contracts={"T": "Test Agreement"})

        assert questions == []

    def test_one_clause_is_asked_about_only_once(self, builder):
        spans = {"Expiration Date": [LAW], "Renewal Term": [LAW[10:]]}

        _, questions = builder.build(_cuad("T", spans, LAW), contracts={"T": "X"})

        assert [q["metadata"]["category"] for q in questions] == ["Expiration Date"]

    def test_rejected_pair_is_not_asked(self, builder, monkeypatch):
        monkeypatch.setattr(builder, "REJECTED", {"X": {"Governing Law"}})
        cuad = _cuad("T", {"Governing Law": [LAW]}, LAW)

        _, questions = builder.build(cuad, contracts={"T": "X"})

        assert questions == []

    def test_title_matches_whichever_way_its_accents_are_stored(self, builder):
        cuad = _cuad("LECLANCHE\u0301", {"Governing Law": [LAW]}, LAW)

        _, questions = builder.build(cuad, contracts={"LECLANCH\u00c9": "X"})

        assert len(questions) == 1

    def test_missing_contract_is_an_error(self, builder):
        with pytest.raises(ValueError, match="Missing Contract"):
            builder.build({"data": []}, contracts={"Missing Contract": "X"})


class TestShippedData:
    def test_size_and_spread(self, builder, corpus, questions):
        assert len(builder.CONTRACTS) == 25
        assert {d["metadata"]["contract"] for d in corpus} == set(
            builder.CONTRACTS.values()
        )
        assert {q["metadata"]["contract"] for q in questions} == set(
            builder.CONTRACTS.values()
        )
        assert len(questions) >= 115
        assert len({q["metadata"]["category"] for q in questions}) >= 12

    def test_ids_passages_and_questions_are_unique(self, corpus, questions):
        for values in (
            [d["id"] for d in corpus],
            [_collapse(d["content"]).lower() for d in corpus],
            [q["question"] for q in questions],
        ):
            assert len(values) == len(set(values))

    def test_every_answer_is_in_its_passages(self, corpus, questions):
        contents = {d["content"] for d in corpus}
        for q in questions:
            gold = q["ground_truth_contexts"]
            assert gold and set(gold) <= contents
            for span in q["metadata"]["spans"]:
                assert any(span in passage for passage in gold), q["question"]
            assert q["ground_truth"] == " ".join(q["metadata"]["spans"])

    def test_rejected_pairs_name_real_contracts_and_categories(self, builder):
        assert set(builder.REJECTED) <= set(builder.CONTRACTS.values())
        for categories in builder.REJECTED.values():
            assert categories <= set(builder.QUESTIONS)

    def test_loads_through_the_package(self, questions):
        items = load_dataset(
            DatasetConfig(path=str(EXAMPLE / "data" / "qa.json"), format="json")
        )
        assert len(items) == len(questions)
        assert all(i["ground_truth"] and i["ground_truth_contexts"] for i in items)


class TestBenchmark:
    @pytest.fixture(scope="class")
    def benchmark(self):
        return _load("benchmark")

    async def test_random_retriever_repeats_itself(self, benchmark, corpus):
        first = benchmark.RandomRetriever(corpus, seed=7)
        second = benchmark.RandomRetriever(corpus, seed=7)

        docs = await first.retrieve("Which law governs?", k=5)

        assert docs == await second.retrieve("Which law governs?", k=5)
        assert len({d.id for d in docs}) == 5
        assert docs != await first.retrieve("Another question?", k=5)

    def test_bm25_beats_random_from_any_folder(self, benchmark, tmp_path, monkeypatch):
        pytest.importorskip("rank_bm25")
        monkeypatch.chdir(tmp_path)

        random = benchmark.score("random", k=5)
        bm25 = benchmark.score("bm25", k=5)

        assert set(bm25) == set(benchmark.METRICS)
        assert random["hit_rate"] < 0.1
        assert bm25["hit_rate"] > 0.25
        assert list(tmp_path.iterdir()) == []

    def test_failed_retrieval_is_an_error_not_a_score(self, benchmark, monkeypatch):
        class Broken(benchmark.RandomRetriever):
            async def retrieve(self, query, k=5, **kwargs):
                raise RuntimeError("index is down")

        monkeypatch.setitem(benchmark.RETRIEVERS, "broken", lambda docs: Broken(docs))

        with pytest.raises(RuntimeError, match="index is down"):
            benchmark.score("broken", k=5)

    def test_failed_metric_is_an_error_not_a_score(self, benchmark, monkeypatch):
        from openagent_eval.metrics import METRIC_REGISTRY

        def broken(self, **kwargs):
            raise ValueError("metric is broken")

        monkeypatch.setattr(METRIC_REGISTRY["mrr"], "evaluate", broken)

        with pytest.raises(RuntimeError, match="could not be scored"):
            benchmark.score("random", k=5)

    @pytest.mark.parametrize("k", ["0", "-1", "five"])
    def test_k_must_be_a_positive_number(self, benchmark, monkeypatch, capsys, k):
        monkeypatch.setattr(sys, "argv", ["benchmark.py", "random", "--k", k])

        with pytest.raises(SystemExit):
            benchmark.main()

        assert "--k" in capsys.readouterr().err

    def test_older_package_version_is_named_in_the_error(self, benchmark, monkeypatch):
        class OldEngine(benchmark.Engine):
            async def run(self, dataset):
                report = await super().run(dataset)
                del report.summary["retrieval_failures"]
                return report

        monkeypatch.setattr(benchmark, "Engine", OldEngine)

        with pytest.raises(RuntimeError, match=r"needs openagent-eval 1\.0\.0"):
            benchmark.score("random", k=5)

    def test_config_runs_the_shipped_dataset(self):
        from openagent_eval.config.loader import load_config

        config = load_config(EXAMPLE / "config.yaml")

        root = EXAMPLE.parents[1]
        assert (root / config.dataset.path).is_file()
        assert (root / config.retriever.settings["documents_path"]).is_file()
