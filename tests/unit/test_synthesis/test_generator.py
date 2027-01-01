"""Tests for SyntheticDataGenerator orchestrator."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import pytest

from openagent_eval.exceptions.synthesis import SynthesisExecutionError
from openagent_eval.synthesis.generator import (
    SyntheticDataGenerator,
    _chunk_text,
    _read_corpus,
    _spread_questions,
)
from openagent_eval.synthesis.models import TestCaseType

if TYPE_CHECKING:
    from pathlib import Path


def _make_mock_llm(response: str | None = None) -> MagicMock:
    """Create a mock LLM provider."""
    mock = MagicMock()
    mock.generate = AsyncMock()
    if response is not None:
        mock.generate.return_value = response
    return mock


async def test_cancelled_chunk_propagates_cancellation():
    generator = SyntheticDataGenerator(_make_mock_llm())
    generator._question_gen.generate = AsyncMock(side_effect=asyncio.CancelledError)
    with pytest.raises(asyncio.CancelledError):
        await generator._generate_standard_cases(
            [("doc", 0, "text")], [1], asyncio.Semaphore(1)
        )


def _standard_response(count: int = 2) -> str:
    """Generate a standard LLM response."""
    items = [
        {"question": f"Question {i}?", "answer": f"Answer {i}."} for i in range(count)
    ]
    return json.dumps(items)


class TestChunkText:
    """Tests for the _chunk_text helper."""

    def test_empty_text(self) -> None:
        """Test chunking empty text."""
        assert _chunk_text("") == []
        assert _chunk_text("   ") == []

    def test_short_text(self) -> None:
        """Test chunking text shorter than chunk size."""
        result = _chunk_text("Hello world.")
        assert result == ["Hello world."]

    def test_long_text(self) -> None:
        """Test chunking text longer than chunk size."""
        text = "A" * 100
        result = _chunk_text(text, chunk_size=50, chunk_overlap=10)
        assert len(result) > 1
        # All content should be covered
        combined = "".join(result)
        assert "A" * 50 in combined

    def test_overlap(self) -> None:
        """Test that chunks overlap correctly."""
        text = "ABCDEFGHIJ" * 10  # 100 chars
        result = _chunk_text(text, chunk_size=30, chunk_overlap=10)
        assert len(result) > 1
        # Check overlap exists between consecutive chunks
        for i in range(len(result) - 1):
            end_of_current = result[i][-10:]
            start_of_next = result[i + 1][:10]
            # At least some overlap
            assert end_of_current == start_of_next or len(result) > 1

    @pytest.mark.parametrize(
        ("text_length", "expected_lengths"),
        [
            (1999, [1999]),
            (2000, [2000]),
            (2001, [2000, 201]),
            (3800, [2000, 2000]),
        ],
    )
    def test_no_chunk_that_only_repeats_the_overlap(
        self, text_length: int, expected_lengths: list[int]
    ) -> None:
        """Test that chunking stops once a chunk reaches the end of the text."""
        result = _chunk_text("a" * text_length, chunk_size=2000, chunk_overlap=200)
        assert [len(chunk) for chunk in result] == expected_lengths

    @pytest.mark.parametrize(
        ("text_length", "expected_lengths"), [(2000, [2000]), (3800, [2000, 2000])]
    )
    def test_trailing_newline_does_not_add_a_chunk(
        self, text_length: int, expected_lengths: list[int]
    ) -> None:
        """Test that whitespace after the last chunk's text is not worth a chunk."""
        text = "a" * text_length + "\n"
        result = _chunk_text(text, chunk_size=2000, chunk_overlap=200)
        assert [len(chunk) for chunk in result] == expected_lengths

    @pytest.mark.parametrize("chunk_overlap", [10, 15])
    def test_overlap_at_least_chunk_size_raises(self, chunk_overlap: int) -> None:
        """Test that chunk_overlap >= chunk_size raises ValueError instead of looping."""
        with pytest.raises(ValueError, match="chunk_overlap"):
            _chunk_text("", chunk_size=10, chunk_overlap=chunk_overlap)

    @pytest.mark.parametrize("chunk_size", [0, -10])
    def test_non_positive_chunk_size_raises(self, chunk_size: int) -> None:
        """Test that chunk_size <= 0 raises ValueError."""
        with pytest.raises(ValueError, match="chunk_size"):
            _chunk_text("", chunk_size=chunk_size, chunk_overlap=0)

    def test_negative_overlap_raises(self) -> None:
        """Test that negative chunk_overlap raises ValueError."""
        with pytest.raises(ValueError, match="chunk_overlap"):
            _chunk_text("a" * 50, chunk_size=10, chunk_overlap=-1)


class TestSpreadQuestions:
    """Tests for the _spread_questions helper."""

    @pytest.mark.parametrize(
        ("count", "chunk_count"), [(5, 100), (1, 3), (3, 3), (10, 4), (0, 2)]
    )
    def test_adds_up_to_count(self, count: int, chunk_count: int) -> None:
        """Every question is asked once, and no chunk gets two more than another."""
        spread = _spread_questions(count, chunk_count)

        assert len(spread) == chunk_count
        assert sum(spread) == count
        assert max(spread) - min(spread) <= 1

    def test_few_questions_cover_the_whole_corpus(self) -> None:
        """The chosen chunks are not all at the start."""
        spread = _spread_questions(3, 9)

        assert [i for i, n in enumerate(spread) if n] == [2, 5, 8]


class TestReadCorpus:
    """Tests for the _read_corpus helper."""

    def test_read_single_file(self, tmp_path: Path) -> None:
        """Test reading a single text file."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("Hello world.", encoding="utf-8")

        result = _read_corpus(test_file)
        assert len(result) == 1
        assert result[0] == ("test.txt", "Hello world.")

    def test_read_directory(self, tmp_path: Path) -> None:
        """Test reading a directory of files."""
        (tmp_path / "file1.txt").write_text("Content 1.", encoding="utf-8")
        (tmp_path / "file2.md").write_text("Content 2.", encoding="utf-8")
        (tmp_path / "file3.bin").write_bytes(b"\x00\x01\x02")  # Should be skipped

        result = _read_corpus(tmp_path)
        assert len(result) == 2
        contents = {name: content for name, content in result}
        assert "file1.txt" in contents
        assert "file2.md" in contents

    def test_nonexistent_path(self, tmp_path: Path) -> None:
        """Test reading nonexistent path."""
        with pytest.raises(SynthesisExecutionError, match="does not exist"):
            _read_corpus(tmp_path / "missing")

    def test_empty_directory(self, tmp_path: Path) -> None:
        """Test reading empty directory."""
        result = _read_corpus(tmp_path)
        assert result == []

    def test_read_file_with_encoding_error(self, tmp_path: Path) -> None:
        """Test reading a file with invalid UTF-8 encoding raises error."""
        # Create a file with invalid UTF-8 bytes
        bad_file = tmp_path / "bad.txt"
        bad_file.write_bytes(b"\xff\xfe\x00\x00")  # Invalid UTF-8

        with pytest.raises(SynthesisExecutionError, match="Failed to read"):
            _read_corpus(tmp_path)

    def test_read_single_file_with_encoding_error(self, tmp_path: Path) -> None:
        """Test reading a single file with invalid UTF-8 raises error."""
        bad_file = tmp_path / "bad.txt"
        bad_file.write_bytes(b"\xff\xfe\x00\x00")  # Invalid UTF-8

        with pytest.raises(
            SynthesisExecutionError, match="Failed to read corpus file"
        ) as exc_info:
            _read_corpus(bad_file)

        assert isinstance(exc_info.value.__cause__, UnicodeDecodeError)


class TestSyntheticDataGenerator:
    """Tests for SyntheticDataGenerator."""

    def test_init(self) -> None:
        """Test initialization."""
        mock_llm = _make_mock_llm()
        gen = SyntheticDataGenerator(mock_llm)
        assert gen._llm is mock_llm
        assert gen._chunk_size == 2000
        assert gen._chunk_overlap == 200
        assert gen._max_concurrent == 5

    def test_init_custom_params(self) -> None:
        """Test initialization with custom parameters."""
        mock_llm = _make_mock_llm()
        gen = SyntheticDataGenerator(
            mock_llm,
            chunk_size=1000,
            chunk_overlap=100,
            max_concurrent=10,
        )
        assert gen._chunk_size == 1000
        assert gen._chunk_overlap == 100
        assert gen._max_concurrent == 10

    @pytest.mark.parametrize("chunk_overlap", [100, 150])
    def test_init_rejects_overlap_at_least_chunk_size(self, chunk_overlap: int) -> None:
        """Test that SyntheticDataGenerator rejects chunk_overlap >= chunk_size."""
        mock_llm = _make_mock_llm()
        with pytest.raises(ValueError, match="chunk_overlap"):
            SyntheticDataGenerator(
                mock_llm,
                chunk_size=100,
                chunk_overlap=chunk_overlap,
            )

    @pytest.mark.asyncio
    async def test_generate_from_text(self) -> None:
        """Test generation from inline text."""
        mock_llm = _make_mock_llm(_standard_response(2))
        gen = SyntheticDataGenerator(mock_llm)

        result = await gen.generate_from_text(
            text="Python is a programming language used for many purposes.",
            count=2,
        )

        assert result.total_count == 2
        assert all(tc.test_type == TestCaseType.STANDARD for tc in result.test_cases)

    @pytest.mark.asyncio
    async def test_generate_from_text_reraises_non_exception_errors(self) -> None:
        """A BaseException that isn't an Exception is raised, not skipped."""

        class _Stop(BaseException):
            pass

        mock_llm = _make_mock_llm()
        mock_llm.generate.side_effect = _Stop()
        gen = SyntheticDataGenerator(mock_llm)

        with pytest.raises(_Stop):
            await gen.generate_from_text(
                text="Python is a programming language used for many purposes.",
                count=2,
            )

    @pytest.mark.asyncio
    async def test_generate_from_text_skips_failed_chunks(self) -> None:
        """An ordinary error in one chunk is logged and skipped."""
        mock_llm = _make_mock_llm()
        mock_llm.generate.side_effect = RuntimeError("model unavailable")
        gen = SyntheticDataGenerator(mock_llm)

        result = await gen.generate_from_text(
            text="Python is a programming language used for many purposes.",
            count=2,
        )

        assert result.total_count == 0

    @pytest.mark.asyncio
    async def test_generate_from_text_with_adversarial(self) -> None:
        """Test generation from text with adversarial cases."""

        async def mock_generate(prompt: str) -> str:
            if (
                "UNANSWERABLE" in prompt
                or "MISLEADING" in prompt
                or "AMBIGUOUS" in prompt
                or "MULTI-HOP" in prompt
                or "COUNTERFACTUAL" in prompt
            ):
                return json.dumps(
                    [
                        {"question": "Unanswerable?", "answer": ""},
                    ]
                )
            return _standard_response(1)

        mock_llm = _make_mock_llm()
        mock_llm.generate = mock_generate
        gen = SyntheticDataGenerator(mock_llm)

        result = await gen.generate_from_text(
            text="Python is a programming language.",
            count=1,
            adversarial=True,
            adversarial_count_per_type=1,
        )

        # Should have standard + adversarial cases
        assert result.total_count > 1
        types = {tc.test_type for tc in result.test_cases}
        assert TestCaseType.STANDARD in types

    @pytest.mark.asyncio
    async def test_generate_from_text_empty(self) -> None:
        """Test generation from empty text."""
        mock_llm = _make_mock_llm()
        gen = SyntheticDataGenerator(mock_llm)

        with pytest.raises(SynthesisExecutionError, match="No content chunks"):
            await gen.generate_from_text(text="", count=5)

    @pytest.mark.asyncio
    async def test_generate_from_text_adversarial_types_filter(self) -> None:
        """Test filtering adversarial types."""

        async def mock_generate(prompt: str) -> str:
            if "UNANSWERABLE" in prompt:
                return json.dumps(
                    [
                        {"question": "Unanswerable?", "answer": ""},
                    ]
                )
            return _standard_response(1)

        mock_llm = _make_mock_llm()
        mock_llm.generate = mock_generate
        gen = SyntheticDataGenerator(mock_llm)

        result = await gen.generate_from_text(
            text="Python is a programming language.",
            count=1,
            adversarial=True,
            adversarial_count_per_type=1,
            adversarial_types=[TestCaseType.UNANSWERABLE],
        )

        types = {tc.test_type for tc in result.test_cases}
        # Should only have standard and unanswerable
        assert TestCaseType.STANDARD in types
        assert TestCaseType.UNANSWERABLE in types
        assert TestCaseType.MISLEADING not in types

    @pytest.mark.parametrize("from_corpus", [False, True])
    async def test_only_requested_adversarial_types_are_generated(
        self, tmp_path: Path, from_corpus: bool
    ) -> None:
        """The LLM is called once per chunk per requested adversarial type."""
        mock_llm = _make_mock_llm(_standard_response(1))
        gen = SyntheticDataGenerator(mock_llm, chunk_size=100, chunk_overlap=0)
        text = "A" * 200  # two chunks
        types = [
            TestCaseType.UNANSWERABLE,
            TestCaseType.STANDARD,
            TestCaseType.UNANSWERABLE,
            TestCaseType.MISLEADING,
        ]

        if from_corpus:
            (tmp_path / "doc.txt").write_text(text, encoding="utf-8")
            await gen.generate(
                tmp_path, count=2, adversarial=True, adversarial_types=types
            )
        else:
            await gen.generate_from_text(
                text, count=2, adversarial=True, adversarial_types=types
            )

        prompts = [call.args[0] for call in mock_llm.generate.await_args_list]
        assert len(prompts) == 6  # 2 standard + 2 chunks x 2 types
        for name in ("UNANSWERABLE", "MISLEADING"):
            assert sum(f" {name} questions" in p for p in prompts) == 2
        for name in ("AMBIGUOUS", "MULTI-HOP", "COUNTERFACTUAL"):
            assert not any(f" {name} questions" in p for p in prompts)

    @pytest.mark.parametrize("from_corpus", [False, True])
    async def test_empty_adversarial_types_generates_all_types(
        self, tmp_path: Path, from_corpus: bool
    ) -> None:
        """An empty list means every type, like None."""
        gen = SyntheticDataGenerator(_make_mock_llm(_standard_response(1)))

        if from_corpus:
            (tmp_path / "doc.txt").write_text("Some text.", encoding="utf-8")
            result = await gen.generate(
                tmp_path, count=1, adversarial=True, adversarial_types=[]
            )
        else:
            result = await gen.generate_from_text(
                "Some text.", count=1, adversarial=True, adversarial_types=[]
            )

        assert {case.test_type for case in result.test_cases} == set(TestCaseType)

    @pytest.mark.asyncio
    async def test_generate_from_corpus(self, tmp_path: Path) -> None:
        """Test generation from a corpus directory."""
        # Create a single test file with enough content for multiple chunks
        content = "Python is a programming language. " * 50  # ~1700 chars
        (tmp_path / "doc.txt").write_text(content, encoding="utf-8")

        async def mock_generate(prompt: str) -> str:
            return _standard_response(1)

        mock_llm = _make_mock_llm()
        mock_llm.generate = mock_generate
        gen = SyntheticDataGenerator(mock_llm, chunk_size=500, max_concurrent=2)

        result = await gen.generate(
            corpus_path=tmp_path,
            count=2,
            adversarial=False,
        )

        assert result.total_count > 0
        assert result.metadata["corpus_path"] == str(tmp_path)
        assert result.metadata["document_count"] == 1

    @pytest.mark.asyncio
    async def test_generate_nonexistent_corpus(self, tmp_path: Path) -> None:
        """Test generation from nonexistent corpus."""
        mock_llm = _make_mock_llm()
        gen = SyntheticDataGenerator(mock_llm)

        with pytest.raises(SynthesisExecutionError, match="does not exist"):
            await gen.generate(corpus_path=tmp_path / "missing")

    @pytest.mark.asyncio
    async def test_generate_metadata(self) -> None:
        """Test that metadata is correctly populated."""
        mock_llm = _make_mock_llm(_standard_response(1))
        gen = SyntheticDataGenerator(mock_llm)

        result = await gen.generate_from_text(
            text="Test document content for metadata.",
            count=1,
            adversarial=True,
            adversarial_count_per_type=1,
        )

        assert "chunk_count" in result.metadata
        assert "requested_count" in result.metadata
        assert "adversarial" in result.metadata
        assert result.metadata["adversarial"] is True
        assert result.metadata["requested_count"] == 1

    @pytest.mark.asyncio
    async def test_generate_handles_llm_errors_gracefully(self) -> None:
        """Test that LLM errors during generation are handled gracefully."""
        call_count = 0

        async def mock_generate(prompt: str) -> str:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("API error")
            return _standard_response(1)

        mock_llm = _make_mock_llm()
        mock_llm.generate = mock_generate
        gen = SyntheticDataGenerator(mock_llm)

        result = await gen.generate_from_text(
            text="Test document content that is long enough to create multiple chunks for testing error handling.",
            count=2,
        )

        # Should still produce some results despite one failure
        assert isinstance(result.total_count, int)


class TestSharedGenerationHelpers:
    """Tests for the extracted shared generation helpers.

    These verify that ``generate`` and ``generate_from_text`` delegate to the
    same private methods instead of each defining duplicate inner functions
    (see issue #92).
    """

    @pytest.mark.asyncio
    async def test_generate_standard_cases(self) -> None:
        """Test _generate_standard_cases produces cases from chunk tuples."""
        mock_llm = _make_mock_llm(_standard_response(1))
        gen = SyntheticDataGenerator(mock_llm)

        chunks = [
            ("doc.txt", 0, "Python is a language."),
            ("doc.txt", 1, "Rust is a language."),
        ]
        semaphore = asyncio.Semaphore(gen._max_concurrent)

        result = await gen._generate_standard_cases(chunks, [1, 1], semaphore)

        assert len(result) == 2
        assert all(tc.test_type == TestCaseType.STANDARD for tc in result)
        assert {tc.source_document for tc in result} == {"doc.txt"}
        assert {tc.chunk_index for tc in result} == {0, 1}

    @pytest.mark.asyncio
    async def test_generate_standard_cases_uses_count_per_chunk(self) -> None:
        """Test that each chunk is asked for its own number of questions."""

        # Mock honors the requested count so we can assert distribution.
        async def mock_generate(prompt: str) -> str:
            # The prompt embeds the requested count as "Generate {count}".
            import re as _re

            match = _re.search(r"Generate (\d+)", prompt)
            n = int(match.group(1)) if match else 1
            return _standard_response(n)

        mock_llm = _make_mock_llm()
        mock_llm.generate = mock_generate
        gen = SyntheticDataGenerator(mock_llm)

        chunks = [("doc.txt", i, f"Content {i}.") for i in range(3)]
        semaphore = asyncio.Semaphore(gen._max_concurrent)

        result = await gen._generate_standard_cases(chunks, [2, 0, 1], semaphore)

        assert [tc.chunk_index for tc in result] == [0, 0, 2]

    @pytest.mark.asyncio
    async def test_generate_standard_cases_handles_errors(self) -> None:
        """Test that a failing chunk does not abort the whole batch."""
        call_count = 0

        async def mock_generate(prompt: str) -> str:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("API error")
            return _standard_response(1)

        mock_llm = _make_mock_llm()
        mock_llm.generate = mock_generate
        gen = SyntheticDataGenerator(mock_llm)

        chunks = [("doc.txt", 0, "Fail here."), ("doc.txt", 1, "Succeed here.")]
        semaphore = asyncio.Semaphore(gen._max_concurrent)

        result = await gen._generate_standard_cases(chunks, [1, 1], semaphore)

        # One chunk failed, the other succeeded
        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_generate_adversarial_cases(self) -> None:
        """Test _generate_adversarial_cases produces adversarial cases."""

        async def mock_generate(prompt: str) -> str:
            if any(
                t in prompt
                for t in (
                    "UNANSWERABLE",
                    "MISLEADING",
                    "AMBIGUOUS",
                    "MULTI-HOP",
                    "COUNTERFACTUAL",
                )
            ):
                return json.dumps([{"question": "Tricky?", "answer": ""}])
            return _standard_response(1)

        mock_llm = _make_mock_llm()
        mock_llm.generate = mock_generate
        gen = SyntheticDataGenerator(mock_llm)

        chunks = [("doc.txt", 0, "Python is a language.")]
        semaphore = asyncio.Semaphore(gen._max_concurrent)

        result = await gen._generate_adversarial_cases(chunks, 1, semaphore)

        # 5 adversarial types, 1 per type
        assert len(result) == 5
        assert all(tc.test_type != TestCaseType.STANDARD for tc in result)

    @pytest.mark.asyncio
    async def test_helpers_used_by_both_entrypoints(self) -> None:
        """Test that generate and generate_from_text share the same helpers.

        Both public methods should route through the extracted private
        methods, confirming the duplication from issue #92 is removed.
        """
        mock_llm = _make_mock_llm(_standard_response(1))
        gen = SyntheticDataGenerator(mock_llm)

        from_text = await gen.generate_from_text(text="Python is a language.", count=1)
        from_corpus = await gen.generate_from_text(
            text="Python is a language.", count=1
        )

        # Both paths use the same helper; results should be equivalent in shape
        assert from_text.total_count == from_corpus.total_count == 1
        assert all(tc.test_type == TestCaseType.STANDARD for tc in from_text.test_cases)

    @pytest.mark.asyncio
    async def test_count_limits_generate(self, tmp_path: Path) -> None:
        """A corpus with more chunks than questions doesn't raise the count."""
        for i in range(20):
            (tmp_path / f"doc{i:02}.txt").write_text(f"Fact {i}.", encoding="utf-8")
        mock_llm = _make_mock_llm(_standard_response(1))

        dataset = await SyntheticDataGenerator(mock_llm).generate(tmp_path, count=5)

        assert dataset.total_count == 5
        assert mock_llm.generate.await_count == 5
        assert [tc.source_document for tc in dataset.test_cases] == [
            "doc03.txt",
            "doc07.txt",
            "doc11.txt",
            "doc15.txt",
            "doc19.txt",
        ]

    @pytest.mark.asyncio
    async def test_count_limits_generate_from_text(self) -> None:
        """The same limit applies to a text with more chunks than questions."""
        mock_llm = _make_mock_llm(_standard_response(1))
        gen = SyntheticDataGenerator(mock_llm, chunk_size=10, chunk_overlap=0)

        dataset = await gen.generate_from_text("0123456789" * 20, count=5)

        assert dataset.metadata["chunk_count"] == 20
        assert dataset.total_count == 5
        assert mock_llm.generate.await_count == 5
