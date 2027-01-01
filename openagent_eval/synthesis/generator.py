"""Synthetic data generator — the orchestrator for test case generation.

Combines QuestionGenerator and AdversarialTestCaseGenerator to produce
comprehensive synthetic datasets from document corpora.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from openagent_eval.exceptions.synthesis import SynthesisExecutionError
from openagent_eval.synthesis.adversarial import AdversarialTestCaseGenerator
from openagent_eval.synthesis.models import (
    SyntheticDataset,
    TestCase,
    TestCaseType,
)
from openagent_eval.synthesis.question_gen import QuestionGenerator

if TYPE_CHECKING:
    from openagent_eval.providers.base.llm import LLMProvider

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default chunking parameters
# ---------------------------------------------------------------------------

DEFAULT_CHUNK_SIZE = 2000  # characters
DEFAULT_CHUNK_OVERLAP = 200  # characters


def _validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Validate chunking parameters so chunking always makes forward progress.

    Args:
        chunk_size: Maximum chunk size in characters.
        chunk_overlap: Overlap between consecutive chunks.

    Raises:
        ValueError: If chunk_size is not positive, chunk_overlap is negative,
            or chunk_overlap is greater than or equal to chunk_size.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be non-negative, got {chunk_overlap}")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than "
            f"chunk_size ({chunk_size})"
        )


def _chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks.

    Args:
        text: The text to chunk.
        chunk_size: Maximum chunk size in characters.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        List of text chunks.

    Raises:
        ValueError: If chunk_size is not positive, chunk_overlap is negative,
            or chunk_overlap is greater than or equal to chunk_size.
    """
    _validate_chunk_params(chunk_size, chunk_overlap)
    if not text.strip():
        return []

    chunks: list[str] = []
    start = 0
    text_length = len(text.rstrip())

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        # Another chunk would only repeat the overlap of this one.
        if end == text_length:
            break
        start += chunk_size - chunk_overlap

    return chunks


def _spread_questions(count: int, chunk_count: int) -> list[int]:
    """Decide how many questions to ask about each chunk.

    The numbers add up to ``count`` and differ by at most one. With fewer
    questions than chunks, the chunks that get one are spread evenly over the
    corpus, so a small count doesn't only cover the first documents.

    Args:
        count: Total number of questions.
        chunk_count: Number of chunks to spread them over.

    Returns:
        Number of questions for each chunk, in chunk order.
    """
    count = max(count, 0)
    return [
        (i + 1) * count // chunk_count - i * count // chunk_count
        for i in range(chunk_count)
    ]


def _read_corpus(corpus_path: str | Path) -> list[tuple[str, str]]:
    """Read all text files from a corpus directory.

    Args:
        corpus_path: Path to the corpus directory.

    Returns:
        List of (filename, content) tuples.

    Raises:
        SynthesisExecutionError: If the path doesn't exist, can't be read,
            or any files fail to read.
    """
    path = Path(corpus_path)
    if not path.exists():
        raise SynthesisExecutionError(
            message=f"Corpus path does not exist: {path}",
            details={"path": str(path)},
        )

    if path.is_file():
        try:
            content = path.read_text(encoding="utf-8")
            return [(path.name, content)]
        except Exception as e:
            raise SynthesisExecutionError(
                message=f"Failed to read corpus file: {path}",
                original_error=e,
                details={"path": str(path)},
            ) from e

    documents: list[tuple[str, str]] = []
    failed_files: list[dict[str, str]] = []

    for file_path in sorted(path.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in {
            ".txt",
            ".md",
            ".rst",
            ".html",
            ".json",
            ".jsonl",
        }:
            try:
                content = file_path.read_text(encoding="utf-8")
                documents.append((str(file_path.relative_to(path)), content))
            except Exception as e:
                failed_files.append(
                    {"file": str(file_path.relative_to(path)), "error": str(e)}
                )
                logger.warning("Failed to read %s: %s", file_path, e)

    if failed_files:
        raise SynthesisExecutionError(
            message=f"Failed to read {len(failed_files)} file(s) from corpus",
            details={"failed_files": failed_files, "corpus_path": str(path)},
        )

    return documents


class SyntheticDataGenerator:
    """Orchestrates synthetic test data generation from a document corpus.

    Reads documents, chunks them, and uses LLM-based generators to produce
    both standard and adversarial test cases for RAG evaluation.

    Usage::

        generator = SyntheticDataGenerator(llm_provider=openai_provider)
        dataset = await generator.generate(
            corpus_path="./knowledge_base/",
            count=100,
            adversarial=True,
        )

        # Or with a single document
        dataset = await generator.generate_from_text(
            text="Your document content here...",
            count=10,
        )
    """

    def __init__(
        self,
        llm_provider: LLMProvider,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        max_concurrent: int = 5,
    ) -> None:
        """Initialize the synthetic data generator.

        Args:
            llm_provider: LLM provider for question generation.
            chunk_size: Maximum chunk size in characters.
            chunk_overlap: Overlap between consecutive chunks.
            max_concurrent: Maximum concurrent LLM calls per generation (positive).

        Raises:
            ValueError: If chunk_size or max_concurrent is not positive,
                chunk_overlap is negative, or chunk_overlap is greater than
                or equal to chunk_size.
        """
        _validate_chunk_params(chunk_size, chunk_overlap)
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be at least 1")
        self._llm = llm_provider
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._max_concurrent = max_concurrent
        self._question_gen = QuestionGenerator(llm_provider)
        self._adversarial_gen = AdversarialTestCaseGenerator(llm_provider)

    async def _generate_standard_cases(
        self,
        chunks: list[tuple[str, int, str]],
        question_counts: list[int],
        semaphore: asyncio.Semaphore,
    ) -> list[TestCase]:
        """Generate standard test cases for a list of chunks.

        Args:
            chunks: List of (source_document, chunk_index, chunk_text) tuples.
            question_counts: Number of questions for each chunk. Chunks with
                zero are skipped.
            semaphore: Bounds concurrent LLM calls.

        Returns:
            List of generated standard TestCase instances.
        """

        async def _generate_one(
            filename: str,
            chunk_idx: int,
            chunk: str,
            num_questions: int,
        ) -> list[TestCase]:
            async with semaphore:
                return await self._question_gen.generate(
                    context=chunk,
                    count=num_questions,
                    source_document=filename,
                    chunk_index=chunk_idx,
                )

        tasks: list[asyncio.Task[list[TestCase]]] = []
        for (filename, chunk_idx, chunk), n in zip(
            chunks, question_counts, strict=True
        ):
            if n > 0:
                task = asyncio.create_task(_generate_one(filename, chunk_idx, chunk, n))
                tasks.append(task)

        results = await asyncio.gather(*tasks, return_exceptions=True)

        test_cases: list[TestCase] = []
        for result in results:
            if isinstance(result, BaseException):
                if not isinstance(result, Exception):
                    raise result
                logger.warning("Standard generation failed: %s", result)
                continue
            test_cases.extend(result)

        return test_cases

    async def _generate_adversarial_cases(
        self,
        chunks: list[tuple[str, int, str]],
        count_per_type: int,
        semaphore: asyncio.Semaphore,
        test_types: list[TestCaseType] | None = None,
    ) -> list[TestCase]:
        """Generate adversarial test cases for a list of chunks.

        Args:
            chunks: List of (source_document, chunk_index, chunk_text) tuples.
            count_per_type: Number of adversarial cases per type per chunk.
            semaphore: Bounds concurrent LLM calls.
            test_types: Adversarial types to generate (None = all).

        Returns:
            List of generated adversarial TestCase instances.
        """

        async def _generate_one(
            filename: str,
            chunk_idx: int,
            chunk: str,
        ) -> list[TestCase]:
            # Each adversarial type makes its own LLM call. Pass the same
            # per-generation limiter to the fan-out rather than holding one
            # permit for the entire chunk.
            return await self._adversarial_gen.generate_all_types(
                context=chunk,
                count_per_type=count_per_type,
                source_document=filename,
                chunk_index=chunk_idx,
                test_types=test_types,
                semaphore=semaphore,
            )

        tasks: list[asyncio.Task[list[TestCase]]] = []
        for filename, chunk_idx, chunk in chunks:
            task = asyncio.create_task(_generate_one(filename, chunk_idx, chunk))
            tasks.append(task)

        results = await asyncio.gather(*tasks, return_exceptions=True)

        test_cases: list[TestCase] = []
        for result in results:
            if isinstance(result, BaseException):
                if not isinstance(result, Exception):
                    raise result
                logger.warning("Adversarial generation failed: %s", result)
                continue
            test_cases.extend(result)

        return test_cases

    async def generate(
        self,
        corpus_path: str | Path,
        count: int = 100,
        adversarial: bool = False,
        adversarial_count_per_chunk: int = 1,
        adversarial_types: list[TestCaseType] | None = None,
    ) -> SyntheticDataset:
        """Generate synthetic test cases from a document corpus.

        Args:
            corpus_path: Path to the corpus directory or file.
            count: Total number of standard test cases to generate.
            adversarial: Whether to also generate adversarial test cases.
            adversarial_count_per_chunk: Number of adversarial cases per chunk per type.
            adversarial_types: Specific adversarial types to generate (None or empty = all types).

        Returns:
            SyntheticDataset with all generated test cases.
        """
        documents = _read_corpus(corpus_path)
        if not documents:
            raise SynthesisExecutionError(
                message="No readable documents found in corpus",
                details={"corpus_path": str(corpus_path)},
            )

        # Chunk all documents
        all_chunks: list[tuple[str, int, str]] = []
        for filename, content in documents:
            chunks = _chunk_text(content, self._chunk_size, self._chunk_overlap)
            for idx, chunk in enumerate(chunks):
                all_chunks.append((filename, idx, chunk))

        if not all_chunks:
            raise SynthesisExecutionError(
                message="No content chunks produced from corpus",
                details={"document_count": len(documents)},
            )

        # Generate standard test cases
        semaphore = asyncio.Semaphore(self._max_concurrent)
        all_test_cases = await self._generate_standard_cases(
            all_chunks, _spread_questions(count, len(all_chunks)), semaphore
        )

        # Generate adversarial test cases if requested
        if adversarial:
            adv_cases = await self._generate_adversarial_cases(
                all_chunks,
                adversarial_count_per_chunk,
                semaphore,
                adversarial_types or None,
            )
            all_test_cases.extend(adv_cases)

        return SyntheticDataset(
            test_cases=all_test_cases,
            metadata={
                "corpus_path": str(corpus_path),
                "document_count": len(documents),
                "chunk_count": len(all_chunks),
                "requested_count": count,
                "adversarial": adversarial,
            },
        )

    async def generate_from_text(
        self,
        text: str,
        count: int = 10,
        adversarial: bool = False,
        adversarial_count_per_type: int = 1,
        adversarial_types: list[TestCaseType] | None = None,
        source_name: str = "inline_text",
    ) -> SyntheticDataset:
        """Generate synthetic test cases from raw text.

        This is a convenience method for generating test cases from a string
        without needing to create files on disk.

        Args:
            text: The document text to generate from.
            count: Number of standard test cases to generate.
            adversarial: Whether to also generate adversarial test cases.
            adversarial_count_per_type: Number of adversarial cases per type.
            adversarial_types: Specific adversarial types to generate (None or empty = all types).
            source_name: Identifier for the source text.

        Returns:
            SyntheticDataset with all generated test cases.
        """
        chunks = _chunk_text(text, self._chunk_size, self._chunk_overlap)
        if not chunks:
            raise SynthesisExecutionError(
                message="No content chunks produced from text",
                details={"text_length": len(text)},
            )

        # Normalize chunks to (source_document, chunk_index, chunk_text) tuples
        chunk_tuples: list[tuple[str, int, str]] = [
            (source_name, i, chunk) for i, chunk in enumerate(chunks)
        ]

        semaphore = asyncio.Semaphore(self._max_concurrent)
        all_test_cases = await self._generate_standard_cases(
            chunk_tuples, _spread_questions(count, len(chunk_tuples)), semaphore
        )

        if adversarial:
            adv_cases = await self._generate_adversarial_cases(
                chunk_tuples,
                adversarial_count_per_type,
                semaphore,
                adversarial_types or None,
            )
            all_test_cases.extend(adv_cases)

        return SyntheticDataset(
            test_cases=all_test_cases,
            metadata={
                "source_name": source_name,
                "chunk_count": len(chunks),
                "requested_count": count,
                "adversarial": adversarial,
            },
        )
