"""Concurrency guarantees for synthetic generation, without a live provider."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

import pytest

from openagent_eval.providers.base.llm import LLMProvider
from openagent_eval.synthesis.adversarial import AdversarialTestCaseGenerator
from openagent_eval.synthesis.generator import SyntheticDataGenerator
from openagent_eval.synthesis.models import TestCaseType as CaseType

if TYPE_CHECKING:
    from pathlib import Path


class _TrackingLLM(LLMProvider):
    """Count concurrent provider calls, with deterministic cooperative scheduling."""

    name = "tracking"
    description = "Local concurrency fixture"

    def __init__(
        self,
        *,
        fail_calls: frozenset[int] = frozenset(),
        block_after: int | None = None,
    ) -> None:
        self.calls = 0
        self.active = 0
        self.peak = 0
        self.fail_calls = fail_calls
        self.block_after = block_after
        self.blocked = asyncio.Event()
        self.release = asyncio.Event()

    async def generate(self, prompt: str, **kwargs: object) -> str:
        self.calls += 1
        call = self.calls
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            if self.block_after is not None and call > self.block_after:
                if self.active >= 2:
                    self.blocked.set()
                await self.release.wait()
            # Yield once rather than sleeping for an arbitrary duration.
            # Other ready provider calls can enter before this one finishes.
            await asyncio.sleep(0)
            if call in self.fail_calls:
                raise RuntimeError("fixture provider failure")
            return json.dumps([{"question": f"Question {call}?", "answer": "Answer"}])
        finally:
            self.active -= 1

    async def get_token_count(self, text: str) -> int:
        return len(text.split())


_TEXT = "word " * 40  # four 50-character chunks, no overlap


@pytest.mark.asyncio
@pytest.mark.parametrize("max_concurrent", [1, 2, 4])
@pytest.mark.parametrize("from_corpus", [False, True])
async def test_adversarial_generation_bounds_individual_provider_calls(
    tmp_path: Path, max_concurrent: int, from_corpus: bool
) -> None:
    llm = _TrackingLLM()
    generator = SyntheticDataGenerator(
        llm, chunk_size=50, chunk_overlap=0, max_concurrent=max_concurrent
    )
    if from_corpus:
        (tmp_path / "doc.txt").write_text(_TEXT, encoding="utf-8")
        result = await generator.generate(tmp_path, count=4, adversarial=True)
    else:
        result = await generator.generate_from_text(_TEXT, count=4, adversarial=True)

    # All four standard calls and all five adversarial types per chunk run.
    assert result.total_count == 24
    assert result.metadata["chunk_count"] == 4
    assert result.type_counts == {test_type.value: 4 for test_type in CaseType}
    assert llm.calls == 24
    assert llm.peak == max_concurrent
    assert llm.active == 0


@pytest.mark.asyncio
async def test_standard_generation_remains_concurrent_and_bounded() -> None:
    llm = _TrackingLLM()
    generator = SyntheticDataGenerator(
        llm, chunk_size=50, chunk_overlap=0, max_concurrent=3
    )
    result = await generator.generate_from_text(_TEXT, count=4)

    assert result.total_count == 4
    assert result.type_counts == {"standard": 4}
    assert llm.calls == 4
    assert llm.peak == 3
    assert llm.active == 0


@pytest.mark.asyncio
async def test_selected_adversarial_types_preserve_filtering_and_concurrency() -> None:
    llm = _TrackingLLM()
    generator = SyntheticDataGenerator(
        llm, chunk_size=50, chunk_overlap=0, max_concurrent=2
    )
    result = await generator.generate_from_text(
        _TEXT,
        count=4,
        adversarial=True,
        adversarial_types=[
            CaseType.AMBIGUOUS,
            CaseType.STANDARD,
            CaseType.UNANSWERABLE,
            CaseType.AMBIGUOUS,
        ],
    )

    assert result.total_count == 12
    assert result.type_counts == {"standard": 4, "ambiguous": 4, "unanswerable": 4}
    assert llm.calls == 12
    assert llm.peak == 2
    assert llm.active == 0


@pytest.mark.asyncio
async def test_provider_errors_release_capacity_for_remaining_calls() -> None:
    # One standard call and the first adversarial call fail.
    llm = _TrackingLLM(fail_calls=frozenset({1, 5}))
    generator = SyntheticDataGenerator(
        llm, chunk_size=50, chunk_overlap=0, max_concurrent=2
    )

    result = await asyncio.wait_for(
        generator.generate_from_text(_TEXT, count=4, adversarial=True), timeout=5
    )

    assert result.total_count == 22
    assert result.type_counts["standard"] == 3
    assert llm.calls == 24
    assert llm.peak == 2
    assert llm.active == 0

    # Later operations on the same generator are not left with a lost permit.
    again = await generator.generate_from_text(_TEXT, count=4, adversarial=True)
    assert again.total_count == 24
    assert llm.calls == 48
    assert llm.peak == 2
    assert llm.active == 0


@pytest.mark.asyncio
async def test_cancellation_unwinds_active_and_waiting_adversarial_calls() -> None:
    # The four standard calls finish, while adversarial provider calls wait.
    llm = _TrackingLLM(block_after=4)
    generator = SyntheticDataGenerator(
        llm, chunk_size=50, chunk_overlap=0, max_concurrent=2
    )
    task = asyncio.create_task(
        generator.generate_from_text(_TEXT, count=4, adversarial=True)
    )
    try:
        await asyncio.wait_for(llm.blocked.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert llm.active == 0
        assert llm.peak == 2
        assert llm.calls == 6

        llm.release.set()
        again = await asyncio.wait_for(
            generator.generate_from_text(_TEXT, count=4, adversarial=True), timeout=5
        )
        assert again.total_count == 24
        assert llm.active == 0
        assert llm.peak == 2
    finally:
        # Ensure a failed assertion never leaves an outstanding task.
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_direct_adversarial_generator_without_limit_stays_parallel() -> None:
    llm = _TrackingLLM()
    generator = AdversarialTestCaseGenerator(llm)
    result = await generator.generate_all_types("Some context.")

    assert len(result) == 5
    assert llm.calls == 5
    assert llm.peak == 5
    assert llm.active == 0


@pytest.mark.parametrize("max_concurrent", [0, -1])
def test_invalid_concurrency_limit_is_rejected(max_concurrent: int) -> None:
    # A zero-permit semaphore would never make progress.
    with pytest.raises(ValueError, match="max_concurrent"):
        SyntheticDataGenerator(_TrackingLLM(), max_concurrent=max_concurrent)
