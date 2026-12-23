"""NLI claim checking shared by faithfulness and hallucination."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ClaimSupport:
    """How many of an answer's claims its contexts support."""

    supported: int
    total: int
    model: str


def check_claims(answer: str, contexts: list[str]) -> ClaimSupport:
    """Count the claims in ``answer`` that some context supports.

    Raises:
        ImportError: If the NLI dependencies are not installed.
    """
    from openagent_eval.metrics.nli import ClaimExtractor, EvidenceFinder
    from openagent_eval.metrics.nli.judge import get_default_judge

    judge = get_default_judge()
    claims = ClaimExtractor().extract(answer)
    if not claims:
        return ClaimSupport(supported=0, total=0, model=judge.model_name)
    _, matches = EvidenceFinder(judge).score_faithfulness(claims, contexts)
    supported = sum(
        1 for m in matches if m is not None and m.nli_result.entailed_score >= 0.5
    )
    return ClaimSupport(supported, len(claims), judge.model_name)
