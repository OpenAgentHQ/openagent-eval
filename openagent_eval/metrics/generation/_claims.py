"""NLI claim checking shared by faithfulness and hallucination."""

from __future__ import annotations

import re
from dataclasses import dataclass

# "[2]", "[1, 3]" or "[1-3]"
_CITATION = r"\[\d{1,3}(?:\s*[,\u2013-]\s*\d{1,3})*\]"
# Citations in a row. Not an index such as "row[2]" or a link such as "[2](url)".
# Chinese and Japanese put no space before a citation.
_CITATIONS = re.compile(
    rf"(?:[ \t]+|(?<![^\W\u3040-\u30ff\u3400-\u9fff])(?<![)\]]))"
    rf"{_CITATION}(?:[ \t,]*{_CITATION})*(?![(\[])"
)
_BRACKETED_VALUE = re.compile(r"\[\s*[+-]?\d[\d\s.,;:+\u2013-]*\]")

# Text that can't end a statement: the start of a line, a symbol such as "=" or ":",
# a form of "be", a preposition or an article
_UNFINISHED = re.compile(
    r"(?:^|[:=?<>(\uff1a\uff1f]|['\u2019](?:s|re|m)|\b(?:is|are|was|were|am|be|been|"
    r"being|about|above|after|against|around|as|at|before|below|between|by|during|for|"
    r"from|in|into|near|of|on|onto|over|per|since|than|through|to|under|until|via|with|"
    r"within|without|the|a|an))\W*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ClaimSupport:
    """How many of an answer's claims its contexts support."""

    supported: int
    total: int
    model: str


def _strip_citations(answer: str, contexts: list[str]) -> str:
    """Remove citations such as "[2]", which point at one of the contexts.

    A bracket can also be a value, and removing that could make a wrong answer look
    supported, so unclear brackets stay. If a context has numbers in brackets, all
    of the answer's brackets stay.

    A small value can still be taken for a citation: with three contexts,
    "The function returns [1, 2, 3]." loses its list if no context has brackets.
    """
    if any(_BRACKETED_VALUE.search(context) for context in contexts):
        return answer

    def replace(match: re.Match[str]) -> str:
        cited = all(
            _cites_contexts(group, len(contexts))
            for group in re.findall(_CITATION, match[0])
        )
        # Only the last words matter, and scanning a very long line would be slow
        before = answer[max(0, match.start() - 50) : match.start()]
        line = before.rpartition("\n")[2]
        return "" if cited and not _UNFINISHED.search(line) else match[0]

    return _CITATIONS.sub(replace, answer)


def _cites_contexts(bracket: str, count: int) -> bool:
    """Whether the numbers increase and all lie between 1 and ``count``."""
    numbers = [int(number) for number in re.findall(r"\d+", bracket)]
    return numbers == sorted(set(numbers)) and 1 <= numbers[0] <= numbers[-1] <= count


def check_claims(answer: str, contexts: list[str]) -> ClaimSupport:
    """Count the claims in ``answer`` that some context supports.

    Citations of the contexts, such as "[2]", are not part of a claim.

    Raises:
        ImportError: If the NLI dependencies are not installed.
    """
    from openagent_eval.metrics.nli import ClaimExtractor, EvidenceFinder
    from openagent_eval.metrics.nli.judge import get_default_judge

    judge = get_default_judge()
    claims = ClaimExtractor().extract(_strip_citations(answer, contexts))
    if not claims:
        return ClaimSupport(supported=0, total=0, model=judge.model_name)
    _, matches = EvidenceFinder(judge).score_faithfulness(claims, contexts)
    supported = sum(
        1 for m in matches if m is not None and m.nli_result.entailed_score >= 0.5
    )
    return ClaimSupport(supported, len(claims), judge.model_name)
