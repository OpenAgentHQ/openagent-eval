"""Negation check shared by the word-based metric fallbacks."""

from __future__ import annotations

import re

_NEGATIONS = frozenset({"no", "not", "never", "none", "neither", "nor", "without"})
_STOPWORDS = frozenset(
    re.findall(
        r"\w+",
        "a an and are as at be been by did do does for from had has have in is it of on "
        "or that the this to was were will with",
    )
)
# Clauses, not whole sentences: "Refunds take 5 days, but shipping is not refunded"
# must not count as denying "Refunds take 5 days".
_CLAUSE_BREAK = re.compile(
    r"[.!?;:,]+(?:\s+|$)|\n+|\b(?:but|however|although|though|while|whereas)\b"
    r"|\band\s+(?=(?:(?:is|are|was|were|do|does|did|can|will|has|have|had)\s+)?"
    r"(?:not|no|never|without)\b)"
)
# "not safe for children and safe for adults": unclear what the negation covers.
_UNCLEAR_SCOPE = re.compile(r"\b(?:not|no|never|without)\b.*\band\b", re.DOTALL)
_SAME_CLAIM_SIMILARITY = 0.6


def _clauses(text: str) -> list[tuple[frozenset[str], bool, bool]]:
    """Split text into clauses of (content words, is negated, scope is unclear)."""
    text = text.lower().replace("\u2019", "'")
    text = text.replace("cannot", "can not").replace("can't", "can not")
    text = re.sub(r"n't\b", " not", text).replace("not only", "")
    clauses = []
    for part in _CLAUSE_BREAK.split(text):
        words = set(re.findall(r"\w+", part))
        content = frozenset(words - _NEGATIONS - _STOPWORDS)
        if content:
            unclear = bool(_UNCLEAR_SCOPE.search(part))
            clauses.append((content, bool(words & _NEGATIONS), unclear))
    return clauses


def contradicts_by_negation(answer: str, contexts: list[str]) -> bool:
    """Whether an answer clause negates (or un-negates) its closest context clause."""
    context_clauses = [clause for text in contexts for clause in _clauses(text)]
    for words, negated, unclear in _clauses(answer):
        # The closest clause shares the most words with the answer, then is the most
        # similar overall (Dice). On a tie, a clause that agrees with the answer wins.
        _, similarity, agrees = max(
            (
                (
                    len(words & other),
                    2 * len(words & other) / (len(words) + len(other)),
                    negated == flag or ((unclear or other_unclear) and words != other),
                )
                for other, flag, other_unclear in context_clauses
            ),
            default=(0, 0.0, True),
        )
        if similarity >= _SAME_CLAIM_SIMILARITY and not agrees:
            return True
    return False
