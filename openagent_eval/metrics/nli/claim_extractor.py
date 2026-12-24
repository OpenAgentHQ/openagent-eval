"""Claim extractor for splitting answers into atomic claims.

Extracts individual factual claims from a generated answer so each
can be independently verified against context using NLI.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Claim:
    """An atomic factual claim extracted from an answer.

    Attributes:
        text: The claim text.
        index: Position of the claim in the original answer.
    """

    text: str
    index: int


class ClaimExtractor:
    """Extracts atomic claims from generated answers.

    Splits an answer into individual factual statements that can each
    be independently verified against context using NLI scoring.

    List markers are removed. Citations such as "[2]" stay in the claims.

    Example:
        ```python
        extractor = ClaimExtractor()
        claims = extractor.extract(
            "Python was created by Guido van Rossum. It was released in 1991."
        )
        # [Claim(text="Python was created by Guido van Rossum", index=0),
        #  Claim(text="It was released in 1991", index=1)]
        ```
    """

    # Marks where a numbered list item starts
    _ITEM_BREAK = "\x1e"

    # Sentence-ending patterns
    _SENTENCE_SPLIT = re.compile(rf"(?<=[.!?])\s+|\s*{_ITEM_BREAK}\s*")

    # "1.", "1)", "-", "*" or "•" at the start of a line or after a sentence end.
    # A list can also start after a colon: "Steps: 1. Open Settings. 2. Click Reset."
    _LIST_MARKER = re.compile(
        r"(^[ \t]*|(?<=[.!?])\s+|(?<=:)\s+(?=1[.)]))(?:(\d{1,2})[.)]|[-*\u2022])\s+(?=\S)",
        re.MULTILINE,
    )

    # A number after one of these is part of the sentence: "Dec. 1", "No. 1"
    _ABBREVIATION = re.compile(
        r"\b(?:Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec|No|Fig|Vol)\.$"
    )

    _CONJUNCTION = re.compile(
        r",\s*(?:and|but|also|moreover|furthermore|however)\s+", re.IGNORECASE
    )

    _SUBJECT_PRONOUNS = frozenset(
        {"i", "you", "he", "she", "it", "we", "they", "there"}
    )

    # Common verbs that show a statement rather than a list item
    # fmt: off
    _VERBS = frozenset({
        "is", "are", "was", "were", "has", "have", "had", "does",
        "do", "did", "can", "could", "will", "would", "shall", "should",
        "may", "might", "must", "isn't", "aren't", "wasn't", "weren't", "hasn't",
        "haven't", "hadn't", "doesn't", "don't", "didn't", "can't", "cannot", "couldn't",
        "won't", "wouldn't", "shouldn't",
    })
    # fmt: on

    # A verb after one of these describes the list item: "support that is free"
    _RELATIVE_WORDS = frozenset({"that", "which", "who", "whose", "where", "when"})

    def extract(self, answer: str) -> list[Claim]:
        """Extract atomic claims from an answer.

        Args:
            answer: The generated answer text.

        Returns:
            List of Claim objects, one per extracted claim.
        """
        if not answer or not answer.strip():
            return []

        # Split into sentences
        sentences = self._split_sentences(self._strip_formatting(answer))

        # Further split compound sentences
        claims: list[Claim] = []
        for sentence in sentences:
            sub_claims = self._split_compound(sentence)
            for sub_claim in sub_claims:
                cleaned = self._clean_claim(sub_claim)
                if cleaned:
                    claims.append(Claim(text=cleaned, index=len(claims)))

        return claims

    def _strip_formatting(self, text: str) -> str:
        """Remove list markers, which are not part of any claim."""
        markers = [
            match
            for match in self._LIST_MARKER.finditer(text)
            if "\n" in match[1]
            or not self._ABBREVIATION.search(text[: match.start()][-6:])
        ]
        numbers = {int(match[2]) for match in markers if match[2]}

        parts: list[str] = []
        end = 0
        for match in markers:
            if match[2] and not self._is_list_number(match, numbers):
                continue
            starts_item = match[2] and int(match[2]) > 1
            parts += [
                text[end : match.start()],
                self._ITEM_BREAK if starts_item else " ",
            ]
            end = match.end()
        stripped = "".join(parts) + text[end:]
        return stripped

    def _is_list_number(self, match: re.Match[str], numbers: set[int]) -> bool:
        """Tell a list number from an answer such as "8. They orbit the Sun."

        A list number starts a line as 1, or has a neighbour in the same list.
        """
        number = int(match[2])
        before = match.string[: match.start()]
        starts_line = not before or before.endswith("\n") or "\n" in match[1]
        if starts_line and number == 1:
            return True
        has_neighbour = number - 1 in numbers or number + 1 in numbers
        return has_neighbour and (starts_line or 1 in numbers)

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        sentences = self._SENTENCE_SPLIT.split(text.strip())
        return [s.strip() for s in sentences if s.strip()]

    def _split_compound(self, sentence: str) -> list[str]:
        """Split a sentence that joins several statements into one claim each.

        Splits at a comma and a conjunction such as "and" or "but", unless the
        text after it only continues a list. Otherwise splits at semicolons.
        """
        parts: list[str] = []
        start = 0
        for match in self._CONJUNCTION.finditer(sentence):
            left = sentence[start : match.start()]
            if self._joins_statements(left, sentence[match.end() :]):
                parts.append(left)
                start = match.end()
        if parts:
            return [*parts, sentence[start:]]
        return re.split(r";\s*", sentence)

    def _joins_statements(self, left: str, right: str) -> bool:
        """Tell "it is fast, and it is free" from "English, Hindi, and Tamil".

        When unsure, the text stays together: part of a list is not a claim, so
        checking it alone would mark a correct answer as unsupported.
        """
        words = self._words_before_clause_end(right)
        if words and words[0] in self._SUBJECT_PRONOUNS:
            return True
        if not re.search(r",\s", left):
            # No list so far. One or two words can't be a statement of their own.
            return len(words) > 2
        # After a list, both sides need a verb, and the right one a subject too.
        has_verb = not self._VERBS.isdisjoint(re.findall(r"[a-z']+", left.lower()))
        return (
            has_verb
            and not self._VERBS.isdisjoint(words[1:])
            and (words[0] not in self._VERBS)
        )

    def _words_before_clause_end(self, text: str) -> list[str]:
        """Return the lowercase words before a comma or a word such as "which"."""
        words: list[str] = []
        for word in re.split(r"[,;]\s", text, maxsplit=1)[0].lower().split():
            word = word.replace("\u2019", "'").strip("*_`\"'.:!?()")
            if word in self._RELATIVE_WORDS:
                break
            words.append(word)
        return words

    def _clean_claim(self, text: str) -> str:
        """Clean and normalize a claim string."""
        text = text.strip()
        # Remove leading/trailing punctuation
        text = text.strip(".,;:!?")
        # Normalize whitespace
        text = re.sub(r"\s+", " ", text)
        return text

    def extract_with_context(
        self, answer: str, contexts: list[str]
    ) -> list[tuple[Claim, str]]:
        """Extract claims and pair each with the most relevant context.

        Uses simple keyword overlap to find the best matching context
        for each claim. For NLI-based matching, use EvidenceFinder.

        Args:
            answer: The generated answer text.
            contexts: List of context strings.

        Returns:
            List of (Claim, best_matching_context) tuples.
        """
        claims = self.extract(answer)
        if not contexts:
            return [(claim, "") for claim in claims]

        paired: list[tuple[Claim, str]] = []
        for claim in claims:
            best_ctx = self._find_best_context(claim.text, contexts)
            paired.append((claim, best_ctx))

        return paired

    def _find_best_context(self, claim: str, contexts: list[str]) -> str:
        """Find the context with highest keyword overlap to the claim."""
        claim_words = set(claim.lower().split())
        best_score = -1
        best_ctx = contexts[0] if contexts else ""

        for ctx in contexts:
            ctx_words = set(ctx.lower().split())
            overlap = len(claim_words & ctx_words)
            if overlap > best_score:
                best_score = overlap
                best_ctx = ctx

        return best_ctx
