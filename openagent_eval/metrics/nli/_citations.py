"""Removal of numeric citations such as "[2]" from answers.

"[2]" can also be a value, as in "The function returns [2]". Removing a value can
make a wrong answer look supported, so a bracket is removed only where the text
before it reads as complete. Unclear brackets are kept.
"""

from __future__ import annotations

import re

_NUMBERS = r"\[[1-9]\d?(?:\s*[,\u2013-]\s*[1-9]\d?)*\]"

# One or more brackets in a row, but not a Markdown link or an index such as row[2]
_CITATIONS = re.compile(
    rf"(?:[ \t]+|(?<=[.!])){_NUMBERS}(?:[ \t]*{_NUMBERS})*(?![(\[\w])"
)

_CLAUSE_END = re.compile(r"\s*(?:$|[.,;!?](?!\d)|\n)")
_SENTENCE_START = re.compile(r"\s*(?:$|[.\n]|[A-Z*\u2022-])")
_ABBREVIATED = re.compile(
    r"\b(?:approx|ca|cf|ch|e\.g|eq|fig|i\.e|max|min|no|nos|p|pp|sec|vol|vs)\.$", re.I
)

_BE = "is|are|was|were|be|been"
_PREPOSITION = (
    "about|after|against|at|before|between|by|during|for|from|in|into|of|on|over|"
    "since|through|to|under|until|with|within|without"
)
_DETERMINER = "the|a|an|its|their|his|her|our|your|my"
_NAME = r"[A-Z][\w'-]*(?: [A-Z][\w'-]*){0,2}"
_UNIT = "(?:second|minute|hour|day|week|month|year)s?"

# "to the original card"; group 1 is the phrase to check for value words
_NOUN_PHRASE = rf"\b(?:{_PREPOSITION}) (?:{_DETERMINER}) ((?:[\w'-]+ )?[\w'-]+)$"
_COMPLETE_PHRASE = re.compile(_NOUN_PHRASE, re.I)
# "is free", "are paid", "in 1998", "take 30 days", "is Ann Lee", "in Paris"
_COMPLETE_SHORT = re.compile(
    rf"\b(?:(?:{_BE}) ([a-z][\w'-]*|\d[\d.,]*%?)|(?:{_PREPOSITION}) (\d[\d.,]*%?)"
    rf"|(?:{_BE}|{_PREPOSITION}) ({_NAME})|(\d+ {_UNIT}))$"
)

# Words that a number or list belongs to: "the range [1, 5]", "is about [5]"
_TAKES_VALUE = re.compile(
    r"\b(?:address|age|answer|argument|array|article|bound|bracket|case|cell|"
    r"channel|chapter|choice|class|code|column|coordinate|count|degree|"
    r"digit|dimension|element|entry|exponent|factor|figure|following|"
    r"function|gate|grade|grid|group|here|id|index|input|integer|interval|"
    r"item|key|left|length|level|limit|line|list|locker|matrix|max|maximum|"
    r"method|min|minimum|module|number|option|order|output|page|pair|"
    r"parameter|phase|point|port|position|power|print|question|range|rank|"
    r"rating|ratio|result|right|room|root|row|rule|score|seat|section|"
    r"sequence|series|set|setting|size|slot|solution|stage|step|sum|table|"
    r"terminal|token|total|tuple|type|value|variable|vector|version|volume|"
    r"width|zone)(?:s|es)?\b"
    r"|\b(?:about|above|all|almost|always|around|at|below|between|both|by|either|"
    r"first|for|from|in|just|last|least|like|more|most|near|never|next|not|now|of|"
    r"on|only|over|past|still|than|that|the|then|to|under|up|with|within|worth)$"
    r"|\b(?:assigned|awarded|called|dealt|fed|given|handed|labell?ed|named|numbered|"
    r"offered|passed|ranked|rated|scored|sent|shown|told)$"
    r"|(?:ly|ing)$",
    re.IGNORECASE,
)


def strip_citations(answer: str) -> str:
    """Remove numeric citations that follow a complete clause or sentence."""

    def replace(match: re.Match[str]) -> str:
        before = answer[: match.start()]
        after = answer[match.end() :]
        return "" if _is_citation(before, match[0], after) else match[0]

    return _CITATIONS.sub(replace, answer)


def _is_citation(before: str, brackets: str, after: str) -> bool:
    """Tell a citation from a value. Return False when it is unclear."""
    groups = re.findall(r"\[(.*?)\]", brackets)
    numbers = [[int(n) for n in re.findall(r"\d+", group)] for group in groups]
    if any(group != sorted(set(group)) for group in numbers):
        return False
    several = any(len(group) > 1 for group in numbers)

    line = before.rpartition("\n")[2].replace("*", "").replace("_", " ").rstrip()
    ended = line.endswith((".", "!"))
    sentence = re.split(r"[.!?]\s+", line)[-1]
    if several and _TAKES_VALUE.search(sentence.rstrip(".!")):
        return False
    if ended:
        return bool(_SENTENCE_START.match(after)) and not _ABBREVIATED.search(line)
    if not _CLAUSE_END.match(after):
        return False
    if any(len(group) > 2 for group in numbers) or re.search(r"[\u2013-]", brackets):
        return False
    return _is_complete(sentence, several=several)


def _is_complete(clause: str, *, several: bool) -> bool:
    """Whether a clause clearly needs nothing after it."""
    phrase = _COMPLETE_PHRASE.search(clause)
    if phrase:
        *adjective, noun = phrase[1].split()
        # In "in the test returns" or "in the end scored", the last word is a verb
        may_be_verb = bool(adjective) and noun.endswith(("s", "ed"))
        return not may_be_verb and not _TAKES_VALUE.search(phrase[1])
    # "14 [12, 18]" and "14 days [12, 18]" can be an interval
    short = None if several else _COMPLETE_SHORT.search(clause)
    return bool(short) and not _TAKES_VALUE.search(short[0].split(" ", 1)[1])
