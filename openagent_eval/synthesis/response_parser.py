"""Shared LLM response parser for synthesis generators.

This module exposes a single public function that turns a raw LLM response into
a list of plain ``{"question": ..., "answer": ...}`` dictionaries. It normalizes
field types and leaves content validation to the generators.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

# A dict whose first key is in single quotes, as Python prints it.
_PYTHON_STYLE = re.compile(r"\{\s*'[^']*'\s*:")
# A key or value that opens with a single quote. JSON has none.
_SINGLE_QUOTED = re.compile(r"[\[{,:]\s*'")
_DOUBLE_QUOTED_STRING = re.compile(r'"(?:[^"\\]|\\.)*"', re.DOTALL)


def _load(text: str) -> Any:
    """Read a JSON value, or the same value written as a Python literal.

    Raises:
        ValueError: If the text is neither.
    """
    try:
        return json.loads(text)
    except ValueError:
        # With double quotes only, the patterns in the parser do better: a
        # Python literal would turn the \t of LaTeX's \theta into a tab.
        if not _SINGLE_QUOTED.search(_DOUBLE_QUOTED_STRING.sub('""', text)):
            raise
    try:
        return ast.literal_eval(text.strip())
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        # Not valid Python either, for example because it mixes in JSON's
        # true or null. This breaks on apostrophes, so it comes last.
        if not _PYTHON_STYLE.search(text):
            raise ValueError("Neither JSON nor a Python literal") from None
        return json.loads(text.replace("'", '"'))


def _text_pairs(item: dict[str, Any]) -> list[dict[str, str]]:
    """Give the item's question and answer, or nothing if either isn't text.

    A missing value becomes an empty string and a number becomes text.
    """
    pair: dict[str, str] = {}
    for key in ("question", "answer"):
        value = item.get(key, "")
        if isinstance(value, bool) or not isinstance(value, str | int | float):
            return []
        pair[key] = str(value)
    return [pair]


def parse_question_answer_response(raw_response: str) -> list[dict[str, str]]:
    """Parse a raw LLM response into raw question/answer pairs.

    Applies the same five-tier fallback used by both question and adversarial
    generators:

    1. A single JSON object.
    2. A JSON array of objects.
    3. Individual JSON objects found anywhere in the text.
    4. A strict regex matching ``{"question": "...", "answer": "..."}``.
    5. A loose fallback regex pairing standalone ``"question"`` and
       ``"answer"`` values.

    The returned dictionaries have string ``question`` and ``answer`` values.
    Numbers are converted, and pairs with any other type are dropped.
    Empty strings are preserved so that callers can apply their own validation
    rules (e.g. adversarial generators may keep empty answers).

    Args:
        raw_response: The raw text returned by the LLM.

    Returns:
        A list of parsed question/answer dictionaries. May be empty if no pairs
        could be extracted.
    """
    parsed: list[dict[str, str]] = []

    # Clean code blocks and normalize text
    text = raw_response.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1])

    # Strategy 0: Try parsing as a single JSON object (non-array response)
    try:
        data = _load(text)
        # A wrapper such as {"questions": [...]} is left to the next strategy.
        if isinstance(data, dict) and "question" in data:
            return _text_pairs(data)
    except (json.JSONDecodeError, ValueError):
        pass

    # Strategy 1: Try to extract JSON array and parse it
    try:
        start_idx = text.find("[")
        end_idx = text.rfind("]")
        if start_idx != -1 and end_idx > start_idx:
            array_text = text[start_idx : end_idx + 1]
        else:
            array_text = text

        # Clean the JSON
        array_text = re.sub(r",\s*([}\]])", r"\1", array_text)
        array_text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", array_text)

        data = _load(array_text)

        if isinstance(data, list):
            saw_pair = False
            for item in data:
                if isinstance(item, dict):
                    saw_pair |= "question" in item
                    parsed.extend(_text_pairs(item))
            if parsed:
                return parsed
            if saw_pair:
                # Never reparse rejected fields as nested or cross-entry pairs.
                # Separate objects outside the array can still be usable.
                text = text[:start_idx] + " " + text[end_idx + 1 :]
    except (json.JSONDecodeError, ValueError):
        pass

    # Strategy 2: Extract individual JSON objects and parse them
    try:
        obj_pattern = re.compile(r"\{[^{}]+\}", re.DOTALL)
        objects = obj_pattern.findall(text)

        saw_pair = False
        for obj_str in objects:
            try:
                # Clean the object
                obj_str = re.sub(r",\s*([}\]])", r"\1", obj_str)
                obj_str = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", obj_str)

                item = _load(obj_str)
                if isinstance(item, dict):
                    saw_pair |= "question" in item
                    parsed.extend(_text_pairs(item))
            except (json.JSONDecodeError, ValueError):
                continue

        # Loose regexes could join fields from different rejected objects.
        if parsed or saw_pair:
            return parsed
    except Exception:
        pass

    # The patterns below look for double quotes only.
    if _PYTHON_STYLE.search(text):
        text = text.replace("'", '"')

    # Strategy 3: Extract question-answer pairs using regex
    qa_pattern = re.compile(
        r'\{\s*"question"\s*:\s*"([^"]+)"\s*,\s*"answer"\s*:\s*"([^"]+)"\s*\}',
        re.IGNORECASE,
    )
    matches = qa_pattern.findall(text)

    for question, answer in matches:
        parsed.append({"question": question, "answer": answer})

    if parsed:
        return parsed

    # Strategy 4: Try to find any question-answer patterns
    question_pattern = re.compile(r'"question"\s*:\s*"([^"]+)"', re.IGNORECASE)
    answer_pattern = re.compile(r'"answer"\s*:\s*"([^"]+)"', re.IGNORECASE)

    questions = question_pattern.findall(text)
    answers = answer_pattern.findall(text)

    for question, answer in zip(questions, answers, strict=False):
        parsed.append({"question": question, "answer": answer})

    return parsed
