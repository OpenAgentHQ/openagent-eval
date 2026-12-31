"""Tests for the shared question/answer response parser."""

from __future__ import annotations

import pytest

from openagent_eval.synthesis.response_parser import parse_question_answer_response

APOSTROPHES = [
    {"question": "What is the company's policy?", "answer": "Refunds"},
    {"question": "Who decides?", "answer": "The company's owner"},
]


@pytest.mark.parametrize(
    "template",
    ["{}", "```python\n{}\n```", "Here are the questions:\n{}\nGood luck!"],
    ids=["plain", "code block", "with prose"],
)
def test_python_style_list_keeps_apostrophes(template: str) -> None:
    """repr() gives a Python-style list, with double quotes where needed."""
    response = template.format(repr(APOSTROPHES))

    assert parse_question_answer_response(response) == APOSTROPHES


def test_python_style_escaped_apostrophe() -> None:
    """An escaped apostrophe inside single quotes is kept too."""
    response = r"[{'question': 'What is the company\'s policy?', 'answer': 'Refunds'}]"

    assert parse_question_answer_response(response) == APOSTROPHES[:1]


def test_python_style_objects_without_a_list_keep_apostrophes() -> None:
    """Objects on separate lines are read one by one."""
    response = "\n".join(repr(pair) for pair in APOSTROPHES)

    assert parse_question_answer_response(response) == APOSTROPHES


@pytest.mark.parametrize(
    "template",
    ["{}", "[{}]", "Here is one:\n{}\nGood luck!"],
    ids=["object", "list", "with prose"],
)
@pytest.mark.parametrize(
    "pair",
    [
        """{"question": 'What is the policy?', "answer": 'Refunds, it\\'s easy'}""",
        """{"question": "What is the policy?", 'answer': "Refunds, it's easy"}""",
        """{'question': "What is the policy?", "answer": "Refunds, it's easy"}""",
    ],
    ids=["single-quoted values", "single-quoted second key", "single-quoted first key"],
)
def test_mixed_quote_styles_are_read(template: str, pair: str) -> None:
    """Python allows both quote styles in one dict."""
    assert parse_question_answer_response(template.format(pair)) == [
        {"question": "What is the policy?", "answer": "Refunds, it's easy"}
    ]


def test_backslashes_in_invalid_json_are_kept() -> None:
    r"""The \i makes this invalid JSON. As Python, \t would become a tab."""
    response = r'[{"question": "Is $\theta \in R$?", "answer": "Yes"}]'

    assert parse_question_answer_response(response) == [
        {"question": r"Is $\theta \in R$?", "answer": "Yes"}
    ]


def test_python_style_with_json_constants_is_still_read() -> None:
    """Single quotes mixed with JSON's null are neither JSON nor Python."""
    response = "[{'question': 'q', 'answer': 'a', 'source': null}]"

    assert parse_question_answer_response(response) == [
        {"question": "q", "answer": "a"}
    ]


def test_json_that_quotes_a_python_dict_is_unchanged() -> None:
    """Valid JSON is never rewritten, even if a value looks like Python."""
    response = (
        """[{"question": "What does {'a': 1} print?", "answer": "It's a dict"}]"""
    )

    assert parse_question_answer_response(response) == [
        {"question": "What does {'a': 1} print?", "answer": "It's a dict"}
    ]


@pytest.mark.parametrize(
    "response",
    [
        '{"question": "q", "answer": "see [foo]"}',
        "{'question': 'q', 'answer': 'see [foo]'}",
    ],
    ids=["json", "python"],
)
def test_single_object_with_brackets_gives_one_pair(response: str) -> None:
    """Brackets in the text don't make a second pair."""
    assert parse_question_answer_response(response) == [
        {"question": "q", "answer": "see [foo]"}
    ]


def test_list_inside_an_object_is_read() -> None:
    """Some models wrap the list in an object."""
    response = '{"questions": [{"question": "q", "answer": "a"}]}'

    assert parse_question_answer_response(response) == [
        {"question": "q", "answer": "a"}
    ]


@pytest.mark.parametrize(
    "response",
    [
        "[{'question': 'A?', 'answer': None}, {'question': 'B?', 'answer': 'b'}]",
        "[{'question': 'A?', 'answer': True}, {'question': 'B?', 'answer': 'b'}]",
        '[{"question": "A?", "answer": null}, {"question": "B?", "answer": "b"}]',
        '{"question": "A?", "answer": null} {"question": "B?", "answer": "b"}',
    ],
)
def test_pair_without_a_text_answer_is_dropped(response: str) -> None:
    """One unusable answer doesn't cost the other pairs."""
    assert parse_question_answer_response(response) == [
        {"question": "B?", "answer": "b"}
    ]


def test_single_object_without_a_text_answer_is_dropped() -> None:
    assert parse_question_answer_response('{"question": "A?", "answer": null}') == []


def test_numeric_answer_becomes_text() -> None:
    response = '[{"question": "How many?", "answer": 42}]'
    assert parse_question_answer_response(response) == [
        {"question": "How many?", "answer": "42"}
    ]


def test_backslashes_are_kept_when_a_string_contains_single_quotes() -> None:
    """Quotes inside a JSON string don't make the response Python style."""
    response = r"""[{"question": "What does config['path'] hold?", "answer": "C:\temp\data"}]"""
    assert parse_question_answer_response(response) == [
        {"question": "What does config['path'] hold?", "answer": r"C:\temp\data"}
    ]


@pytest.mark.parametrize(
    "response",
    [
        '[{"question":"A?","answer":null},{"question":false,"answer":"B"}]',
        '{"question":"A?","answer":null}\n{"question":false,"answer":"B"}',
        '[{"question":"A?","answer":{"question":"nested?","answer":"B"}}]',
        "[{'question': 'A?', 'answer': None}, {'question': False, 'answer': 'B'}]",
    ],
)
def test_rejected_pairs_are_not_reassembled(response: str) -> None:
    assert parse_question_answer_response(response) == []


@pytest.mark.parametrize("prefix", ["[]", '[{"question":"bad","answer":null}]'])
def test_array_does_not_hide_a_separate_valid_pair(prefix: str) -> None:
    response = prefix + '\n{"question":"A?","answer":"B"}'
    assert parse_question_answer_response(response) == [
        {"question": "A?", "answer": "B"}
    ]
