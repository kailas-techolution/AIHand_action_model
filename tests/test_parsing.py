"""Models fence, ramble and truncate. All three must be recoverable."""

from __future__ import annotations

from cognitive_action_model.reasoning.parsing import balance_brackets, extract_json


def test_plain_object():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_fenced_json():
    assert extract_json('here it is\n```json\n{"a": 1}\n```') == {"a": 1}


def test_trailing_prose_is_ignored():
    assert extract_json('{"a": [1, 2]} and that is the plan') == {"a": [1, 2]}


def test_truncated_output_is_repaired():
    """The prefix is valid; only the tail is damaged."""
    parsed = extract_json('{"actions": [{"step": 1, "actor": "prim')
    assert parsed is not None
    assert parsed["actions"][0]["step"] == 1


def test_truncation_inside_a_nested_object():
    parsed = extract_json('{"a": {"b": {"c": [1, 2, 3')
    assert parsed == {"a": {"b": {"c": [1, 2, 3]}}}


def test_balance_closes_open_structures():
    assert balance_brackets('{"a": [1,') == '{"a": [1]}'


def test_nonsense_returns_none():
    assert extract_json("no json at all") is None
    assert extract_json("") is None
    assert extract_json(None) is None
