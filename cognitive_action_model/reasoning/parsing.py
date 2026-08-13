"""Recovering JSON from model output.

Vision-language models truncate mid-object when they hit a token cap, wrap answers in
markdown fences, and occasionally add a sentence of prose. All three are recoverable:
the prefix is usually valid and only the tail is damaged, so closing the open strings
and brackets yields a parsable object rather than discarding a whole generation.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def trim_trailing(text: str) -> str:
    """Drop a dangling partial token at the end of truncated output."""
    for cut in (text.rfind("},"), text.rfind("],"), text.rfind('",')):
        if cut > 0:
            return text[: cut + 1]
    return text


def balance_brackets(text: str) -> str:
    """Close unterminated strings and brackets so a truncated object still parses."""
    if not text:
        return text
    in_string = False
    escaped = False
    stack: list[str] = []
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]" and stack:
            stack.pop()

    repaired = text + ('"' if in_string else "")
    repaired = repaired.rstrip().rstrip(",")
    for opener in reversed(stack):
        repaired += "}" if opener == "{" else "]"
    return repaired


def balanced_prefix(text: str) -> str:
    """The first complete JSON object, ignoring whatever follows it.

    Models often add a closing sentence after the JSON; cutting at the matching brace
    recovers the object instead of discarding the whole reply.
    """
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
            if depth == 0:
                return text[: index + 1]
    return text


def extract_json(text: str | None) -> dict[str, Any] | None:
    """Pull a JSON object out of model output, repairing common damage."""
    if not text:
        return None
    candidate = text.strip()

    fenced = _FENCE.search(candidate)
    if fenced:
        candidate = fenced.group(1).strip()

    start = candidate.find("{")
    if start == -1:
        return None
    candidate = candidate[start:]

    attempts = (
        candidate,
        balanced_prefix(candidate),
        balance_brackets(candidate),
        balance_brackets(trim_trailing(candidate)),
    )
    for attempt in attempts:
        if not attempt:
            continue
        try:
            parsed = json.loads(attempt)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None
