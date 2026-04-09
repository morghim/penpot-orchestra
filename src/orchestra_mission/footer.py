"""Parse orchestra_mission HTML comment footers from assistant text."""

from __future__ import annotations

import json
import re
from typing import Any


class FooterParseError(Exception):
    """Malformed footer payload."""


def _last_footer_span(text: str) -> tuple[int, int] | None:
    marker = "<!-- orchestra_mission:"
    lowered = text.lower()
    idx = lowered.rfind(marker.lower())
    if idx < 0:
        return None
    close = text.find("-->", idx + len(marker))
    if close < 0:
        return None
    return idx, close + 3


def strip_mission_footer(assistant_text: str) -> str:
    """Remove trailing orchestra_mission comment if present."""
    span = _last_footer_span(assistant_text.rstrip())
    if span is None:
        return assistant_text
    start, end = span
    return assistant_text[:start].rstrip()


def parse_mission_footer(assistant_text: str) -> list[dict[str, Any]] | None:
    """
    Extract actions from trailing `<!-- orchestra_mission: {...} -->`.

    Returns None if no footer; raises FooterParseError on malformed JSON.
    """
    text = assistant_text.rstrip()
    span = _last_footer_span(text)
    if span is None:
        return None
    start, end = span
    inner = text[start:end]
    m = re.search(
        r"orchestra_mission:\s*(\{.*\})\s*-->",
        inner,
        re.DOTALL | re.IGNORECASE,
    )
    if not m:
        raise FooterParseError("could not locate JSON in orchestra_mission comment")
    try:
        payload = json.loads(m.group(1))
    except json.JSONDecodeError as exc:
        raise FooterParseError(str(exc)) from exc
    if not isinstance(payload, dict):
        raise FooterParseError("footer root must be an object")
    version = payload.get("version", 1)
    if version != 1:
        raise FooterParseError(f"unsupported version {version!r}")
    actions = payload.get("actions")
    if actions is None:
        return []
    if not isinstance(actions, list):
        raise FooterParseError("actions must be a list")
    out: list[dict[str, Any]] = []
    for item in actions:
        if not isinstance(item, dict):
            raise FooterParseError("each action must be an object")
        out.append(item)
    return out
