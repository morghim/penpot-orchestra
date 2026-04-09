"""Builtin KB learner/validator system prompt expansion."""

from __future__ import annotations

import json
from pathlib import Path

from orchestra_config import load_config_from_dict
from orchestra_config.kb_builtin_prompts import (
    BUILTIN_LEARNER_MARKER,
    BUILTIN_VALIDATOR_MARKER,
    PENPOT_KB_LEARNER_SYSTEM,
    PENPOT_KB_VALIDATOR_SYSTEM,
)


def test_expands_builtin_learner_marker() -> None:
    raw = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "agents": [
            {
                "id": "director",
                "description": "d",
                "system_prompt": BUILTIN_LEARNER_MARKER,
                "allowed_tools": [],
            },
        ],
        "director_agent_id": "director",
    }
    cfg = load_config_from_dict(raw)
    assert cfg.agents[0].system_prompt == PENPOT_KB_LEARNER_SYSTEM


def test_expands_builtin_validator_marker() -> None:
    raw = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "agents": [
            {
                "id": "director",
                "description": "d",
                "system_prompt": BUILTIN_VALIDATOR_MARKER,
                "allowed_tools": [],
            },
        ],
        "director_agent_id": "director",
    }
    cfg = load_config_from_dict(raw)
    assert cfg.agents[0].system_prompt == PENPOT_KB_VALIDATOR_SYSTEM


def test_config_example_expands_kb_agents() -> None:
    path = Path(__file__).resolve().parents[1] / "config.example.json"
    cfg = load_config_from_dict(json.loads(path.read_text(encoding="utf-8")))
    by_id = {a.id: a for a in cfg.agents}
    assert "PenpotKbLearner" in by_id["penpot-kb-learner"].system_prompt
    assert "PenpotKbValidator" in by_id["penpot-kb-validator"].system_prompt
