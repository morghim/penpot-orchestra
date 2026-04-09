"""Serialize missions to/from AgentState.metadata."""

from __future__ import annotations

from typing import Any

from .models import Mission

MISSION_METADATA_KEY = "mission"
MISSION_AUTO_MAX_KEY = "mission_auto_max"


def load_mission_from_metadata(metadata: dict[str, Any]) -> Mission | None:
    raw = metadata.get(MISSION_METADATA_KEY)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        return None
    try:
        return Mission.model_validate(raw)
    except Exception:
        return None


def dump_mission_to_metadata(metadata: dict[str, Any], mission: Mission | None) -> None:
    if mission is None:
        metadata.pop(MISSION_METADATA_KEY, None)
        return
    metadata[MISSION_METADATA_KEY] = mission.model_dump(mode="json")


def get_mission_auto_max_override(metadata: dict[str, Any]) -> int | None:
    v = metadata.get(MISSION_AUTO_MAX_KEY)
    if v is None:
        return None
    try:
        n = int(v)
    except (TypeError, ValueError):
        return None
    return n if n >= 0 else None


def set_mission_auto_max_override(metadata: dict[str, Any], value: int | None) -> None:
    if value is None or value <= 0:
        metadata.pop(MISSION_AUTO_MAX_KEY, None)
    else:
        metadata[MISSION_AUTO_MAX_KEY] = value
