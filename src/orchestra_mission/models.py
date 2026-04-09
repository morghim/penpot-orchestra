"""Mission domain models (Pydantic)."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class MissionStatus(StrEnum):
    draft = "draft"
    active = "active"
    completed = "completed"
    cancelled = "cancelled"
    blocked = "blocked"


class MissionStepStatus(StrEnum):
    pending = "pending"
    in_progress = "in_progress"
    done = "done"
    blocked = "blocked"
    skipped = "skipped"


class MissionStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = ""
    status: MissionStepStatus = MissionStepStatus.pending
    owner_agent_hint: str = ""
    acceptance_criteria: list[str] = Field(default_factory=list)


class Mission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: f"mis_{uuid4().hex[:12]}")
    title: str = Field(min_length=1)
    objective: str = ""
    status: MissionStatus = MissionStatus.draft
    steps: list[MissionStep] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(tz=UTC).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(tz=UTC).isoformat())
    notes: str = ""
    mission_schema_version: int = 1

    def touch(self) -> None:
        self.updated_at = datetime.now(tz=UTC).isoformat()


def mission_step_summary_hash(mission: Mission) -> str:
    """Short stable-ish fingerprint for trace payloads."""
    parts = [mission.id, mission.status.value, str(len(mission.steps))]
    for s in mission.steps:
        parts.append(f"{s.id}:{s.status.value}")
    raw = "|".join(parts)
    return raw[:128]


def all_steps_terminal(mission: Mission) -> bool:
    """True when every step is done or skipped (blocked/pending/in_progress => False)."""
    if not mission.steps:
        return True
    return all(
        s.status in (MissionStepStatus.done, MissionStepStatus.skipped) for s in mission.steps
    )
