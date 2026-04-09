"""Handoff contract and conflict resolution policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class AgentRole(StrEnum):
    """Supported orchestration roles."""

    director = "director"
    planner = "planner"
    implementer = "implementer"
    reviewer = "reviewer"
    general = "general"


@dataclass(slots=True)
class HandoffPacket:
    """Standard handoff payload shared between agents."""

    task_brief: str
    artifacts_read: list[str] = field(default_factory=list)
    proposed_actions: list[str] = field(default_factory=list)
    confidence: float = 0.5
    blocking_questions: list[str] = field(default_factory=list)


@dataclass(slots=True)
class AgentOutput:
    """Intermediate output used by conflict resolution."""

    agent_id: str
    role: AgentRole
    response: str
    confidence: float = 0.5


def resolve_conflict(outputs: list[AgentOutput]) -> AgentOutput | None:
    """Pick winner following reviewer-first safety policy."""
    if not outputs:
        return None
    reviewers = [item for item in outputs if item.role is AgentRole.reviewer]
    if reviewers:
        return max(reviewers, key=lambda item: item.confidence)
    implementers = [item for item in outputs if item.role is AgentRole.implementer]
    if implementers:
        return max(implementers, key=lambda item: item.confidence)
    return max(outputs, key=lambda item: item.confidence)
