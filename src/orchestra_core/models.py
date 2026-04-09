"""Domain models used by the orchestration runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class MessageRole(StrEnum):
    """Standard message roles."""

    system = "system"
    user = "user"
    assistant = "assistant"
    tool = "tool"


@dataclass(slots=True)
class Message:
    """A message in the conversation timeline."""

    role: MessageRole
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class HandoffDecision:
    """Decision produced by a routing policy."""

    target_agent_id: str
    reason: str


@dataclass(slots=True)
class AgentState:
    """State for one active orchestration run."""

    active_agent_id: str
    messages: list[Message] = field(default_factory=list)
    delegation_depth: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AuditEvent:
    """Trace event for runtime observability."""

    event: str
    payload: dict[str, Any] = field(default_factory=dict)
