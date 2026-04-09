"""Versioned event envelopes shared across runtimes."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

EVENT_PROTOCOL_VERSION = "1.0.0"


class EventType(StrEnum):
    """Core event categories for orchestration and UI streams."""

    user_message = "user.message"
    orchestrator_route_selected = "orchestrator.route.selected"
    agent_stream_delta = "agent.stream.delta"
    agent_handoff_requested = "agent.handoff.requested"
    tool_penpot_call_requested = "tool.penpot.call.requested"
    tool_penpot_call_completed = "tool.penpot.call.completed"
    approval_required = "approval.required"
    approval_resolved = "approval.resolved"
    session_snapshot_saved = "session.snapshot.saved"
    mission_updated = "mission.updated"
    mission_step_transition = "mission.step.transition"
    mission_auto_iteration = "mission.auto.iteration"


def now_utc_iso() -> str:
    """Return an ISO8601 timestamp suitable for persisted events."""
    return datetime.now(tz=UTC).isoformat()


@dataclass(slots=True)
class EventEnvelope:
    """Canonical event envelope used in traces and streams."""

    event_type: EventType
    session_id: str
    turn_id: str
    actor_id: str
    payload: dict[str, Any] = field(default_factory=dict)
    causation_id: str | None = None
    correlation_id: str | None = None
    event_id: str = field(default_factory=lambda: f"evt_{uuid4().hex[:12]}")
    timestamp: str = field(default_factory=now_utc_iso)
    protocol_version: str = EVENT_PROTOCOL_VERSION

    def as_dict(self) -> dict[str, Any]:
        """Serialize envelope for rich/jsonl output."""
        return {
            "protocol_version": self.protocol_version,
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "actor_id": self.actor_id,
            "timestamp": self.timestamp,
            "causation_id": self.causation_id,
            "correlation_id": self.correlation_id,
            "payload": self.payload,
        }


def make_event(
    *,
    event_type: EventType,
    session_id: str,
    turn_id: str,
    actor_id: str,
    payload: dict[str, Any] | None = None,
    causation_id: str | None = None,
    correlation_id: str | None = None,
) -> dict[str, Any]:
    """Build an envelope and return a plain dict."""
    envelope = EventEnvelope(
        event_type=event_type,
        session_id=session_id,
        turn_id=turn_id,
        actor_id=actor_id,
        payload=payload or {},
        causation_id=causation_id,
        correlation_id=correlation_id,
    )
    return envelope.as_dict()
