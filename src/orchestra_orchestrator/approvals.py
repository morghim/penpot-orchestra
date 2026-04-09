"""Approval queue and policy helpers for risky actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from uuid import uuid4


class ApprovalStatus(StrEnum):
    """Approval item status lifecycle."""

    pending = "pending"
    approved = "approved"
    rejected = "rejected"


class ApprovalMode(StrEnum):
    """Policy tiers for safety gating."""

    strict = "strict"
    balanced = "balanced"
    trusted = "trusted"


@dataclass(slots=True)
class ApprovalItem:
    """A user-visible approval card."""

    id: str
    session_id: str
    agent_id: str
    action_type: str
    tool_name: str
    arguments: dict[str, Any]
    risk_level: str = "medium"
    status: ApprovalStatus = ApprovalStatus.pending
    reason: str = ""

    @staticmethod
    def create(
        *,
        session_id: str,
        agent_id: str,
        action_type: str,
        tool_name: str,
        arguments: dict[str, Any],
        risk_level: str = "medium",
        reason: str = "",
    ) -> ApprovalItem:
        return ApprovalItem(
            id=f"apr_{uuid4().hex[:10]}",
            session_id=session_id,
            agent_id=agent_id,
            action_type=action_type,
            tool_name=tool_name,
            arguments=arguments,
            risk_level=risk_level,
            reason=reason,
        )


@dataclass(slots=True)
class ApprovalQueue:
    """Simple in-memory queue; persistence handled by session store."""

    items: list[ApprovalItem] = field(default_factory=list)

    def create_item(
        self,
        *,
        session_id: str,
        agent_id: str,
        action_type: str,
        tool_name: str,
        arguments: dict[str, Any],
        risk_level: str = "medium",
        reason: str = "",
    ) -> ApprovalItem:
        item = ApprovalItem.create(
            session_id=session_id,
            agent_id=agent_id,
            action_type=action_type,
            tool_name=tool_name,
            arguments=arguments,
            risk_level=risk_level,
            reason=reason,
        )
        self.items.append(item)
        return item

    def resolve(self, approval_id: str, approved: bool) -> ApprovalItem | None:
        for item in self.items:
            if item.id == approval_id and item.status is ApprovalStatus.pending:
                item.status = ApprovalStatus.approved if approved else ApprovalStatus.rejected
                return item
        return None

    def pending(self, session_id: str | None = None) -> list[ApprovalItem]:
        pending_items = [item for item in self.items if item.status is ApprovalStatus.pending]
        if session_id is None:
            return pending_items
        return [item for item in pending_items if item.session_id == session_id]


def requires_approval(
    *,
    mode: ApprovalMode,
    is_write: bool,
    risk_level: str,
) -> bool:
    """Decide if a proposed action needs explicit user confirmation."""
    if not is_write:
        return False
    if mode is ApprovalMode.strict:
        return True
    if mode is ApprovalMode.balanced:
        return risk_level != "low"
    return risk_level == "high"
