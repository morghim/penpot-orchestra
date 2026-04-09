from __future__ import annotations

from orchestra_orchestrator import (
    AgentOutput,
    AgentRole,
    ApprovalMode,
    ApprovalQueue,
    build_patch_from_penpot_tool,
    requires_approval,
    resolve_conflict,
)


def test_penpot_context_patch_from_tool_payload() -> None:
    patch = build_patch_from_penpot_tool(
        "get-current-page",
        {"content": [{"type": "text", "text": "called:get-current-page"}]},
    )
    assert len(patch.upserts) == 1
    assert patch.upserts[0].kind.value == "page"


def test_approval_queue_create_and_resolve() -> None:
    queue = ApprovalQueue()
    item = queue.create_item(
        session_id="s1",
        agent_id="implementer",
        action_type="penpot_tool_call",
        tool_name="update-shape",
        arguments={"id": "shape-1"},
    )
    assert queue.pending(session_id="s1")[0].id == item.id
    resolved = queue.resolve(item.id, approved=True)
    assert resolved is not None
    assert resolved.status.value == "approved"


def test_requires_approval_policy_modes() -> None:
    assert requires_approval(mode=ApprovalMode.strict, is_write=True, risk_level="low")
    assert requires_approval(mode=ApprovalMode.balanced, is_write=True, risk_level="medium")
    assert not requires_approval(mode=ApprovalMode.trusted, is_write=True, risk_level="low")


def test_conflict_resolution_prefers_reviewer() -> None:
    outputs = [
        AgentOutput(
            agent_id="impl",
            role=AgentRole.implementer,
            response="done",
            confidence=0.9,
        ),
        AgentOutput(
            agent_id="rev",
            role=AgentRole.reviewer,
            response="needs fixes",
            confidence=0.6,
        ),
    ]
    selected = resolve_conflict(outputs)
    assert selected is not None
    assert selected.agent_id == "rev"
