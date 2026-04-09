"""Apply machine-readable mission actions (footer JSON or tool args)."""

from __future__ import annotations

from typing import Any

from .models import Mission, MissionStatus, MissionStepStatus, all_steps_terminal


def _find_step(mission: Mission, step_id: str) -> int | None:
    for i, s in enumerate(mission.steps):
        if s.id == step_id:
            return i
    return None


def apply_mission_actions(
    mission: Mission,
    actions: list[dict[str, Any]],
    *,
    require_all_steps_done: bool,
) -> tuple[Mission, list[dict[str, Any]]]:
    """
    Return updated mission and step transition events for tracing.

    Each transition event: {"step_id", "from_status", "to_status"}.
    """
    transitions: list[dict[str, Any]] = []
    m = mission.model_copy(deep=True)

    for raw in actions:
        atype = str(raw.get("type", "")).strip().lower()
        step_id = str(raw.get("step_id", "")).strip()
        reason = str(raw.get("reason", "")).strip()

        if atype == "step_done":
            idx = _find_step(m, step_id)
            if idx is None:
                continue
            prev = m.steps[idx].status.value
            m.steps[idx].status = MissionStepStatus.done
            transitions.append(
                {
                    "step_id": step_id,
                    "from_status": prev,
                    "to_status": MissionStepStatus.done.value,
                },
            )
        elif atype == "step_block":
            idx = _find_step(m, step_id)
            if idx is None:
                continue
            prev = m.steps[idx].status.value
            m.steps[idx].status = MissionStepStatus.blocked
            if reason:
                m.notes = (m.notes + "\n" + reason).strip() if m.notes else reason
            transitions.append(
                {
                    "step_id": step_id,
                    "from_status": prev,
                    "to_status": MissionStepStatus.blocked.value,
                },
            )
            m.status = MissionStatus.blocked
        elif atype == "step_skip":
            idx = _find_step(m, step_id)
            if idx is None:
                continue
            prev = m.steps[idx].status.value
            m.steps[idx].status = MissionStepStatus.skipped
            transitions.append(
                {
                    "step_id": step_id,
                    "from_status": prev,
                    "to_status": MissionStepStatus.skipped.value,
                },
            )
        elif atype == "mission_block":
            m.status = MissionStatus.blocked
            if reason:
                m.notes = (m.notes + "\n" + reason).strip() if m.notes else reason
        elif atype == "mission_complete":
            if require_all_steps_done and m.steps and not all_steps_terminal(m):
                continue
            m.status = MissionStatus.completed
        else:
            continue

        m.touch()

    # Promote first pending to in_progress if active and none in progress
    if (
        m.status == MissionStatus.active
        and m.steps
        and not any(s.status == MissionStepStatus.in_progress for s in m.steps)
    ):
        for s in m.steps:
            if s.status == MissionStepStatus.pending:
                s.status = MissionStepStatus.in_progress
                m.touch()
                break

    return m, transitions


def apply_tool_arguments(
    mission: Mission,
    arguments: dict[str, Any],
    *,
    require_all_steps_done: bool,
) -> tuple[Mission, list[dict[str, Any]]]:
    """Map orchestra_mission_report tool arguments to footer-shaped actions."""
    action = str(arguments.get("action", "")).strip().lower()
    if action in {"", "noop", "none"}:
        return mission, []
    step_id = str(arguments.get("step_id", "")).strip()
    reason = str(arguments.get("reason", "")).strip()
    type_map = {
        "step_done": "step_done",
        "step_block": "step_block",
        "step_skip": "step_skip",
        "mission_complete": "mission_complete",
        "mission_block": "mission_block",
    }
    if action not in type_map:
        return mission, []
    payload: dict[str, Any] = {"type": type_map[action]}
    if step_id:
        payload["step_id"] = step_id
    if reason:
        payload["reason"] = reason
    return apply_mission_actions(
        mission,
        [payload],
        require_all_steps_done=require_all_steps_done,
    )


def sync_mission_from_assistant_footer(
    assistant_text: str,
    mission: Mission | None,
    *,
    require_all_steps_done: bool,
) -> tuple[Mission | None, list[dict[str, Any]], str | None, bool]:
    """
    Parse footer and apply.

    Returns (updated_mission, transitions, parse_error, footer_seen).
    footer_seen is False when no orchestra_mission comment was found.
    """
    from .footer import FooterParseError, parse_mission_footer

    if mission is None:
        return None, [], None, False
    try:
        actions = parse_mission_footer(assistant_text)
    except FooterParseError as exc:
        return mission, [], str(exc), True
    if actions is None:
        return mission, [], None, False
    updated, transitions = apply_mission_actions(
        mission,
        actions,
        require_all_steps_done=require_all_steps_done,
    )
    return updated, transitions, None, True
