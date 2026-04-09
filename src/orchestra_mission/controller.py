"""High-level mission lifecycle helpers."""

from __future__ import annotations

from typing import Any

from orchestra_config import MissionConfig, MissionStepTemplate

from .metadata import dump_mission_to_metadata, load_mission_from_metadata
from .models import Mission, MissionStatus, MissionStep, MissionStepStatus


def ensure_default_steps(cfg: MissionConfig) -> list[MissionStep]:
    steps: list[MissionStep] = []
    for t in cfg.default_step_templates:
        steps.append(
            MissionStep(
                id=t.id,
                title=t.title,
                description=t.description,
                status=MissionStepStatus.pending,
                owner_agent_hint=t.owner_agent_hint,
            )
        )
    return steps


def start_mission(
    metadata: dict[str, Any],
    *,
    title: str,
    objective: str = "",
    steps: list[MissionStep] | None = None,
    cfg: MissionConfig,
) -> Mission:
    seed = list(steps) if steps is not None else ensure_default_steps(cfg)
    mission = Mission(
        title=title.strip() or "Untitled mission",
        objective=objective.strip(),
        status=MissionStatus.active,
        steps=seed,
    )
    if mission.steps:
        mission.steps[0].status = MissionStepStatus.in_progress
    dump_mission_to_metadata(metadata, mission)
    return mission


def cancel_mission(metadata: dict[str, Any]) -> Mission | None:
    m = load_mission_from_metadata(metadata)
    if m is None:
        return None
    m.status = MissionStatus.cancelled
    m.touch()
    dump_mission_to_metadata(metadata, m)
    return m


def complete_mission(metadata: dict[str, Any]) -> Mission | None:
    m = load_mission_from_metadata(metadata)
    if m is None:
        return None
    m.status = MissionStatus.completed
    m.touch()
    dump_mission_to_metadata(metadata, m)
    return m


def block_mission(metadata: dict[str, Any], reason: str = "") -> Mission | None:
    m = load_mission_from_metadata(metadata)
    if m is None:
        return None
    m.status = MissionStatus.blocked
    if reason.strip():
        m.notes = (m.notes + "\n" + reason.strip()).strip() if m.notes else reason.strip()
    m.touch()
    dump_mission_to_metadata(metadata, m)
    return m


def set_step_status(
    metadata: dict[str, Any],
    step_id: str,
    new_status: MissionStepStatus,
    *,
    reason: str = "",
) -> Mission | None:
    m = load_mission_from_metadata(metadata)
    if m is None:
        return None
    for s in m.steps:
        if s.id == step_id:
            s.status = new_status
            if reason.strip() and new_status is MissionStepStatus.blocked:
                s.description = (s.description + "\n" + reason.strip()).strip()
            break
    else:
        return None
    if new_status is MissionStepStatus.blocked:
        m.status = MissionStatus.blocked
    m.touch()
    dump_mission_to_metadata(metadata, m)
    return m


def mission_is_active(mission: Mission | None) -> bool:
    return mission is not None and mission.status == MissionStatus.active


def mission_blocking_reason(*, pending_approval_count: int) -> str | None:
    if pending_approval_count > 0:
        return (
            f"{pending_approval_count} approval(s) pending; "
            "resolve before continuing the mission."
        )
    return None


def inject_mission_prefix(
    query: str,
    mission: Mission | None,
    *,
    max_incomplete_steps_shown: int = 3,
) -> str:
    if mission is None or mission.status not in (MissionStatus.active, MissionStatus.draft):
        return query
    incomplete = [
        s
        for s in mission.steps
        if s.status
        in (MissionStepStatus.pending, MissionStepStatus.in_progress, MissionStepStatus.blocked)
    ]
    done_count = sum(1 for s in mission.steps if s.status == MissionStepStatus.done)
    total = len(mission.steps)
    lines = [
        f"[MISSION {mission.status.value} id={mission.id} progress={done_count}/{total}]",
        f"Title: {mission.title}",
    ]
    if mission.objective:
        lines.append(f"Objective: {mission.objective}")
    if incomplete:
        lines.append("Next / open steps:")
        for s in incomplete[:max_incomplete_steps_shown]:
            lines.append(f"  - [{s.id}] {s.title} ({s.status.value})")
        if len(incomplete) > max_incomplete_steps_shown:
            lines.append(f"  … and {len(incomplete) - max_incomplete_steps_shown} more")
    lines.append("User request:")
    lines.append(query.strip())
    return "\n".join(lines)


def templates_from_pairs(pairs: list[tuple[str, str]]) -> list[MissionStepTemplate]:
    return [
        MissionStepTemplate(id=a, title=b, description="", owner_agent_hint="") for a, b in pairs
    ]
