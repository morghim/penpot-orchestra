"""Mission state: goals, checklist, machine/human advancement."""

from __future__ import annotations

from .actions import (
    apply_mission_actions,
    apply_tool_arguments,
    sync_mission_from_assistant_footer,
)
from .controller import (
    block_mission,
    cancel_mission,
    complete_mission,
    inject_mission_prefix,
    mission_blocking_reason,
    mission_is_active,
    set_step_status,
    start_mission,
    templates_from_pairs,
)
from .footer import FooterParseError, parse_mission_footer, strip_mission_footer
from .metadata import (
    MISSION_AUTO_MAX_KEY,
    MISSION_METADATA_KEY,
    dump_mission_to_metadata,
    get_mission_auto_max_override,
    load_mission_from_metadata,
    set_mission_auto_max_override,
)
from .models import (
    Mission,
    MissionStatus,
    MissionStep,
    MissionStepStatus,
    mission_step_summary_hash,
)

__all__ = [
    "MISSION_AUTO_MAX_KEY",
    "MISSION_METADATA_KEY",
    "FooterParseError",
    "Mission",
    "MissionStatus",
    "MissionStep",
    "MissionStepStatus",
    "apply_mission_actions",
    "apply_tool_arguments",
    "block_mission",
    "cancel_mission",
    "complete_mission",
    "dump_mission_to_metadata",
    "get_mission_auto_max_override",
    "inject_mission_prefix",
    "load_mission_from_metadata",
    "mission_blocking_reason",
    "mission_is_active",
    "mission_step_summary_hash",
    "parse_mission_footer",
    "set_mission_auto_max_override",
    "set_step_status",
    "start_mission",
    "strip_mission_footer",
    "sync_mission_from_assistant_footer",
    "templates_from_pairs",
]
