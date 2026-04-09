"""Penpot-first shared context graph and patching helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class PenpotEntityKind(StrEnum):
    """Canonical entity kinds shared between agents."""

    project = "project"
    page = "page"
    component = "component"
    instance = "instance"
    style_token = "style_token"
    layout_node = "layout_node"


@dataclass(slots=True)
class PenpotEntity:
    """Normalized Penpot object representation used in context sharing."""

    id: str
    kind: PenpotEntityKind
    name: str
    parent_id: str | None = None
    children_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class PenpotContextPatch:
    """Delta applied to the Penpot context graph after tool execution."""

    upserts: list[PenpotEntity] = field(default_factory=list)
    removed_ids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class PenpotContextGraph:
    """In-memory graph for project/page/component scope during a session."""

    entities: dict[str, PenpotEntity] = field(default_factory=dict)

    def apply_patch(self, patch: PenpotContextPatch) -> None:
        """Apply upsert/delete deltas atomically."""
        for entity in patch.upserts:
            self.entities[entity.id] = entity
        for entity_id in patch.removed_ids:
            self.entities.pop(entity_id, None)

    def summary(self) -> dict[str, object]:
        """Return compact metadata for traces and session serialization."""
        by_kind: dict[str, int] = {}
        for entity in self.entities.values():
            by_kind[entity.kind.value] = by_kind.get(entity.kind.value, 0) + 1
        return {
            "total_entities": len(self.entities),
            "entities_by_kind": by_kind,
        }


def build_patch_from_penpot_tool(
    tool_name: str,
    payload: dict[str, Any],
) -> PenpotContextPatch:
    """Derive context patches from common Penpot read operations."""
    normalized = tool_name.strip().replace("-", "_").lower()
    patch = PenpotContextPatch()
    content = payload.get("content")
    if not isinstance(content, list):
        return patch
    text_values = [
        item.get("text", "")
        for item in content
        if isinstance(item, dict) and isinstance(item.get("text"), str)
    ]
    if not text_values:
        return patch
    preview = " ".join(text_values)[:120]
    if normalized == "get_current_page":
        patch.upserts.append(
            PenpotEntity(
                id="current-page",
                kind=PenpotEntityKind.page,
                name="Current Page",
                metadata={"preview": preview},
                provenance={"source_tool": tool_name},
            )
        )
    if normalized == "get_selected_shapes":
        patch.upserts.append(
            PenpotEntity(
                id="selected-shapes",
                kind=PenpotEntityKind.layout_node,
                name="Selected Shapes",
                metadata={"preview": preview},
                provenance={"source_tool": tool_name},
            )
        )
    return patch
