"""Policy checks that constrain orchestration behavior."""

from __future__ import annotations

PENPOT_MUTATION_PREFIXES = ("create_", "update_", "delete_", "draw_", "set_", "move_", "group_")
DOC_QUERY_KEYWORDS = ("style", "token", "guideline", "penpot", "palette", "typography")


def is_penpot_mutation_tool(tool_id: str) -> bool:
    """Return true when a tool indicates mutating Penpot state."""
    normalized = tool_id.strip().lower()
    return normalized.startswith(PENPOT_MUTATION_PREFIXES)


def enforce_penpot_mcp_path(tool_id: str, source: str) -> None:
    """Ensure Penpot mutations are only issued via MCP entry points."""
    if is_penpot_mutation_tool(tool_id) and source != "penpot-mcp":
        raise ValueError("Penpot mutation tools must be executed through penpot-mcp")


def requires_rag_query(user_text: str) -> bool:
    """Heuristic gate for mandatory RAG queries."""
    lowered = user_text.lower()
    return any(keyword in lowered for keyword in DOC_QUERY_KEYWORDS)
