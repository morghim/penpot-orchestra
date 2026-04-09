"""Human-readable formatting for orchestration trace / live events (CLI)."""

from __future__ import annotations

from orchestra_events import EventType


def format_live_event_line(event: dict[str, object], *, compact: bool = False) -> str:
    """Format one trace event for terminal output (compact matches chat --listen)."""
    event_type = str(event.get("event_type", "event"))
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return f"[dim]⋯[/] {event_type}" if compact else f"[live] {event_type}"
    name = str(payload.get("event", ""))
    actor = str(event.get("actor_id", "agent"))
    if compact:
        dot = "[dim]·[/]"
        if name == "agent_started":
            return f"[dim]{actor}[/] {dot} [italic]working…[/]"
        if name == "planner_ready":
            n = payload.get("planned_count", 0)
            return f"[dim]{actor}[/] {dot} planned [cyan]{n}[/] step(s)"
        if name == "tool_planned":
            return f"[dim]{actor}[/] {dot} plan [yellow]{payload.get('tool', '?')}[/]"
        if name == "tool_called_mcp":
            return f"[dim]{actor}[/] {dot} MCP [green]{payload.get('tool', '?')}[/]"
        if name == "tool_called_rag":
            return f"[dim]{actor}[/] {dot} RAG [magenta]{payload.get('namespace', '?')}[/]"
        if name == "tool_called_kb_write":
            return (
                f"[dim]{actor}[/] {dot} KB write "
                f"[cyan]{payload.get('chunks_written', 0)}[/] chunk(s)"
            )
        if name == "send_query_to_agent_started":
            return (
                f"[dim]{actor}[/] {dot} delegate → "
                f"[cyan]{payload.get('target_agent_id', '?')}[/]"
            )
        if name == "send_query_to_agent_completed":
            return f"[dim]{actor}[/] {dot} delegate done"
        if name == "external_agent_started":
            return f"[dim]{actor}[/] {dot} [yellow]CLI[/] running…"
        if name == "external_agent_stream":
            return ""
        if name == "external_agent_completed":
            return f"[dim]{actor}[/] {dot} [green]CLI[/] done"
        if name == "external_agent_failed":
            return f"[dim]{actor}[/] {dot} [red]CLI[/] failed → deterministic"
        if name == "assistant_delta":
            return f"[dim]{actor}[/] {dot} drafting reply…"
        if name == "final_response":
            return f"[dim]{actor}[/] {dot} [green]done[/]"
        if name in {"tool_skipped_unavailable", "tool_skipped_not_allowed"}:
            return f"[dim]{actor}[/] {dot} skip [dim]{payload.get('tool', '?')}[/]"
        et_c = str(event.get("event_type", ""))
        if et_c == EventType.mission_updated.value:
            return f"[dim]{actor}[/] {dot} [bold]mission[/] updated"
        if et_c == EventType.mission_step_transition.value:
            sid = str(payload.get("step_id", "?"))
            return f"[dim]{actor}[/] {dot} mission step [cyan]{sid}[/]"
        if et_c == EventType.mission_auto_iteration.value:
            return f"[dim]{actor}[/] {dot} mission auto [yellow]{name}[/]"
        return f"[dim]{actor}[/] {dot} {name or event_type}"
    if name == "agent_started":
        return f"{actor}> thinking..."
    if name == "planner_ready":
        return f"{actor}> planned {payload.get('planned_count', 0)} tool call(s)"
    if name == "tool_planned":
        return f"{actor}> planning tool: {payload.get('tool', '?')}"
    if name == "tool_called_mcp":
        return f"{actor}> called MCP tool: {payload.get('tool', '?')}"
    if name == "tool_called_rag":
        return f"{actor}> searched {payload.get('namespace', '?')}"
    if name == "tool_called_kb_write":
        return f"{actor}> wrote {payload.get('chunks_written', 0)} KB chunk(s)"
    if name == "tool_skipped_unavailable":
        return f"{actor}> skipped unavailable tool: {payload.get('tool', '?')}"
    if name == "tool_skipped_not_allowed":
        return f"{actor}> skipped disallowed tool: {payload.get('tool', '?')}"
    if name == "assistant_delta":
        return f"{actor}> drafting final response..."
    if name == "final_response":
        return f"{actor}> done"
    et = str(event.get("event_type", ""))
    if et == EventType.mission_updated.value:
        return f"{actor}> mission updated"
    if et == EventType.mission_step_transition.value:
        return f"{actor}> mission step {payload.get('step_id', '?')}"
    if et == EventType.mission_auto_iteration.value:
        return f"{actor}> mission auto: {name or payload.get('event', '')}"
    if name == "external_agent_started":
        return f"{actor}> external CLI starting…"
    if name == "external_agent_stream":
        chunk = str(payload.get("chunk", ""))[:160]
        return f"{actor}> …{chunk}"
    if name == "external_agent_completed":
        return f"{actor}> external CLI completed"
    if name == "external_agent_failed":
        return f"{actor}> external CLI failed (fallback)"
    return f"[live] {event_type}:{name or 'event'}"
