"""Concrete agent executors and deterministic tool loop."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from orchestra_config import AgentConfig
from orchestra_events import EventType, make_event
from orchestra_mcp import PenpotMcpClient
from orchestra_orchestrator import ApprovalMode, requires_approval
from orchestra_rag import HybridRetriever
from orchestra_rag.kb_write import append_chunks_to_kb_file

from .models import AgentState
from .policy import (
    enforce_penpot_mcp_path,
    is_penpot_mutation_tool,
    requires_rag_query,
)
from .runtime import AgentRuntime


def _normalize_tool(value: str) -> str:
    return value.strip().replace("-", "_").lower()


def _parse_kb_save_query(query: str, default_namespace: str) -> dict[str, object] | None:
    """If the user prefixes a save-to-KB phrase, return project_kb_record arguments."""
    stripped = query.strip()
    lowered = stripped.lower()
    for prefix in _KB_SAVE_PREFIXES:
        if lowered.startswith(prefix):
            body = stripped[len(prefix) :].strip()
            if not body:
                return None
            return {
                "namespace": default_namespace,
                "source": "captured",
                "chunks": [
                    {
                        "text": body,
                        "metadata": {"title": "captured note"},
                    }
                ],
                "reason": "user_kb_save_intent",
            }
    return None


RAG_TOOLS = {
    "penpot_kb_search",
    "design_styles_search",
    "project_context_search",
}

KB_WRITE_TOOLS = frozenset({"project_kb_record"})

_KB_SAVE_PREFIXES = (
    "save to knowledge base:",
    "remember in knowledge base:",
    "record to kb:",
)

REMOTE_PENPOT_READ_TOOLS = {
    "high_level_overview",
    "penpot_api_info",
    "execute_code",
}

LEGACY_PENPOT_READ_ALIASES = {
    "get_current_page",
    "get_selected_shapes",
    "get_device_size_presets",
}

DELEGATION_TOOLS = frozenset({"send_query_to_agent", "pass_conversation_to_agent"})

MISSION_TOOLS = frozenset({"orchestra_mission_report"})

_MISSION_INLINE = re.compile(
    r"(?im)^\s*MISSION_REPORT\s+"
    r"(step_done|step_block|step_skip|mission_complete|mission_block)"
    r'(?:\s+(\S+))?'
    r'(?:\s+reason=(.+))?',
)

# Keyword hints → target agent id when that id exists in config (first match wins).
_DELEGATION_ROUTING_HINTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("design system", "design-styles", "style catalog", "token set", "ds tokens"), "designer"),
    (("wireframe plan", "screen plan", "page plan", "plan views", "planner"), "planner"),
    (("component library", "create component", "components board"), "component-builder"),
    (("build the view", "draw the", "layout the frame", "drawer"), "drawer"),
    (("change the shape", "modify existing", "edit shape", "modifier"), "modifier"),
    (("prototype", "interaction flow", "user flow", "navigate to"), "prototyper"),
    (("generate icon", "illustration", "image url", "illustrator"), "illustrator"),
    (("web project", "landing page", "dashboard shell"), "web-projects-director"),
)

_MAX_HANDOFF_DEPTH = 3


@dataclass(slots=True)
class DeterministicAgentExecutor:
    """Rule-based executor that calls MCP and RAG tools deterministically."""

    agent: AgentConfig
    penpot_client: PenpotMcpClient
    retriever: HybridRetriever
    write_mode: str = "read_only"
    max_tool_calls: int = 6
    last_trace: list[dict[str, object]] = field(default_factory=list)
    trace_listener: Callable[[dict[str, object]], None] | None = None
    approval_mode: ApprovalMode = ApprovalMode.strict
    approval_requester: (
        Callable[[str, str, dict[str, object], str], tuple[bool, str | None]] | None
    ) = None
    runtime: AgentRuntime | None = field(default=None, repr=False)

    def run(self, query: str, state: AgentState) -> str:
        self.last_trace = []
        session_id = str(state.metadata.get("session_id", "session-unknown"))
        turn_id = str(state.metadata.get("turn_id", "turn-unknown"))

        def emit(
            *,
            event_type: EventType,
            name: str,
            payload: dict[str, object] | None = None,
        ) -> None:
            envelope = make_event(
                event_type=event_type,
                session_id=session_id,
                turn_id=turn_id,
                actor_id=self.agent.id,
                payload={"event": name, **(payload or {})},
            )
            event = dict(envelope)
            self.last_trace.append(event)
            if self.trace_listener is not None:
                self.trace_listener(event)

        tool_results: list[str] = []
        emit(
            event_type=EventType.agent_stream_delta,
            name="agent_started",
            payload={"agent_id": self.agent.id, "query": query},
        )
        available_by_normalized = self._discover_mcp_tools()
        available = set(available_by_normalized.keys())
        planned = self._plan_tools(query, available, state)
        emit(
            event_type=EventType.orchestrator_route_selected,
            name="planner_ready",
            payload={
                "available_tool_count": len(available),
                "planned_count": len(planned),
            },
        )
        for planned_tool, planned_args in planned[: self.max_tool_calls]:
            emit(
                event_type=EventType.agent_stream_delta,
                name="tool_planned",
                payload={"tool": planned_tool, "arguments": planned_args},
            )
        for tool_name, arguments in planned[: self.max_tool_calls]:
            normalized = _normalize_tool(tool_name)
            if not self._is_tool_allowed(normalized, state):
                emit(
                    event_type=EventType.agent_stream_delta,
                    name="tool_skipped_not_allowed",
                    payload={"tool": tool_name},
                )
                continue
            if normalized in MISSION_TOOLS:
                if not self._mission_tool_eligible(state):
                    emit(
                        event_type=EventType.agent_stream_delta,
                        name="tool_skipped_not_allowed",
                        payload={"tool": tool_name, "reason": "mission_inactive"},
                    )
                    continue
                cfg = self.runtime.config.mission if self.runtime is not None else None
                if cfg is None:
                    tool_results.append("orchestra_mission_report: no runtime config")
                    continue
                from orchestra_mission import (
                    apply_tool_arguments,
                    dump_mission_to_metadata,
                    load_mission_from_metadata,
                    mission_step_summary_hash,
                )

                mission = load_mission_from_metadata(state.metadata)
                if mission is None:
                    tool_results.append("orchestra_mission_report: no mission in session")
                    continue
                updated, transitions = apply_tool_arguments(
                    mission,
                    arguments,
                    require_all_steps_done=cfg.require_all_steps_done,
                )
                dump_mission_to_metadata(state.metadata, updated)
                tool_results.append(f"orchestra_mission_report: {arguments}")
                emit(
                    event_type=EventType.mission_updated,
                    name="mission_tool_applied",
                    payload={
                        "mission_id": updated.id,
                        "status": updated.status.value,
                        "summary": mission_step_summary_hash(updated),
                    },
                )
                for tr in transitions:
                    emit(
                        event_type=EventType.mission_step_transition,
                        name="mission_step_transition",
                        payload=dict(tr),
                    )
                continue
            if normalized in DELEGATION_TOOLS:
                rt = self.runtime
                if rt is None:
                    tool_results.append(f"{normalized}: runtime not wired (internal error)")
                    emit(
                        event_type=EventType.agent_stream_delta,
                        name="delegation_skipped",
                        payload={"tool": normalized, "reason": "no_runtime"},
                    )
                    continue
                if normalized == "send_query_to_agent":
                    target_id = str(arguments.get("agent_id", "")).strip()
                    subq = str(arguments.get("query", query)).strip()
                    if not target_id:
                        tool_results.append("send_query_to_agent: missing agent_id")
                        continue
                    emit(
                        event_type=EventType.agent_stream_delta,
                        name="send_query_to_agent_started",
                        payload={"target_agent_id": target_id, "query": subq[:500]},
                    )
                    try:
                        out = rt.send_query_to_agent(target_id, subq, state)
                        tool_results.append(f"send_query_to_agent({target_id}): {out}")
                        emit(
                            event_type=EventType.agent_stream_delta,
                            name="send_query_to_agent_completed",
                            payload={"target_agent_id": target_id},
                        )
                    except RecursionError as exc:
                        tool_results.append(f"send_query_to_agent: {exc}")
                        emit(
                            event_type=EventType.agent_stream_delta,
                            name="send_query_to_agent_failed",
                            payload={"target_agent_id": target_id, "error": str(exc)},
                        )
                    except KeyError:
                        tool_results.append(
                            f"send_query_to_agent: unknown agent '{target_id}'"
                        )
                        emit(
                            event_type=EventType.agent_stream_delta,
                            name="send_query_to_agent_failed",
                            payload={"target_agent_id": target_id, "error": "unknown_agent"},
                        )
                    continue
                if normalized == "pass_conversation_to_agent":
                    target_id = str(arguments.get("agent_id", "")).strip()
                    follow = str(arguments.get("follow_query", query)).strip()
                    if not target_id:
                        tool_results.append("pass_conversation_to_agent: missing agent_id")
                        continue
                    depth = int(state.metadata.get("handoff_depth", 0))
                    if depth >= _MAX_HANDOFF_DEPTH:
                        tool_results.append("pass_conversation_to_agent: handoff depth exceeded")
                        emit(
                            event_type=EventType.agent_stream_delta,
                            name="delegation_skipped",
                            payload={"tool": normalized, "reason": "handoff_depth"},
                        )
                        continue
                    emit(
                        event_type=EventType.agent_handoff_requested,
                        name="pass_conversation_to_agent",
                        payload={"target_agent_id": target_id, "from": self.agent.id},
                    )
                    rt.pass_conversation_to_agent(target_id, state)
                    state.metadata["handoff_depth"] = depth + 1
                    return rt.executors[target_id].run(follow, state)
                continue
            if normalized in KB_WRITE_TOOLS:
                if not self.retriever.rag.allow_kb_writes:
                    tool_results.append("project_kb_record: rag.allow_kb_writes is false")
                    emit(
                        event_type=EventType.agent_stream_delta,
                        name="tool_skipped_kb_write_disabled",
                        payload={"tool": normalized},
                    )
                    continue
                if self.write_mode != "allow":
                    tool_results.append(
                        "project_kb_record: requires policy write_mode allow "
                        f"(got {self.write_mode})"
                    )
                    emit(
                        event_type=EventType.agent_stream_delta,
                        name="tool_blocked_kb_write_policy",
                        payload={"tool": normalized, "write_mode": self.write_mode},
                    )
                    continue
                raw_chunks = arguments.get("chunks")
                if not isinstance(raw_chunks, list) or not raw_chunks:
                    tool_results.append("project_kb_record: missing or empty chunks")
                    continue
                records = [x for x in raw_chunks if isinstance(x, dict)]
                if len(records) != len(raw_chunks):
                    tool_results.append("project_kb_record: chunks must be objects")
                    continue
                ns = str(arguments.get("namespace", "project-context")).strip()
                src = str(arguments.get("source", "captured")).strip()
                res = append_chunks_to_kb_file(
                    self.retriever.kb_root,
                    ns,
                    src,
                    records,
                    self.retriever.rag,
                )
                if not res.ok:
                    tool_results.append(f"project_kb_record: {res.error}")
                    emit(
                        event_type=EventType.agent_stream_delta,
                        name="tool_kb_write_failed",
                        payload={"tool": normalized, "error": res.error},
                    )
                    continue
                self.retriever.reload_from_disk()
                tool_results.append(
                    f"project_kb_record: wrote {res.chunks_written} chunk(s) to {res.path}"
                )
                emit(
                    event_type=EventType.agent_stream_delta,
                    name="tool_called_kb_write",
                    payload={
                        "tool": normalized,
                        "path": str(res.path) if res.path else "",
                        "chunks_written": res.chunks_written,
                        "reason": arguments.get("reason", ""),
                    },
                )
                continue
            if self._is_mcp_tool(normalized) and normalized not in available:
                emit(
                    event_type=EventType.agent_stream_delta,
                    name="tool_skipped_unavailable",
                    payload={"tool": tool_name},
                )
                continue
            if is_penpot_mutation_tool(normalized) and self.write_mode != "allow":
                emit(
                    event_type=EventType.agent_stream_delta,
                    name="tool_blocked_write_policy",
                    payload={"tool": tool_name, "write_mode": self.write_mode},
                )
                continue
            if is_penpot_mutation_tool(normalized):
                risk_level = "high"
                needs_approval = requires_approval(
                    mode=self.approval_mode,
                    is_write=True,
                    risk_level=risk_level,
                )
                if needs_approval:
                    approved = False
                    approval_id: str | None = None
                    emit(
                        event_type=EventType.approval_required,
                        name="approval_required",
                        payload={
                            "tool": tool_name,
                            "arguments": arguments,
                            "risk_level": risk_level,
                        },
                    )
                    if self.approval_requester is not None:
                        approved, approval_id = self.approval_requester(
                            self.agent.id,
                            tool_name,
                            arguments,
                            risk_level,
                        )
                    emit(
                        event_type=EventType.approval_resolved,
                        name="approval_resolved",
                        payload={
                            "tool": tool_name,
                            "approval_id": approval_id,
                            "approved": approved,
                        },
                    )
                    if not approved:
                        continue
            if normalized in RAG_TOOLS:
                namespace = {
                    "penpot_kb_search": "penpot",
                    "design_styles_search": "design-styles",
                    "project_context_search": "project-context",
                }[normalized]
                rag_results = self.retriever.search(
                    namespace=namespace,
                    query=query,
                    limit=5,
                )
                tool_results.append(f"{normalized}: {rag_results}")
                emit(
                    event_type=EventType.agent_stream_delta,
                    name="tool_called_rag",
                    payload={
                        "tool": normalized,
                        "namespace": namespace,
                        "results_count": len(rag_results),
                    },
                )
                continue

            enforce_penpot_mcp_path(normalized, "penpot-mcp")
            resolved_tool_name = available_by_normalized.get(normalized, tool_name)
            emit(
                event_type=EventType.tool_penpot_call_requested,
                name="tool_call_started",
                payload={"tool": resolved_tool_name, "arguments": arguments},
            )
            try:
                payload = self.penpot_client.call_sync(resolved_tool_name, arguments)
                tool_results.append(f"{resolved_tool_name}: {payload}")
                emit(
                    event_type=EventType.tool_penpot_call_completed,
                    name="tool_called_mcp",
                    payload={
                        "tool": resolved_tool_name,
                        "payload": payload,
                        "payload_keys": sorted(payload.keys()),
                    },
                )
            except Exception as exc:
                emit(
                    event_type=EventType.agent_stream_delta,
                    name="tool_call_failed",
                    payload={"tool": resolved_tool_name, "error": str(exc)},
                )
                tool_results.append(f"{resolved_tool_name}: ERROR: {exc}")

        if not tool_results and requires_rag_query(query):
            rag_results = self.retriever.search(
                namespace="penpot",
                query=query,
                limit=5,
            )
            tool_results.append(f"penpot_kb_search(fallback): {rag_results}")
            emit(
                event_type=EventType.agent_stream_delta,
                name="tool_called_rag_fallback",
                payload={
                    "tool": "penpot_kb_search",
                    "namespace": "penpot",
                    "results_count": len(rag_results),
                },
            )

        if tool_results:
            final_text = "Analysis complete.\n" + "\n".join(tool_results)
            emit(
                event_type=EventType.agent_stream_delta,
                name="assistant_delta",
                payload={"text": final_text},
            )
            emit(
                event_type=EventType.agent_stream_delta,
                name="final_response",
                payload={"status": "analysis_complete"},
            )
            return final_text
        final_text = "No actionable tools were available for this request."
        emit(
            event_type=EventType.agent_stream_delta,
            name="assistant_delta",
            payload={"text": final_text},
        )
        emit(
            event_type=EventType.agent_stream_delta,
            name="final_response",
            payload={"status": "no_actionable_tools"},
        )
        return final_text

    def _mission_tool_eligible(self, state: AgentState) -> bool:
        if self.runtime is None:
            return False
        if not self.runtime.config.mission.enabled:
            return False
        from orchestra_mission import load_mission_from_metadata, mission_is_active

        m = load_mission_from_metadata(state.metadata)
        return mission_is_active(m)

    def _is_tool_allowed(self, tool_name: str, state: AgentState) -> bool:
        if tool_name in MISSION_TOOLS:
            return self._mission_tool_eligible(state)
        if tool_name in KB_WRITE_TOOLS:
            allowed = {_normalize_tool(t) for t in self.agent.allowed_tools}
            return not allowed or "*" in allowed or tool_name in allowed
        if tool_name in DELEGATION_TOOLS and self.agent.can_delegate:
            return True
        allowed = {_normalize_tool(tool) for tool in self.agent.allowed_tools}
        if not allowed or "*" in allowed:
            return True
        if tool_name in allowed:
            return True
        # Backward compatibility: older configs listed legacy read tools,
        # while remote Penpot MCP exposes execute_code/high_level_overview APIs.
        return bool(
            tool_name in REMOTE_PENPOT_READ_TOOLS
            and allowed.intersection(LEGACY_PENPOT_READ_ALIASES)
        )

    @staticmethod
    def _is_mcp_tool(tool_name: str) -> bool:
        return (
            tool_name not in RAG_TOOLS
            and tool_name not in KB_WRITE_TOOLS
            and tool_name not in DELEGATION_TOOLS
            and tool_name not in MISSION_TOOLS
        )

    @staticmethod
    def _parse_mission_inline(query: str) -> dict[str, object] | None:
        m = _MISSION_INLINE.search(query.strip())
        if not m:
            return None
        action = m.group(1).lower()
        step_id = (m.group(2) or "").strip()
        reason = (m.group(3) or "").strip()
        if step_id.lower().startswith("reason="):
            return None
        return {"action": action, "step_id": step_id, "reason": reason}

    def _discover_mcp_tools(self) -> dict[str, str]:
        try:
            tool_specs = self.penpot_client.discover_tools_sync()
        except Exception as exc:
            event: dict[str, object] = {
                "event": "mcp_discovery_failed",
                "event_type": EventType.agent_stream_delta.value,
                "payload": {"error": str(exc)},
            }
            self.last_trace.append(event)
            if self.trace_listener is not None:
                self.trace_listener(event)
            return {}
        available = {_normalize_tool(name): name for name in tool_specs}
        discovery_event: dict[str, object] = {
            "event": "mcp_discovery_ok",
            "event_type": EventType.agent_stream_delta.value,
            "payload": {"tools": list(sorted(available.keys()))},
        }
        self.last_trace.append(discovery_event)
        if self.trace_listener is not None:
            self.trace_listener(discovery_event)
        return available

    def _explicit_delegation_plan(
        self, query: str, valid_ids: set[str]
    ) -> list[tuple[str, dict[str, object]]]:
        stripped = query.strip()
        m_multi = re.match(
            r"^delegate-multi:(?P<ids>[\w-]+(?:,[\w-]+)*):\s*(?P<q>.+)$",
            stripped,
            re.IGNORECASE | re.DOTALL,
        )
        if m_multi:
            subq = m_multi.group("q").strip()
            parts = [p.strip() for p in m_multi.group("ids").split(",") if p.strip()]
            planned_multi: list[tuple[str, dict[str, object]]] = []
            for aid in parts:
                if aid in valid_ids and aid != self.agent.id:
                    planned_multi.append(
                        ("send_query_to_agent", {"agent_id": aid, "query": subq}),
                    )
            if planned_multi:
                return planned_multi
        m = re.match(
            r"^delegate:(?P<id>[\w-]+):\s*(?P<q>.+)$",
            stripped,
            re.IGNORECASE | re.DOTALL,
        )
        if m:
            aid = m.group("id")
            subq = m.group("q").strip()
            if aid in valid_ids and aid != self.agent.id:
                return [("send_query_to_agent", {"agent_id": aid, "query": subq})]
        m2 = re.match(
            r"^(?:handoff|pass):(?P<id>[\w-]+)(?::\s*(?P<rest>.+))?$",
            stripped,
            re.IGNORECASE | re.DOTALL,
        )
        if m2:
            aid = m2.group("id")
            rest = (m2.group("rest") or "").strip()
            if aid in valid_ids and aid != self.agent.id:
                follow = rest or query
                return [
                    ("pass_conversation_to_agent", {"agent_id": aid, "follow_query": follow}),
                ]
        return []

    def _heuristic_delegation_plan(
        self, query: str, valid_ids: set[str]
    ) -> list[tuple[str, dict[str, object]]]:
        if self.agent.id not in valid_ids:
            return []
        lowered = query.lower()
        multi = (
            self.runtime is not None and self.runtime.config.orchestrate_via_director
        )
        if multi:
            seen: set[str] = set()
            planned_h: list[tuple[str, dict[str, object]]] = []
            for phrases, target in _DELEGATION_ROUTING_HINTS:
                if target not in valid_ids or target == self.agent.id:
                    continue
                if any(p in lowered for p in phrases) and target not in seen:
                    seen.add(target)
                    planned_h.append(
                        ("send_query_to_agent", {"agent_id": target, "query": query}),
                    )
            return planned_h
        for phrases, target in _DELEGATION_ROUTING_HINTS:
            if target not in valid_ids or target == self.agent.id:
                continue
            if any(p in lowered for p in phrases):
                return [("send_query_to_agent", {"agent_id": target, "query": query})]
        return []

    def _plan_tools(
        self,
        query: str,
        available: set[str],
        state: AgentState,
    ) -> list[tuple[str, dict[str, object]]]:
        lowered = query.lower()
        planned: list[tuple[str, dict[str, object]]] = []
        inline = self._parse_mission_inline(query)
        if inline is not None and self._mission_tool_eligible(state):
            planned.append(("orchestra_mission_report", inline))
        valid_ids = (
            {a.id for a in self.runtime.config.agents}
            if self.runtime is not None
            else set()
        )
        if self.agent.can_delegate and self.runtime is not None:
            explicit = self._explicit_delegation_plan(query, valid_ids)
            if explicit:
                return explicit
            planned.extend(self._heuristic_delegation_plan(query, valid_ids))
        if any(token in lowered for token in ("analy", "current", "project", "page", "selected")):
            # Prefetch live project context when Penpot read tools are available.
            if "get_current_page" in available:
                planned.append(("get-current-page", {}))
            if "get_selected_shapes" in available:
                planned.append(("get-selected-shapes", {}))
            planned.extend(
                [
                    ("project_context_search", {}),
                    ("penpot_kb_search", {}),
                ]
            )
        if any(token in lowered for token in ("audit", "button", "radius", "token")):
            if "high_level_overview" in available:
                planned.append(("high-level-overview", {}))
            if "penpot_api_info" in available:
                planned.append(("penpot-api-info", {"type": "Shape"}))
            if "execute_code" in available:
                planned.append(
                    (
                        "execute-code",
                        {
                            "code": (
                                "const keys = Object.keys(penpot || {}).slice(0, 20);"
                                " return { ok: true, penpotKeys: keys };"
                            )
                        },
                    )
                )
        if any(token in lowered for token in ("style", "typography", "palette", "design")):
            planned.append(("design_styles_search", {}))
        if (
            "device" in lowered or "responsive" in lowered
        ) and "get_device_size_presets" in available:
            planned.append(("get-device-size-presets", {}))
        if any(token in lowered for token in ("create", "update", "change", "modify")):
            if "update_shape" in available:
                planned.append(("update-shape", {"target": "selected"}))
            if "create_shape" in available:
                planned.append(("create-shape", {"name": "Generated Shape"}))
        if not planned:
            planned.append(("penpot_kb_search", {}))
        self._maybe_plan_kb_record(query, planned)
        return planned

    def _maybe_plan_kb_record(
        self,
        query: str,
        planned: list[tuple[str, dict[str, object]]],
    ) -> None:
        allowed = {_normalize_tool(t) for t in self.agent.allowed_tools}
        if not allowed or ("project_kb_record" not in allowed and "*" not in allowed):
            return
        default_ns = (
            self.retriever.rag.kb_write_namespaces[0]
            if self.retriever.rag.kb_write_namespaces
            else "project-context"
        )
        payload = _parse_kb_save_query(query, default_ns)
        if payload is None:
            return
        insert_at = 0
        for i, (name, _) in enumerate(planned):
            n = _normalize_tool(name)
            if n in {"get_current_page", "get_selected_shapes"}:
                insert_at = i + 1
        planned.insert(insert_at, ("project-kb-record", payload))
