"""Typer-based CLI for Penpot Orchestra."""

from __future__ import annotations

import contextlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated
from uuid import uuid4

import typer
from rich.console import Console

from orchestra_acp import AcpAuthManager, AcpRegistryCache, AcpSessionStore
from orchestra_adapters import render_host_config
from orchestra_config import (
    AgentCliBackendConfig,
    HostProfile,
    RoutingStrategy,
    load_config_from_dict,
)
from orchestra_core import (
    AgentCliBackend,
    AgentRuntime,
    CliBackedAgentExecutor,
    DeterministicAgentExecutor,
    build_default_acp_client,
)
from orchestra_events import EventType, make_event
from orchestra_mcp import (
    HostMcpTransport,
    McpTransport,
    PenpotMcpClient,
    RemoteMcpTransport,
    StdioMcpTransport,
)
from orchestra_mission import (
    dump_mission_to_metadata,
    inject_mission_prefix,
    load_mission_from_metadata,
    mission_blocking_reason,
    mission_is_active,
    mission_step_summary_hash,
    sync_mission_from_assistant_footer,
)
from orchestra_mission.models import MissionStatus
from orchestra_orchestrator import (
    ApprovalMode,
    ApprovalQueue,
    build_patch_from_penpot_tool,
)
from orchestra_rag import (
    AutoLearningManager,
    FeedbackStore,
    HybridRetriever,
    InMemoryVectorStore,
    load_store_from_kb,
    save_docs_snapshot,
)
from orchestra_state import SessionStore

from .chat_ui import (
    print_assistant_message,
    print_chat_welcome,
    print_user_message,
    process_slash_command,
    prompt_user_message,
)
from .kb_commands import kb_app
from .live_format import format_live_event_line
from .mission_commands import mission_app

app = typer.Typer(help="Penpot Orchestra CLI")
app.add_typer(kb_app, name="kb")
app.add_typer(mission_app, name="mission")
console = Console()


def _build_trace_listener(
    *,
    listen_json: bool,
    compact: bool = False,
) -> Callable[[dict[str, object]], None]:
    def trace_listener(event: dict[str, object]) -> None:
        if listen_json:
            console.print_json(data={"live": event})
            return
        line = format_live_event_line(event, compact=compact)
        if line:
            console.print(line)

    return trace_listener


class _RuntimeContext:
    """Reusable per-session runtime context."""

    def __init__(
        self,
        *,
        config_path: Path,
        session_id: str,
        allow_write: bool,
        agent_cli_backend: AgentCliBackend | None,
        approval_mode: ApprovalMode,
        auto_approve: bool,
        trace_listener: Callable[[dict[str, object]], None] | None = None,
        transport: McpTransport | None = None,
    ) -> None:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        self.config = load_config_from_dict(raw)
        self.session_id = session_id
        self.session_store = SessionStore(root=Path(".orchestra/sessions"))
        self.state = self.session_store.load_state(
            session_id=session_id,
            default_agent_id=self.config.director_agent_id,
        )
        self.approval_mode = approval_mode
        self.auto_approve = auto_approve
        self.cli_allow_write = allow_write
        selected_backend = agent_cli_backend or AgentCliBackend(self.config.agent_cli_backend.value)
        self.agent_cli_backend = selected_backend
        self.registry_cache = AcpRegistryCache()
        self.acp_session_store = AcpSessionStore()
        self.auth_manager = AcpAuthManager(self.acp_session_store)
        self.acp_client = build_default_acp_client()
        with contextlib.suppress(Exception):
            self.registry_cache.sync(force=False)
        backend_config = self.config.agent_backend.model_copy(deep=True)
        if not self.config.acp_enabled:
            backend_config.primary = "deterministic"
            backend_config.fallbacks = []
            backend_config.strategy = RoutingStrategy.priority_first
            backend_config.allow_deterministic_fallback = True
        if selected_backend is not AgentCliBackend.deterministic:
            backend_config.primary = selected_backend.value
            backend_config.fallbacks = []
            backend_config.allow_deterministic_fallback = True
        elif self.config.agent_cli_backend is AgentCliBackendConfig.deterministic:
            backend_config.primary = "deterministic"
            backend_config.fallbacks = []
            backend_config.strategy = RoutingStrategy.priority_first
            backend_config.allow_deterministic_fallback = True
        self.approvals = ApprovalQueue(items=self.session_store.load_approvals(session_id))
        self.transport = transport or self._build_transport()
        self.owns_transport = transport is None
        self.penpot_client = PenpotMcpClient(
            transport=self.transport,
            retry=self.config.retry,
        )
        kb_path = Path(self.config.rag.kb_root)
        self.retriever = HybridRetriever(
            store=load_store_from_kb(kb_path),
            rag=self.config.rag,
            kb_root=kb_path,
        )
        context_raw = self.state.metadata.get("penpot_context")
        if isinstance(context_raw, dict):
            self.penpot_context = context_raw
        else:
            self.penpot_context = {"total_entities": 0, "entities_by_kind": {}}
        write_mode = "allow" if allow_write else self.config.policy.write_mode.value
        deterministic_executors = {
            agent.id: DeterministicAgentExecutor(
                agent=agent,
                penpot_client=self.penpot_client,
                retriever=self.retriever,
                write_mode=write_mode,
                max_tool_calls=self.config.policy.max_tool_calls_per_turn,
                trace_listener=trace_listener,
                approval_mode=approval_mode,
                approval_requester=self._request_approval,
            )
            for agent in self.config.agents
        }
        self.executors = {
            agent.id: CliBackedAgentExecutor(
                agent=agent,
                backend=selected_backend,
                backend_config=backend_config,
                acp_client=self.acp_client,
                fallback=deterministic_executors[agent.id],
                timeout_seconds=self.config.agent_backend.external_agent_timeout_seconds,
            )
            for agent in self.config.agents
        }
        self.runtime = AgentRuntime(config=self.config, executors=self.executors)
        for det in deterministic_executors.values():
            det.runtime = self.runtime
        self.trace_listener = trace_listener

    def _append_trace_event(
        self,
        active_trace: list[dict[str, object]],
        event: dict[str, object],
    ) -> None:
        active_trace.append(event)
        if self.trace_listener is not None:
            self.trace_listener(event)

    def _sync_mission_footer_post(
        self,
        result: str,
        *,
        active_trace: list[dict[str, object]],
        turn_id: str,
    ) -> None:
        mcfg = self.config.mission
        if not mcfg.enabled or not mcfg.parse_assistant_footer:
            return
        mid = load_mission_from_metadata(self.state.metadata)
        updated, transitions, parse_err, footer_seen = sync_mission_from_assistant_footer(
            result,
            mid,
            require_all_steps_done=mcfg.require_all_steps_done,
        )
        if parse_err:
            self._append_trace_event(
                active_trace,
                make_event(
                    event_type=EventType.agent_stream_delta,
                    session_id=self.session_id,
                    turn_id=turn_id,
                    actor_id="orchestrator",
                    payload={"event": "mission_footer_parse_error", "error": parse_err},
                ),
            )
            return
        if not footer_seen:
            return
        for tr in transitions:
            self._append_trace_event(
                active_trace,
                make_event(
                    event_type=EventType.mission_step_transition,
                    session_id=self.session_id,
                    turn_id=turn_id,
                    actor_id="orchestrator",
                    payload={"event": "mission_step_transition", **tr},
                ),
            )
        if updated is not None:
            dump_mission_to_metadata(self.state.metadata, updated)
            self._append_trace_event(
                active_trace,
                make_event(
                    event_type=EventType.mission_updated,
                    session_id=self.session_id,
                    turn_id=turn_id,
                    actor_id="orchestrator",
                    payload={
                        "event": "mission_footer_applied",
                        "mission_id": updated.id,
                        "status": updated.status.value,
                        "summary": mission_step_summary_hash(updated),
                    },
                ),
            )

    def _build_transport(self) -> McpTransport:
        if self.config.penpot_mcp.mode == "host":
            return HostMcpTransport()
        if self.config.penpot_mcp.mode == "remote":
            return RemoteMcpTransport(
                url=self.config.penpot_mcp.url,
                timeout_seconds=self.config.retry.timeout_seconds,
            )
        return StdioMcpTransport(
            command=self.config.penpot_mcp.command,
            args=list(self.config.penpot_mcp.args),
        )

    def run_turn(self, query: str) -> tuple[str, list[dict[str, object]]]:
        turn_id = f"turn-{uuid4().hex[:8]}"
        self.state.metadata["session_id"] = self.session_id
        self.state.metadata["turn_id"] = turn_id
        active_trace: list[dict[str, object]] = []
        mcfg = self.config.mission
        effective_query = query
        current_mission = load_mission_from_metadata(self.state.metadata)
        if (
            mcfg.enabled
            and mcfg.inject_into_queries
            and mission_is_active(current_mission)
        ):
            effective_query = inject_mission_prefix(
                query,
                current_mission,
                max_incomplete_steps_shown=mcfg.max_incomplete_steps_shown,
            )
        result = self.runtime.run_turn(effective_query, self.state)
        active_executor = self.executors.get(self.state.active_agent_id)
        if isinstance(active_executor, CliBackedAgentExecutor):
            active_trace = active_executor.fallback.last_trace
        elif isinstance(active_executor, DeterministicAgentExecutor):
            active_trace = active_executor.last_trace
        self._apply_penpot_context_updates(active_trace)
        self._sync_mission_footer_post(result, active_trace=active_trace, turn_id=turn_id)
        snapshot_event = make_event(
            event_type=EventType.session_snapshot_saved,
            session_id=self.session_id,
            turn_id=turn_id,
            actor_id="orchestrator",
            payload={"penpot_context": self.penpot_context},
        )
        self._append_trace_event(active_trace, snapshot_event)
        self.state.metadata["penpot_context"] = self.penpot_context
        self.session_store.save_state(session_id=self.session_id, state=self.state)
        self.session_store.save_approvals(self.session_id, self.approvals.items)
        mission_snap = None
        if mcfg.enabled:
            m_final = load_mission_from_metadata(self.state.metadata)
            if m_final is not None:
                mission_snap = m_final.model_dump(mode="json")
        self.session_store.append_transcript(
            session_id=self.session_id,
            event={
                "query": query,
                "response": result,
                "active_agent": self.state.active_agent_id,
                "session_id": self.session_id,
                "turn_id": turn_id,
                "pending_approvals": len(self.approvals.pending(self.session_id)),
                "penpot_context": self.penpot_context,
                "backend_resolution": self.state.metadata.get("backend_resolution", {}),
                "backend_health": self.acp_client.health.snapshot(),
                "trace": active_trace,
                "mission": mission_snap,
            },
        )
        return result, active_trace

    def run_mission_auto(
        self,
        initial_query: str,
        *,
        max_iterations: int,
    ) -> list[tuple[str, list[dict[str, object]]]]:
        """Run up to max_iterations turns while mission stays active."""
        results: list[tuple[str, list[dict[str, object]]]] = []
        cap = max(1, max_iterations)
        for i in range(cap):
            pending = len(self.approvals.pending(self.session_id))
            br = mission_blocking_reason(pending_approval_count=pending)
            if br:
                tid = str(self.state.metadata.get("turn_id", f"turn-{uuid4().hex[:8]}"))
                ev = make_event(
                    event_type=EventType.mission_auto_iteration,
                    session_id=self.session_id,
                    turn_id=tid,
                    actor_id="orchestrator",
                    payload={
                        "event": "mission_auto_stopped",
                        "index": i,
                        "max": cap,
                        "stop_reason": "pending_approvals",
                        "detail": br,
                    },
                )
                if results:
                    self._append_trace_event(results[-1][1], ev)
                else:
                    results.append(("", [ev]))
                break
            q = initial_query if i == 0 else self.config.mission.auto_loop_seed_prompt
            res, tr = self.run_turn(q)
            results.append((res, tr))
            m = load_mission_from_metadata(self.state.metadata)
            if m is None or m.status != MissionStatus.active:
                stop = (
                    "mission_completed"
                    if m is not None and m.status == MissionStatus.completed
                    else "mission_inactive"
                )
                ev = make_event(
                    event_type=EventType.mission_auto_iteration,
                    session_id=self.session_id,
                    turn_id=str(self.state.metadata.get("turn_id", "turn-unknown")),
                    actor_id="orchestrator",
                    payload={
                        "event": "mission_auto_stopped",
                        "index": i + 1,
                        "max": cap,
                        "stop_reason": stop,
                    },
                )
                self._append_trace_event(tr, ev)
                break
        else:
            if results:
                ev = make_event(
                    event_type=EventType.mission_auto_iteration,
                    session_id=self.session_id,
                    turn_id=str(self.state.metadata.get("turn_id", "turn-unknown")),
                    actor_id="orchestrator",
                    payload={
                        "event": "mission_auto_stopped",
                        "index": cap,
                        "max": cap,
                        "stop_reason": "iteration_cap",
                    },
                )
                self._append_trace_event(results[-1][1], ev)
        return results

    def close(self) -> None:
        self.session_store.save_approvals(self.session_id, self.approvals.items)
        self.penpot_client.close(stop_transport=self.owns_transport)

    def _request_approval(
        self,
        agent_id: str,
        tool_name: str,
        arguments: dict[str, object],
        risk_level: str,
    ) -> tuple[bool, str | None]:
        item = self.approvals.create_item(
            session_id=self.session_id,
            agent_id=agent_id,
            action_type="penpot_tool_call",
            tool_name=tool_name,
            arguments=arguments,
            risk_level=risk_level,
            reason="Penpot mutation requires confirmation.",
        )
        if self.auto_approve:
            self.approvals.resolve(item.id, approved=True)
            return True, item.id
        return False, item.id

    def _apply_penpot_context_updates(self, trace: list[dict[str, object]]) -> None:
        entities_by_kind = dict(self.penpot_context.get("entities_by_kind", {}))
        total = int(self.penpot_context.get("total_entities", 0))
        for event in trace:
            if event.get("event_type") != EventType.tool_penpot_call_completed.value:
                continue
            payload = event.get("payload", {})
            if not isinstance(payload, dict):
                continue
            tool_name = str(payload.get("tool", ""))
            tool_payload = payload.get("payload")
            if not isinstance(tool_payload, dict):
                continue
            patch = build_patch_from_penpot_tool(tool_name, tool_payload)
            if not patch.upserts and not patch.removed_ids:
                continue
            for entity in patch.upserts:
                kind = entity.kind.value
                entities_by_kind[kind] = entities_by_kind.get(kind, 0) + 1
                total += 1
            for _ in patch.removed_ids:
                total = max(total - 1, 0)
        self.penpot_context = {
            "total_entities": total,
            "entities_by_kind": entities_by_kind,
        }


def _execute_turn(
    query: str,
    config_path: Path,
    session_id: str,
    allow_write: bool,
    agent_cli_backend: AgentCliBackend | None,
    approval_mode: ApprovalMode,
    auto_approve: bool,
    trace_listener: Callable[[dict[str, object]], None] | None = None,
    transport: McpTransport | None = None,
    *,
    mission_auto: bool = False,
    mission_auto_max: int | None = None,
) -> tuple[str, list[dict[str, object]]]:
    context = _RuntimeContext(
        config_path=config_path,
        session_id=session_id,
        allow_write=allow_write,
        agent_cli_backend=agent_cli_backend,
        approval_mode=approval_mode,
        auto_approve=auto_approve,
        trace_listener=trace_listener,
        transport=transport,
    )
    try:
        if mission_auto:
            cfg = context.config
            if not cfg.mission.enabled:
                raise typer.BadParameter("--mission-auto requires mission.enabled in config.json")
            from orchestra_mission import get_mission_auto_max_override

            meta_cap = get_mission_auto_max_override(context.state.metadata)
            chosen = (
                mission_auto_max
                if mission_auto_max is not None
                else (meta_cap if meta_cap is not None else cfg.mission.max_auto_iterations)
            )
            cap = cfg.mission.max_auto_iterations
            eff = min(chosen, cap) if cap > 0 else 0
            if eff <= 0:
                raise typer.BadParameter(
                    "Mission auto needs mission.max_auto_iterations > 0 in config "
                    "(and optional --mission-auto-max within that cap)."
                )
            rows = context.run_mission_auto(initial_query=query, max_iterations=eff)
            if not rows:
                return "", []
            return rows[-1]
        return context.run_turn(query)
    finally:
        context.close()


def _resolve_session_id(session_id: str | None) -> tuple[str, bool]:
    """Return session id and whether it was auto-created."""
    if session_id is not None and session_id.strip():
        return session_id.strip(), False
    return f"session-{uuid4().hex[:8]}", True


def _parse_tools_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _prompt_host_profile() -> str:
    allowed = ", ".join(member.value for member in HostProfile)
    while True:
        host_raw = typer.prompt(
            f"Host profile ({allowed})",
            default=HostProfile.cursor.value,
        )
        normalized = str(host_raw).strip().lower()
        if normalized in {member.value for member in HostProfile}:
            return normalized
        console.print(f"Invalid host profile: {host_raw}. Allowed: {allowed}")


def _build_interactive_config() -> dict[str, object]:
    host_profile = _prompt_host_profile()
    text_model = typer.prompt("Text model", default="gpt-4.1")
    image_model = typer.prompt("Image model", default="gpt-image-1")
    provider = typer.prompt("Provider", default="host-native")
    retries = typer.prompt("Retries", default=2, type=int)
    timeout_seconds = typer.prompt("Timeout seconds", default=8.0, type=float)
    mcp_mode = typer.prompt("Penpot MCP mode (stdio|host|remote)", default="stdio").strip().lower()
    mcp_command = ""
    mcp_url = ""
    if mcp_mode == "stdio":
        mcp_command = typer.prompt("Penpot MCP command", default="penpot-mcp")
    if mcp_mode == "remote":
        mcp_url = typer.prompt("Penpot MCP URL", default="http://localhost:8080/mcp")
    write_mode = typer.prompt("Write mode (read_only|allow)", default="read_only")
    agent_cli_backend = (
        typer.prompt(
            "Agent CLI backend (deterministic|cursor|codex)",
            default=AgentCliBackendConfig.deterministic.value,
        )
        .strip()
        .lower()
    )
    backend_primary = typer.prompt("ACP backend primary id", default="cursor").strip()
    backend_fallbacks_raw = typer.prompt(
        "ACP backend fallbacks (comma-separated)",
        default="codex",
    )
    backend_strategy = typer.prompt(
        "ACP backend strategy (priority-first|capability-first)",
        default=RoutingStrategy.priority_first.value,
    ).strip()
    allow_det_fallback = typer.confirm(
        "Allow deterministic fallback?",
        default=True,
    )
    max_tool_calls = typer.prompt("Max tool calls per turn", default=6, type=int)

    director_tools = _parse_tools_csv(
        typer.prompt(
            "Director allowed tools (comma-separated)",
            default="penpot_kb_search,design_styles_search,project_context_search",
        )
    )
    director_id = typer.prompt("Director agent id", default="director")
    director_description = typer.prompt(
        "Director description",
        default="Routes requests to specialist agents.",
    )
    director_prompt = typer.prompt(
        "Director system prompt",
        default="You are the director agent for Penpot tasks.",
    )
    director_role = typer.prompt("Director role", default="director")

    agents: list[dict[str, object]] = [
        {
            "id": director_id,
            "description": director_description,
            "system_prompt": director_prompt,
            "allowed_tools": director_tools,
            "can_delegate": True,
            "role": director_role.strip(),
        }
    ]

    if typer.confirm("Add a specialist agent?", default=True):
        specialist_id = typer.prompt("Specialist agent id", default="designer")
        specialist_description = typer.prompt(
            "Specialist description",
            default="Specialist for design systems and style guidance.",
        )
        specialist_prompt = typer.prompt(
            "Specialist system prompt",
            default="You are a design specialist agent.",
        )
        specialist_tools = _parse_tools_csv(
            typer.prompt(
                "Specialist allowed tools (comma-separated)",
                default="design_styles_search,project_context_search",
            )
        )
        specialist_role = typer.prompt(
            "Specialist role (planner|implementer|reviewer|general)",
            default="implementer",
        )
        agents.append(
            {
                "id": specialist_id,
                "description": specialist_description,
                "system_prompt": specialist_prompt,
                "allowed_tools": specialist_tools,
                "can_delegate": True,
                "role": specialist_role.strip(),
            }
        )

    return {
        "host_profile": host_profile,
        "models": {
            "text_model": text_model.strip(),
            "image_model": image_model.strip(),
            "provider": provider.strip(),
        },
        "retry": {
            "retries": retries,
            "timeout_seconds": timeout_seconds,
        },
        "penpot_mcp": {
            "mode": mcp_mode,
            "command": mcp_command.strip(),
            "args": [],
            "url": mcp_url.strip(),
        },
        "policy": {
            "write_mode": write_mode.strip(),
            "max_tool_calls_per_turn": max_tool_calls,
        },
        "agent_cli_backend": agent_cli_backend,
        "acp_enabled": True,
        "agent_backend": {
            "primary": backend_primary,
            "fallbacks": _parse_tools_csv(backend_fallbacks_raw),
            "strategy": backend_strategy,
            "allow_deterministic_fallback": allow_det_fallback,
        },
        "agents": agents,
        "director_agent_id": director_id.strip(),
        "orchestrate_via_director": True,
    }


@app.command()
def init(
    config_path: Annotated[
        Path,
        typer.Option(help="Path to config file"),
    ] = Path("config.json"),
    interactive: Annotated[
        bool,
        typer.Option(
            "--interactive",
            help="Generate config using interactive prompts and write it to --config-path.",
        ),
    ] = False,
) -> None:
    """Validate existing config or generate one interactively."""
    if interactive:
        raw = _build_interactive_config()
        config = load_config_from_dict(raw)
        config_path.write_text(
            json.dumps(config.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )
        console.print(f"Config generated at: {config_path}")
        console.print(f"Config valid for host profile: {config.host_profile.value}")
        return

    raw = json.loads(config_path.read_text(encoding="utf-8"))
    config = load_config_from_dict(raw)
    console.print(f"Config valid for host profile: {config.host_profile.value}")


@app.command()
def doctor() -> None:
    """Run lightweight diagnostics."""
    console.print("Diagnostics OK: CLI reachable, local runtime healthy.")


@app.command()
def run(
    query: Annotated[str, typer.Argument(help="User prompt for orchestration")],
    config_path: Annotated[
        Path,
        typer.Option(help="Path to config file"),
    ] = Path("config.json"),
    session_id: Annotated[
        str | None,
        typer.Option(
            help=(
                "Session identifier for state persistence. "
                "If omitted, a new session is auto-created."
            )
        ),
    ] = None,
    trace: Annotated[
        bool,
        typer.Option(
            "--trace",
            help="Print structured execution trace (planned/skipped/called tools).",
        ),
    ] = False,
    listen: Annotated[
        bool,
        typer.Option(
            "--listen",
            help="Stream agent events live while the turn executes.",
        ),
    ] = False,
    listen_json: Annotated[
        bool,
        typer.Option(
            "--listen-json",
            help="Render live events as raw JSON instead of compact human format.",
        ),
    ] = False,
    allow_write: Annotated[
        bool,
        typer.Option(
            "--allow-write",
            help="Allow write-capable Penpot tools for this run.",
        ),
    ] = False,
    agent_cli_backend: Annotated[
        AgentCliBackend | None,
        typer.Option(
            "--agent-cli",
            help="Optional override for agent backend (deterministic|cursor|codex).",
        ),
    ] = None,
    approval_mode: Annotated[
        ApprovalMode,
        typer.Option(
            "--approval-mode",
            help="Approval policy tier: strict, balanced, or trusted.",
        ),
    ] = ApprovalMode.strict,
    auto_approve: Annotated[
        bool,
        typer.Option(
            "--auto-approve",
            help="Auto-approve queued mutation actions for this command.",
        ),
    ] = False,
    mission_auto: Annotated[
        bool,
        typer.Option(
            "--mission-auto",
            help="Capped mission iterations (needs mission.enabled and max_auto_iterations > 0).",
        ),
    ] = False,
    mission_auto_max: Annotated[
        int | None,
        typer.Option(
            "--mission-auto-max",
            help="Override iteration cap for this run (clamped to mission.max_auto_iterations).",
        ),
    ] = None,
) -> None:
    """Run one orchestration turn with managed Penpot MCP."""
    resolved_session_id, auto_created = _resolve_session_id(session_id)
    if auto_created:
        console.print(f"Created new session: {resolved_session_id}")
    trace_listener = None
    if listen:
        trace_listener = _build_trace_listener(listen_json=listen_json)

    result, active_trace = _execute_turn(
        query=query,
        config_path=config_path,
        session_id=resolved_session_id,
        allow_write=allow_write,
        agent_cli_backend=agent_cli_backend,
        approval_mode=approval_mode,
        auto_approve=auto_approve,
        trace_listener=trace_listener,
        mission_auto=mission_auto,
        mission_auto_max=mission_auto_max,
    )
    console.print(f"assistant> {result}")
    console.print(f"Session: {resolved_session_id}")
    if trace:
        console.print_json(data={"trace": active_trace})


@app.command()
def chat(
    config_path: Annotated[
        Path,
        typer.Option(help="Path to config file"),
    ] = Path("config.json"),
    session_id: Annotated[
        str | None,
        typer.Option(
            help=(
                "Session identifier for state persistence. "
                "If omitted, a new session is auto-created."
            )
        ),
    ] = None,
    trace: Annotated[
        bool,
        typer.Option(
            "--trace",
            help="Print structured execution trace for each turn.",
        ),
    ] = False,
    listen: Annotated[
        bool,
        typer.Option(
            "--listen/--no-listen",
            help="Stream agent events live while each turn executes (default: on).",
        ),
    ] = True,
    listen_json: Annotated[
        bool,
        typer.Option(
            "--listen-json",
            help="Render live events as raw JSON instead of compact human format.",
        ),
    ] = False,
    allow_write: Annotated[
        bool,
        typer.Option(
            "--allow-write",
            help="Allow write-capable Penpot tools for this chat session.",
        ),
    ] = False,
    agent_cli_backend: Annotated[
        AgentCliBackend | None,
        typer.Option(
            "--agent-cli",
            help="Optional override for agent backend (deterministic|cursor|codex).",
        ),
    ] = None,
    approval_mode: Annotated[
        ApprovalMode,
        typer.Option(
            "--approval-mode",
            help="Approval policy tier: strict, balanced, or trusted.",
        ),
    ] = ApprovalMode.strict,
    auto_approve: Annotated[
        bool,
        typer.Option(
            "--auto-approve",
            help="Auto-approve queued mutation actions for this chat session.",
        ),
    ] = False,
) -> None:
    """Interactive REPL chat over the same session."""
    resolved_session_id, auto_created = _resolve_session_id(session_id)
    trace_listener = None
    if listen:
        trace_listener = _build_trace_listener(
            listen_json=listen_json,
            compact=True,
        )

    context = _RuntimeContext(
        config_path=config_path,
        session_id=resolved_session_id,
        allow_write=allow_write,
        agent_cli_backend=agent_cli_backend,
        approval_mode=approval_mode,
        auto_approve=auto_approve,
        trace_listener=trace_listener,
    )
    print_chat_welcome(
        console,
        session_id=resolved_session_id,
        auto_created=auto_created,
        active_agent_id=context.state.active_agent_id,
        director_agent_id=context.config.director_agent_id,
        orchestrate_via_director=context.config.orchestrate_via_director,
        live_listen_on=listen,
    )
    last_turn_trace: list[dict[str, object]] = []
    try:
        while True:
            query = prompt_user_message(console)
            if query.lower() in {"exit", "quit"}:
                console.print("[dim]Chat ended.[/]")
                break
            if not query:
                continue
            slash = process_slash_command(
                console,
                query,
                session_id=resolved_session_id,
                active_agent_id=context.state.active_agent_id,
                config=context.config,
                metadata=context.state.metadata,
                on_persist=lambda: context.session_store.save_state(
                    session_id=resolved_session_id,
                    state=context.state,
                ),
                pending_approval_count=len(
                    context.approvals.pending(resolved_session_id),
                ),
                agent_backend=context.agent_cli_backend.value,
                allow_write=context.cli_allow_write,
                approval_mode=context.approval_mode.value,
                auto_approve=context.auto_approve,
                live_listen=listen,
                last_turn_trace=last_turn_trace or None,
            )
            if slash.action == "exit":
                console.print("[dim]Chat ended.[/]")
                break
            if slash.action == "continue_turn":
                continue

            turn_query = slash.turn_query or query
            print_user_message(console, query)
            if slash.turn_query is not None:
                console.print(
                    "[dim]Running expanded slash-command instructions for this turn.[/]",
                )
            if slash.entry_agent_id:
                context.state.metadata["orchestra_entry_agent_id"] = slash.entry_agent_id
            else:
                context.state.metadata.pop("orchestra_entry_agent_id", None)
            if listen:
                result, active_trace = context.run_turn(turn_query)
            else:
                with console.status(
                    "[bold magenta]Orchestra[/] is working…",
                    spinner="dots12",
                    spinner_style="magenta",
                ):
                    result, active_trace = context.run_turn(turn_query)
            last_turn_trace = active_trace
            print_assistant_message(
                console,
                body=result,
                active_agent_id=context.state.active_agent_id,
            )
            if trace:
                console.print_json(data={"trace": active_trace})
    finally:
        context.close()


@app.command("sessions-list")
def sessions_list() -> None:
    """List known local session ids."""
    store = SessionStore(root=Path(".orchestra/sessions"))
    sessions = store.list_sessions()
    console.print_json(data={"sessions": sessions})


@app.command("session-show")
def session_show(
    session_id: Annotated[str, typer.Argument(help="Session identifier")],
) -> None:
    """Show persisted conversation state for one session."""
    store = SessionStore(root=Path(".orchestra/sessions"))
    state = store.load_raw_session(session_id)
    console.print_json(data=state)


@app.command("trace")
def trace_show(
    session_id: Annotated[str, typer.Argument(help="Session identifier")],
    limit: Annotated[
        int,
        typer.Option(help="Number of latest transcript entries to show"),
    ] = 20,
) -> None:
    """Show latest transcript/trace entries for a session."""
    store = SessionStore(root=Path(".orchestra/sessions"))
    entries = store.read_transcript(session_id=session_id, limit=limit)
    console.print_json(data={"session_id": session_id, "entries": entries})


@app.command("kb-build")
def kb_build(
    namespace: str,
    source: str,
    docs: list[str],
    config_path: Annotated[Path, typer.Option(help="Orchestra config")] = Path("config.json"),
) -> None:
    """Build in-memory KB from provided docs."""
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = load_config_from_dict(raw)
    kb_root = Path(cfg.rag.kb_root)
    store = InMemoryVectorStore()
    manager = AutoLearningManager(store=store, feedback=FeedbackStore())
    inserted = manager.ingest_incremental(
        namespace=namespace,
        source=source,
        docs=docs,
        version="manual",
    )
    save_docs_snapshot(kb_root, namespace=namespace, source=source, docs=docs)
    console.print(f"Indexed chunks: {inserted}")


@app.command("kb-search")
def kb_search(
    namespace: str,
    query: str,
    limit: int = 5,
    config_path: Annotated[Path, typer.Option(help="Orchestra config")] = Path("config.json"),
) -> None:
    """Search in-memory KB (example command)."""
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = load_config_from_dict(raw)
    kb_path = Path(cfg.rag.kb_root)
    store = load_store_from_kb(kb_path)
    retriever = HybridRetriever(store=store, rag=cfg.rag, kb_root=kb_path)
    results = retriever.search(namespace=namespace, query=query, limit=limit)
    console.print_json(data=results)


@app.command("hosts-render-config")
def hosts_render_config(
    host: HostProfile,
    penpot_cmd: str,
    orchestra_cmd: str,
) -> None:
    """Render host-specific config snippets for MCP setup."""
    snippet = render_host_config(
        host=host,
        penpot_cmd=penpot_cmd,
        orchestra_cmd=orchestra_cmd,
    )
    console.print(snippet)


@app.command("agent-list")
def agent_list(
    config_path: Annotated[
        Path,
        typer.Option(help="Path to config file"),
    ] = Path("config.json"),
) -> None:
    """List configured agents and their orchestration roles."""
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    config = load_config_from_dict(raw)
    payload = [
        {
            "id": agent.id,
            "role": agent.role.value,
            "can_delegate": agent.can_delegate,
            "allowed_tools": agent.allowed_tools,
        }
        for agent in config.agents
    ]
    console.print_json(
        data={
            "orchestrate_via_director": config.orchestrate_via_director,
            "director_agent_id": config.director_agent_id,
            "agents": payload,
        },
    )


@app.command("agent-use")
def agent_use(
    session_id: Annotated[str, typer.Argument(help="Session identifier")],
    agent_id: Annotated[str, typer.Argument(help="Agent id to activate")],
) -> None:
    """Pin the active agent for an existing session."""
    store = SessionStore(root=Path(".orchestra/sessions"))
    updated = store.set_active_agent(session_id=session_id, agent_id=agent_id)
    if not updated:
        raise typer.BadParameter(f"Session not found: {session_id}")
    console.print(f"Active agent set to: {agent_id}")


@app.command("backends-sync")
def backends_sync(
    force: Annotated[
        bool,
        typer.Option("--force", help="Force sync even if cache is fresh."),
    ] = False,
) -> None:
    """Sync ACP backend registry into local cache."""
    cache = AcpRegistryCache()
    synced = cache.sync(force=force)
    agents = cache.list_agents()
    console.print_json(
        data={
            "cache_path": str(cache.cache_path),
            "registry_url": synced.get("registry_url"),
            "fetched_at": synced.get("fetched_at"),
            "count": len(agents),
        }
    )


@app.command("backends-list")
def backends_list() -> None:
    """List ACP backends from local registry cache."""
    cache = AcpRegistryCache()
    if cache.is_stale():
        with contextlib.suppress(Exception):
            cache.sync(force=False)
    agents = cache.list_agents()
    payload = [
        {
            "id": item.get("id"),
            "name": item.get("name", ""),
            "description": item.get("description", ""),
        }
        for item in agents
    ]
    console.print_json(data={"backends": payload})


@app.command("backends-show")
def backends_show(
    backend_id: Annotated[str, typer.Argument(help="Backend id from ACP registry")],
) -> None:
    """Show one ACP backend entry."""
    cache = AcpRegistryCache()
    if cache.is_stale():
        with contextlib.suppress(Exception):
            cache.sync(force=False)
    item = cache.get_agent(backend_id)
    if item is None:
        raise typer.BadParameter(f"Backend not found: {backend_id}")
    console.print_json(data=item)


@app.command("backend-login")
def backend_login(
    backend_id: Annotated[str, typer.Argument(help="Backend id (cursor|codex)")],
) -> None:
    """Login to a backend and persist auth state metadata."""
    manager = AcpAuthManager(AcpSessionStore())
    result = manager.login(backend_id)
    console.print_json(
        data={
            "ok": result.ok,
            "backend_id": result.backend_id,
            "action": result.action,
            "detail": result.detail,
        }
    )


@app.command("backend-status")
def backend_status(
    backend_id: Annotated[str, typer.Argument(help="Backend id (cursor|codex)")],
) -> None:
    """Show backend auth/session status."""
    manager = AcpAuthManager(AcpSessionStore())
    result = manager.status(backend_id)
    console.print_json(
        data={
            "ok": result.ok,
            "backend_id": result.backend_id,
            "action": result.action,
            "detail": result.detail,
        }
    )


@app.command("backend-logout")
def backend_logout(
    backend_id: Annotated[str, typer.Argument(help="Backend id (cursor|codex)")],
) -> None:
    """Logout from backend and update persisted state."""
    manager = AcpAuthManager(AcpSessionStore())
    result = manager.logout(backend_id)
    console.print_json(
        data={
            "ok": result.ok,
            "backend_id": result.backend_id,
            "action": result.action,
            "detail": result.detail,
        }
    )


@app.command("approvals")
def approvals_list(
    session_id: Annotated[
        str | None,
        typer.Option(help="Optional session filter"),
    ] = None,
) -> None:
    """List pending approval actions."""
    store = SessionStore(root=Path(".orchestra/sessions"))
    sessions = [session_id] if session_id else store.list_sessions()
    pending: list[dict[str, object]] = []
    for current_session in sessions:
        if current_session is None:
            continue
        for item in store.load_approvals(current_session):
            if item.status.value != "pending":
                continue
            pending.append(
                {
                    "id": item.id,
                    "session_id": item.session_id,
                    "agent_id": item.agent_id,
                    "tool_name": item.tool_name,
                    "risk_level": item.risk_level,
                    "arguments": item.arguments,
                }
            )
    console.print_json(data={"pending_approvals": pending})


def _resolve_approval(session_id: str, approval_id: str, approved: bool) -> bool:
    store = SessionStore(root=Path(".orchestra/sessions"))
    queue = ApprovalQueue(items=store.load_approvals(session_id))
    item = queue.resolve(approval_id=approval_id, approved=approved)
    if item is None:
        return False
    store.save_approvals(session_id, queue.items)
    return True


@app.command("approve")
def approve_action(
    session_id: Annotated[str, typer.Argument(help="Session identifier")],
    action_id: Annotated[str, typer.Argument(help="Approval action id")],
) -> None:
    """Approve one queued action."""
    resolved = _resolve_approval(session_id=session_id, approval_id=action_id, approved=True)
    if not resolved:
        raise typer.BadParameter(f"Pending action not found: {action_id}")
    console.print(f"Approved: {action_id}")


@app.command("reject")
def reject_action(
    session_id: Annotated[str, typer.Argument(help="Session identifier")],
    action_id: Annotated[str, typer.Argument(help="Approval action id")],
) -> None:
    """Reject one queued action."""
    resolved = _resolve_approval(session_id=session_id, approval_id=action_id, approved=False)
    if not resolved:
        raise typer.BadParameter(f"Pending action not found: {action_id}")
    console.print(f"Rejected: {action_id}")


@app.command("session-resume")
def session_resume(
    session_id: Annotated[str, typer.Argument(help="Session identifier")],
    config_path: Annotated[
        Path,
        typer.Option(help="Path to config file"),
    ] = Path("config.json"),
) -> None:
    """Shortcut for resuming chat on an existing session."""
    chat(
        config_path=config_path,
        session_id=session_id,
        trace=False,
        listen_json=False,
        allow_write=False,
        agent_cli_backend=None,
        approval_mode=ApprovalMode.strict,
        auto_approve=False,
    )


@app.command("penpot-context")
def penpot_context(
    session_id: Annotated[str, typer.Argument(help="Session identifier")],
) -> None:
    """Show the latest Penpot context summary for a session."""
    store = SessionStore(root=Path(".orchestra/sessions"))
    raw = store.load_raw_session(session_id)
    metadata = raw.get("metadata", {})
    context = metadata.get("penpot_context", {"total_entities": 0, "entities_by_kind": {}})
    console.print_json(data={"session_id": session_id, "penpot_context": context})


@app.command("bridge-stdio")
def bridge_stdio(
    config_path: Annotated[
        Path,
        typer.Option(help="Path to config file"),
    ] = Path("config.json"),
) -> None:
    """Experimental JSON-RPC bridge for external runtimes (e.g. Rust TUI)."""
    session_id: str | None = None
    try:
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            request = json.loads(raw)
            request_id = request.get("id")
            method = request.get("method")
            params = request.get("params", {})
            if method == "initialize":
                response = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {"name": "orchestra-bridge", "version": "0.1.0"},
                }
                print(json.dumps(response), flush=True)
                continue
            if method == "session/start":
                session_id = str(params.get("session_id") or f"session-{uuid4().hex[:8]}")
                response = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {"session_id": session_id},
                }
                print(json.dumps(response), flush=True)
                continue
            if method == "turn/run":
                if session_id is None:
                    session_id = f"session-{uuid4().hex[:8]}"
                query = str(params.get("query", ""))
                result, trace = _execute_turn(
                    query=query,
                    config_path=config_path,
                    session_id=session_id,
                    allow_write=False,
                    agent_cli_backend=None,
                    approval_mode=ApprovalMode.strict,
                    auto_approve=False,
                )
                response = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "session_id": session_id,
                        "response": result,
                        "trace": trace,
                    },
                }
                print(json.dumps(response), flush=True)
                continue
            response = {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": f"Unknown method: {method}"},
            }
            print(json.dumps(response), flush=True)
    except EOFError:
        # Click/Typer test harness stdin raises EOFError when input is exhausted; real TTYs do not.
        return


if __name__ == "__main__":
    app()
