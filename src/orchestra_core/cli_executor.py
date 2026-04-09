"""External agent CLI executor with deterministic fallback."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from orchestra_acp import AcpProtocolClient, resolve_backend_chain
from orchestra_config import AgentBackendConfig, AgentConfig
from orchestra_events import EventType, make_event

from .executors import DeterministicAgentExecutor
from .models import AgentState


def format_external_agent_prompt(system_prompt: str, user_query: str) -> str:
    """Prefix Orchestra agent system instructions for external CLI backends."""
    sp = system_prompt.strip()
    uq = user_query.strip()
    if not sp:
        return uq
    return f"## Orchestra agent instructions\n{sp}\n\n## User message\n{uq}"


class AgentCliBackend(StrEnum):
    """Supported external CLI agent backends."""

    deterministic = "deterministic"
    cursor = "cursor"
    codex = "codex"


@dataclass(slots=True)
class CliBackedAgentExecutor:
    """Runs external CLI agent and falls back to deterministic executor."""

    agent: AgentConfig
    backend: AgentCliBackend
    backend_config: AgentBackendConfig
    acp_client: AcpProtocolClient
    fallback: DeterministicAgentExecutor
    timeout_seconds: float = 120.0

    def run(self, query: str, state: AgentState) -> str:
        if self.backend is AgentCliBackend.deterministic and not self.backend_config.primary:
            return self.fallback.run(query, state)

        session_id = str(state.metadata.get("session_id", "session-unknown"))
        turn_id = str(state.metadata.get("turn_id", "turn-unknown"))

        def emit(name: str, payload: dict[str, object]) -> None:
            event = make_event(
                event_type=EventType.agent_stream_delta,
                session_id=session_id,
                turn_id=turn_id,
                actor_id=self.agent.id,
                payload={"event": name, **payload},
            )
            self.fallback.last_trace.append(event)
            if self.fallback.trace_listener is not None:
                self.fallback.trace_listener(event)

        requested_backend = None
        if self.backend is not AgentCliBackend.deterministic:
            requested_backend = self.backend.value
        chain = resolve_backend_chain(config=self.backend_config, requested=requested_backend)
        emit("external_agent_started", {"backend_chain": chain})
        external_query = format_external_agent_prompt(self.agent.system_prompt, query)
        client_result = self.acp_client.run(
            query=external_query,
            backend_chain=chain,
            strategy=self.backend_config.strategy,
            timeout_seconds=self.timeout_seconds,
            on_stream=lambda chunk: emit("external_agent_stream", {"chunk": chunk[:500]}),
        )
        state.metadata["backend_resolution"] = {
            "selected": client_result.selected.backend_id,
            "source": client_result.selected.source,
            "capabilities": sorted(client_result.selected.capabilities),
            "attempts": [
                {
                    "backend_id": attempt.backend_id,
                    "ok": attempt.ok,
                    "returncode": attempt.returncode,
                    "error": attempt.error,
                }
                for attempt in client_result.attempts
            ],
        }
        if client_result.ok and client_result.output:
            emit(
                "external_agent_completed",
                {
                    "backend": client_result.selected.backend_id,
                    "attempts": len(client_result.attempts),
                },
            )
            return client_result.output
        emit(
            "external_agent_failed",
            {
                "backend": client_result.selected.backend_id,
                "attempts": [
                    {
                        "backend_id": attempt.backend_id,
                        "ok": attempt.ok,
                        "returncode": attempt.returncode,
                        "error": attempt.error,
                    }
                    for attempt in client_result.attempts
                ],
            },
        )
        state.metadata.setdefault("backend_resolution", {})
        state.metadata["backend_resolution"]["fallback"] = "deterministic"
        return self.fallback.run(query, state)


def build_default_acp_client() -> AcpProtocolClient:
    """Build default ACP client with subprocess adapters."""
    from orchestra_acp.adapters import SubprocessAcpAdapter

    adapters = {
        "cursor": SubprocessAcpAdapter(
            backend_id="cursor",
            command_builder=lambda query: [
                "cursor-agent",
                "agent",
                "--print",
                "--output-format",
                "text",
                "--force",
                "--trust",
                "--workspace",
                ".",
                query,
            ],
        ),
        "codex": SubprocessAcpAdapter(
            backend_id="codex",
            command_builder=lambda query: ["codex", "exec", query],
        ),
    }
    return AcpProtocolClient(adapters=adapters)
