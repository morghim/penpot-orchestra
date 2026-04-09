"""Agent runtime and controlled handoff logic."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from orchestra_config import AppConfig
from orchestra_orchestrator import AgentOutput, AgentRole, resolve_conflict

from .models import AgentState, AuditEvent, Message, MessageRole


class AgentExecutor(Protocol):
    """Executor contract implemented by each agent adapter."""

    def run(self, query: str, state: AgentState) -> str:
        """Run the query and return the answer."""


@dataclass(slots=True)
class AgentRuntime:
    """Coordinates query execution and cross-agent handoffs."""

    config: AppConfig
    executors: Mapping[str, AgentExecutor]
    max_depth: int = 4

    def _assert_agent_available(self, agent_id: str) -> None:
        if agent_id not in self.executors:
            raise KeyError(f"Agent '{agent_id}' is not registered")

    def create_state(self) -> AgentState:
        """Create fresh runtime state with the configured director."""
        return AgentState(active_agent_id=self.config.director_agent_id)

    def send_query_to_agent(self, agent_id: str, query: str, state: AgentState) -> str:
        """Delegate a query without switching the active agent."""
        self._assert_agent_available(agent_id)
        if state.delegation_depth >= self.max_depth:
            raise RecursionError("Delegation depth exceeded")
        delegated_state = AgentState(
            active_agent_id=agent_id,
            messages=list(state.messages),
            delegation_depth=state.delegation_depth + 1,
        )
        return self.executors[agent_id].run(query, delegated_state)

    def pass_conversation_to_agent(self, agent_id: str, state: AgentState) -> AuditEvent:
        """Move active ownership to another agent."""
        self._assert_agent_available(agent_id)
        previous = state.active_agent_id
        state.active_agent_id = agent_id
        return AuditEvent(event="handoff", payload={"from": previous, "to": agent_id})

    def _entry_agent_id(self, state: AgentState) -> str:
        """Executor that receives the user message for this turn."""
        raw_override = state.metadata.get("orchestra_entry_agent_id")
        if isinstance(raw_override, str):
            oid = raw_override.strip()
            if oid and oid in self.executors:
                return oid
        if self.config.orchestrate_via_director:
            return self.config.director_agent_id
        return state.active_agent_id

    def run_turn(self, user_query: str, state: AgentState) -> str:
        """Run one user turn on the currently active agent."""
        self._assert_agent_available(state.active_agent_id)
        if self.config.orchestrate_via_director:
            self._assert_agent_available(self.config.director_agent_id)
        state.metadata.pop("handoff_depth", None)
        state.messages.append(Message(role=MessageRole.user, content=user_query))
        try:
            result = self._run_with_handoff_policy(user_query, state)
            state.messages.append(Message(role=MessageRole.assistant, content=result))
            return result
        finally:
            state.metadata.pop("orchestra_entry_agent_id", None)

    def _run_with_handoff_policy(self, user_query: str, state: AgentState) -> str:
        role_by_agent = {agent.id: AgentRole(agent.role.value) for agent in self.config.agents}
        planner_id = next(
            (agent.id for agent in self.config.agents if agent.role.value == "planner"),
            None,
        )
        implementer_id = next(
            (agent.id for agent in self.config.agents if agent.role.value == "implementer"),
            None,
        )
        reviewer_id = next(
            (agent.id for agent in self.config.agents if agent.role.value == "reviewer"),
            None,
        )
        trio = planner_id and implementer_id and reviewer_id
        if trio and not self.config.orchestrate_via_director:
            assert planner_id is not None
            assert implementer_id is not None
            assert reviewer_id is not None
            outputs: list[AgentOutput] = []
            for agent_id in (planner_id, implementer_id, reviewer_id):
                answer = self.send_query_to_agent(agent_id, user_query, state)
                outputs.append(
                    AgentOutput(
                        agent_id=agent_id,
                        role=role_by_agent[agent_id],
                        response=answer,
                        confidence=self._estimate_confidence(answer),
                    )
                )
            selected = resolve_conflict(outputs)
            if selected is None:
                return self.executors[self._entry_agent_id(state)].run(user_query, state)
            handoff = self.pass_conversation_to_agent(selected.agent_id, state)
            state.metadata["last_handoff"] = handoff.payload
            return selected.response

        return self.executors[self._entry_agent_id(state)].run(user_query, state)

    @staticmethod
    def _estimate_confidence(answer: str) -> float:
        lowered = answer.lower()
        if "error" in lowered or "blocked" in lowered:
            return 0.25
        if "analysis complete" in lowered:
            return 0.8
        return 0.55
