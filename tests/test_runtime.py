from __future__ import annotations

import pytest

from orchestra_config import load_config_from_dict
from orchestra_core import AgentRuntime
from orchestra_core.models import AgentState


class EchoAgent:
    def __init__(self, prefix: str) -> None:
        self.prefix = prefix

    def run(self, query: str, state: AgentState) -> str:
        return f"{self.prefix}:{query}:{state.delegation_depth}"


def runtime() -> AgentRuntime:
    config = load_config_from_dict(
        {
            "host_profile": "cursor",
            "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
            "agents": [
                {
                    "id": "director",
                    "description": "Director",
                    "system_prompt": "Director prompt",
                    "allowed_tools": [],
                    "can_delegate": True,
                },
                {
                    "id": "designer",
                    "description": "Designer",
                    "system_prompt": "Designer prompt",
                    "allowed_tools": [],
                    "can_delegate": True,
                },
            ],
            "director_agent_id": "director",
        }
    )
    return AgentRuntime(
        config=config,
        executors={"director": EchoAgent("d"), "designer": EchoAgent("s")},
    )


def test_create_state_uses_director() -> None:
    state = runtime().create_state()
    assert state.active_agent_id == "director"


def test_run_turn_appends_messages() -> None:
    rt = runtime()
    state = rt.create_state()
    result = rt.run_turn("hello", state)
    assert result.startswith("d:hello")
    assert len(state.messages) == 2


def test_send_query_to_agent_success() -> None:
    rt = runtime()
    result = rt.send_query_to_agent("designer", "draw button", rt.create_state())
    assert result.startswith("s:draw button")


def test_send_query_to_agent_enforces_depth() -> None:
    rt = runtime()
    state = rt.create_state()
    state.delegation_depth = rt.max_depth
    with pytest.raises(RecursionError):
        rt.send_query_to_agent("designer", "too deep", state)


def test_handoff_changes_active_agent() -> None:
    rt = runtime()
    state = rt.create_state()
    event = rt.pass_conversation_to_agent("designer", state)
    assert state.active_agent_id == "designer"
    assert event.payload == {"from": "director", "to": "designer"}


def test_missing_agent_raises() -> None:
    rt = runtime()
    with pytest.raises(KeyError):
        rt.send_query_to_agent("unknown", "q", rt.create_state())


def test_orchestrate_via_director_routes_through_director() -> None:
    config = load_config_from_dict(
        {
            "host_profile": "cursor",
            "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
            "agents": [
                {
                    "id": "director",
                    "description": "Director",
                    "system_prompt": "Director prompt",
                    "allowed_tools": [],
                    "can_delegate": True,
                },
                {
                    "id": "designer",
                    "description": "Designer",
                    "system_prompt": "Designer prompt",
                    "allowed_tools": [],
                    "can_delegate": True,
                },
            ],
            "director_agent_id": "director",
            "orchestrate_via_director": True,
        }
    )
    rt = AgentRuntime(
        config=config,
        executors={"director": EchoAgent("d"), "designer": EchoAgent("s")},
    )
    state = rt.create_state()
    rt.pass_conversation_to_agent("designer", state)
    assert state.active_agent_id == "designer"
    result = rt.run_turn("hello", state)
    assert result.startswith("d:hello")
    assert state.active_agent_id == "designer"


def test_orchestrate_via_director_skips_planner_trio() -> None:
    config = load_config_from_dict(
        {
            "host_profile": "cursor",
            "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
            "agents": [
                {
                    "id": "director",
                    "description": "Director",
                    "system_prompt": "Director prompt",
                    "allowed_tools": [],
                    "can_delegate": True,
                    "role": "director",
                },
                {
                    "id": "planner",
                    "description": "Planner",
                    "system_prompt": "Planner prompt",
                    "allowed_tools": [],
                    "can_delegate": True,
                    "role": "planner",
                },
                {
                    "id": "implementer",
                    "description": "Implementer",
                    "system_prompt": "Implementer prompt",
                    "allowed_tools": [],
                    "can_delegate": True,
                    "role": "implementer",
                },
                {
                    "id": "reviewer",
                    "description": "Reviewer",
                    "system_prompt": "Reviewer prompt",
                    "allowed_tools": [],
                    "can_delegate": True,
                    "role": "reviewer",
                },
            ],
            "director_agent_id": "director",
            "orchestrate_via_director": True,
        }
    )
    rt = AgentRuntime(
        config=config,
        executors={
            "director": EchoAgent("DIR"),
            "planner": EchoAgent("P"),
            "implementer": EchoAgent("I"),
            "reviewer": EchoAgent("R"),
        },
    )
    state = rt.create_state()
    result = rt.run_turn("ship it", state)
    assert result.startswith("DIR:ship it")
    assert state.active_agent_id == "director"
    assert "last_handoff" not in state.metadata


def test_run_turn_with_planner_implementer_reviewer_handoff() -> None:
    config = load_config_from_dict(
        {
            "host_profile": "cursor",
            "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
            "agents": [
                {
                    "id": "director",
                    "description": "Director",
                    "system_prompt": "Director prompt",
                    "allowed_tools": [],
                    "can_delegate": True,
                    "role": "director",
                },
                {
                    "id": "planner",
                    "description": "Planner",
                    "system_prompt": "Planner prompt",
                    "allowed_tools": [],
                    "can_delegate": True,
                    "role": "planner",
                },
                {
                    "id": "implementer",
                    "description": "Implementer",
                    "system_prompt": "Implementer prompt",
                    "allowed_tools": [],
                    "can_delegate": True,
                    "role": "implementer",
                },
                {
                    "id": "reviewer",
                    "description": "Reviewer",
                    "system_prompt": "Reviewer prompt",
                    "allowed_tools": [],
                    "can_delegate": True,
                    "role": "reviewer",
                },
            ],
            "director_agent_id": "director",
        }
    )
    rt = AgentRuntime(
        config=config,
        executors={
            "director": EchoAgent("director"),
            "planner": EchoAgent("analysis complete planner"),
            "implementer": EchoAgent("analysis complete implementer"),
            "reviewer": EchoAgent("analysis complete reviewer"),
        },
    )
    state = rt.create_state()
    result = rt.run_turn("ship it", state)
    assert "reviewer" in result
    assert state.active_agent_id == "reviewer"
    assert state.metadata["last_handoff"] == {"from": "director", "to": "reviewer"}
