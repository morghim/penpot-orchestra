"""Runtime entry-agent override used by learn/validate slash commands."""

from __future__ import annotations

from orchestra_config import load_config_from_dict
from orchestra_core.models import AgentState, MessageRole
from orchestra_core.runtime import AgentRuntime


class _FakeExec:
    def __init__(self, name: str) -> None:
        self.name = name

    def run(self, query: str, state: AgentState) -> str:  # noqa: ARG002
        return f"from-{self.name}"


def test_entry_agent_override_routes_to_specialist() -> None:
    raw = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "agents": [
            {
                "id": "director",
                "description": "d",
                "system_prompt": "pd",
                "allowed_tools": [],
            },
            {
                "id": "learner",
                "description": "l",
                "system_prompt": "pl",
                "allowed_tools": [],
            },
        ],
        "director_agent_id": "director",
        "orchestrate_via_director": True,
    }
    cfg = load_config_from_dict(raw)
    executors = {
        "director": _FakeExec("director"),
        "learner": _FakeExec("learner"),
    }
    rt = AgentRuntime(config=cfg, executors=executors)
    state = AgentState(active_agent_id="director")
    state.metadata["orchestra_entry_agent_id"] = "learner"
    out = rt.run_turn("hello", state)
    assert out == "from-learner"
    assert "orchestra_entry_agent_id" not in state.metadata
    assert len(state.messages) == 2
    assert state.messages[0].role == MessageRole.user
    assert state.messages[0].content == "hello"
    assert state.messages[1].role == MessageRole.assistant


def test_invalid_entry_override_falls_back_to_director() -> None:
    raw = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "agents": [
            {
                "id": "director",
                "description": "d",
                "system_prompt": "pd",
                "allowed_tools": [],
            },
        ],
        "director_agent_id": "director",
        "orchestrate_via_director": True,
    }
    cfg = load_config_from_dict(raw)
    executors = {"director": _FakeExec("director")}
    rt = AgentRuntime(config=cfg, executors=executors)
    state = AgentState(active_agent_id="director")
    state.metadata["orchestra_entry_agent_id"] = "missing"
    out = rt.run_turn("hello", state)
    assert out == "from-director"
    assert "orchestra_entry_agent_id" not in state.metadata
