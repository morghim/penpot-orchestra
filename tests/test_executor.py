from __future__ import annotations

from orchestra_config import AgentConfig, AppConfig, RetryConfig, load_config_from_dict
from orchestra_core import AgentRuntime
from orchestra_core.executors import DeterministicAgentExecutor
from orchestra_core.models import AgentState
from orchestra_mcp import PenpotMcpClient, ToolSpec
from orchestra_rag import HybridRetriever, InMemoryVectorStore
from orchestra_rag.types import DocumentChunk


class FakeTransport:
    async def list_tools(self) -> list[ToolSpec]:
        return [ToolSpec(name="get-current-page"), ToolSpec(name="get-selected-shapes")]

    async def call_tool(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
        return {"name": name, "arguments": arguments}


class FakeRemoteLikeTransport:
    async def list_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(name="high_level_overview"),
            ToolSpec(name="penpot_api_info"),
            ToolSpec(name="execute_code"),
        ]

    async def call_tool(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
        if name == "penpot_api_info":
            assert "type" in arguments
        if name == "execute_code":
            assert "code" in arguments
        return {"name": name, "ok": True}


def test_executor_uses_allowed_tools_and_rag() -> None:
    store = InMemoryVectorStore()
    store.upsert(
        DocumentChunk(
            id="p1",
            namespace="penpot",
            text="path tool and bezier nodes",
            source="docs",
        )
    )
    executor = DeterministicAgentExecutor(
        agent=AgentConfig(
            id="director",
            description="director",
            system_prompt="prompt",
            allowed_tools=[
                "get-current-page",
                "get-selected-shapes",
                "penpot_kb_search",
            ],
            can_delegate=True,
        ),
        penpot_client=PenpotMcpClient(FakeTransport(), RetryConfig()),
        retriever=HybridRetriever(store=store),
    )
    response = executor.run(
        "analyze current penpot project",
        AgentState(active_agent_id="director"),
    )
    assert "Analysis complete." in response
    assert "get-current-page" in response
    assert "penpot_kb_search" in response


def test_executor_uses_remote_penpot_tools_with_legacy_allowed_config() -> None:
    store = InMemoryVectorStore()
    executor = DeterministicAgentExecutor(
        agent=AgentConfig(
            id="director",
            description="director",
            system_prompt="prompt",
            allowed_tools=[
                "get-current-page",
                "get-selected-shapes",
                "design_styles_search",
            ],
            can_delegate=True,
        ),
        penpot_client=PenpotMcpClient(FakeRemoteLikeTransport(), RetryConfig()),
        retriever=HybridRetriever(store=store),
    )
    response = executor.run(
        "Audit all primary buttons and normalize corner radius to design token",
        AgentState(active_agent_id="director"),
    )
    assert "Analysis complete." in response
    assert "high_level_overview" in response
    assert "penpot_api_info" in response


class _EchoExecutor:
    def __init__(self, prefix: str) -> None:
        self.prefix = prefix

    def run(self, query: str, state: AgentState) -> str:
        return f"{self.prefix}:{query}"


def _delegation_config() -> AppConfig:
    return load_config_from_dict(
        {
            "host_profile": "cursor",
            "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
            "agents": [
                {
                    "id": "director",
                    "description": "Director",
                    "system_prompt": "Director prompt",
                    "allowed_tools": ["penpot_kb_search"],
                    "can_delegate": True,
                },
                {
                    "id": "helper",
                    "description": "Helper",
                    "system_prompt": "Helper prompt",
                    "allowed_tools": [],
                    "can_delegate": True,
                },
            ],
            "director_agent_id": "director",
        }
    )


def test_delegate_syntax_send_query_to_agent() -> None:
    cfg = _delegation_config()
    store = InMemoryVectorStore()
    director = DeterministicAgentExecutor(
        agent=cfg.agents[0],
        penpot_client=PenpotMcpClient(FakeTransport(), RetryConfig()),
        retriever=HybridRetriever(store=store),
        max_tool_calls=3,
    )
    rt = AgentRuntime(
        config=cfg,
        executors={"director": director, "helper": _EchoExecutor("H")},
    )
    director.runtime = rt
    state = AgentState(active_agent_id="director")
    out = director.run("delegate:helper:draw a chip", state)
    assert "H:draw a chip" in out


def test_pass_syntax_hands_off_and_runs_target() -> None:
    cfg = _delegation_config()
    store = InMemoryVectorStore()
    director = DeterministicAgentExecutor(
        agent=cfg.agents[0],
        penpot_client=PenpotMcpClient(FakeTransport(), RetryConfig()),
        retriever=HybridRetriever(store=store),
        max_tool_calls=3,
    )
    helper_det = DeterministicAgentExecutor(
        agent=cfg.agents[1],
        penpot_client=PenpotMcpClient(FakeTransport(), RetryConfig()),
        retriever=HybridRetriever(store=store),
        max_tool_calls=2,
    )
    rt = AgentRuntime(
        config=cfg,
        executors={"director": director, "helper": helper_det},
    )
    director.runtime = rt
    helper_det.runtime = rt
    state = AgentState(active_agent_id="director")
    out = director.run("pass:helper:just read project", state)
    assert state.active_agent_id == "helper"
    assert "Analysis complete." in out or "penpot_kb_search" in out


def test_heuristic_delegation_design_system_phrase() -> None:
    cfg = load_config_from_dict(
        {
            "host_profile": "cursor",
            "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
            "agents": [
                {
                    "id": "director",
                    "description": "Director",
                    "system_prompt": "Director prompt",
                    "allowed_tools": ["penpot_kb_search"],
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
    store = InMemoryVectorStore()
    director = DeterministicAgentExecutor(
        agent=cfg.agents[0],
        penpot_client=PenpotMcpClient(FakeTransport(), RetryConfig()),
        retriever=HybridRetriever(store=store),
        max_tool_calls=4,
    )
    rt = AgentRuntime(
        config=cfg,
        executors={"director": director, "designer": _EchoExecutor("D")},
    )
    director.runtime = rt
    state = AgentState(active_agent_id="director")
    out = director.run("Please refresh the design system tokens doc", state)
    assert "D:Please refresh the design system tokens doc" in out


def test_delegate_multi_syntax_calls_each_agent() -> None:
    cfg = load_config_from_dict(
        {
            "host_profile": "cursor",
            "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
            "agents": [
                {
                    "id": "director",
                    "description": "Director",
                    "system_prompt": "Director prompt",
                    "allowed_tools": ["penpot_kb_search"],
                    "can_delegate": True,
                },
                {
                    "id": "alpha",
                    "description": "Alpha",
                    "system_prompt": "Alpha prompt",
                    "allowed_tools": [],
                    "can_delegate": True,
                },
                {
                    "id": "beta",
                    "description": "Beta",
                    "system_prompt": "Beta prompt",
                    "allowed_tools": [],
                    "can_delegate": True,
                },
            ],
            "director_agent_id": "director",
        }
    )
    store = InMemoryVectorStore()
    director = DeterministicAgentExecutor(
        agent=cfg.agents[0],
        penpot_client=PenpotMcpClient(FakeTransport(), RetryConfig()),
        retriever=HybridRetriever(store=store),
        max_tool_calls=6,
    )
    rt = AgentRuntime(
        config=cfg,
        executors={
            "director": director,
            "alpha": _EchoExecutor("A"),
            "beta": _EchoExecutor("B"),
        },
    )
    director.runtime = rt
    state = AgentState(active_agent_id="director")
    out = director.run("delegate-multi:alpha,beta:shared brief", state)
    assert "A:shared brief" in out
    assert "B:shared brief" in out


def test_heuristic_multi_specialists_when_orchestrate_via_director() -> None:
    cfg = load_config_from_dict(
        {
            "host_profile": "cursor",
            "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
            "agents": [
                {
                    "id": "director",
                    "description": "Director",
                    "system_prompt": "Director prompt",
                    "allowed_tools": ["penpot_kb_search"],
                    "can_delegate": True,
                },
                {
                    "id": "designer",
                    "description": "Designer",
                    "system_prompt": "Designer prompt",
                    "allowed_tools": [],
                    "can_delegate": True,
                },
                {
                    "id": "drawer",
                    "description": "Drawer",
                    "system_prompt": "Drawer prompt",
                    "allowed_tools": [],
                    "can_delegate": True,
                },
            ],
            "director_agent_id": "director",
            "orchestrate_via_director": True,
        }
    )
    store = InMemoryVectorStore()
    director = DeterministicAgentExecutor(
        agent=cfg.agents[0],
        penpot_client=PenpotMcpClient(FakeTransport(), RetryConfig()),
        retriever=HybridRetriever(store=store),
        max_tool_calls=8,
    )
    rt = AgentRuntime(
        config=cfg,
        executors={
            "director": director,
            "designer": _EchoExecutor("D"),
            "drawer": _EchoExecutor("W"),
        },
    )
    director.runtime = rt
    state = AgentState(active_agent_id="director")
    query = "Refresh design system tokens and draw the login frame"
    out = director.run(query, state)
    assert f"D:{query}" in out
    assert f"W:{query}" in out
