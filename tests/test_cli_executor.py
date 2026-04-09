from __future__ import annotations

from orchestra_acp.client import AcpAttempt, AcpClientResult
from orchestra_acp.resolver import ResolvedBackend
from orchestra_config import AgentBackendConfig, AgentConfig, RetryConfig
from orchestra_core import AgentCliBackend, CliBackedAgentExecutor, DeterministicAgentExecutor
from orchestra_core.cli_executor import format_external_agent_prompt
from orchestra_core.models import AgentState
from orchestra_mcp import PenpotMcpClient, ToolSpec
from orchestra_rag import HybridRetriever, InMemoryVectorStore


class FakeTransport:
    async def list_tools(self) -> list[ToolSpec]:
        return []

    async def call_tool(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
        return {"name": name, "arguments": arguments}


def _fallback_executor() -> DeterministicAgentExecutor:
    return DeterministicAgentExecutor(
        agent=AgentConfig(
            id="director",
            description="director",
            system_prompt="prompt",
            allowed_tools=["penpot_kb_search"],
            can_delegate=True,
        ),
        penpot_client=PenpotMcpClient(FakeTransport(), RetryConfig()),
        retriever=HybridRetriever(store=InMemoryVectorStore()),
    )


def test_format_external_agent_prompt() -> None:
    out = format_external_agent_prompt("Be helpful.", "Hello")
    assert "## Orchestra agent instructions" in out
    assert "Be helpful." in out
    assert "## User message" in out
    assert "Hello" in out
    assert format_external_agent_prompt("", "only user") == "only user"
    assert format_external_agent_prompt("  ", "x") == "x"


def test_cli_backed_executor_passes_system_prompt_to_acp_client() -> None:
    captured: list[str] = []

    class _CapturingClient:
        def run(self, **kwargs):  # type: ignore[no-untyped-def]
            captured.append(str(kwargs.get("query", "")))
            return AcpClientResult(
                ok=True,
                output="ok",
                selected=ResolvedBackend(
                    backend_id="cursor",
                    source="config-chain",
                    capabilities=set(),
                    metadata={},
                ),
                attempts=[
                    AcpAttempt(
                        backend_id="cursor",
                        ok=True,
                        returncode=0,
                        error="",
                    )
                ],
            )

    agent = AgentConfig(
        id="director",
        description="director",
        system_prompt="You are Orchestra test persona.",
        allowed_tools=["penpot_kb_search"],
        can_delegate=True,
    )
    fallback = DeterministicAgentExecutor(
        agent=agent,
        penpot_client=PenpotMcpClient(FakeTransport(), RetryConfig()),
        retriever=HybridRetriever(store=InMemoryVectorStore()),
    )
    executor = CliBackedAgentExecutor(
        agent=agent,
        backend=AgentCliBackend.cursor,
        backend_config=AgentBackendConfig(primary="cursor", fallbacks=[]),
        acp_client=_CapturingClient(),
        fallback=fallback,
    )
    executor.run("User asks this.", AgentState(active_agent_id="director"))
    assert len(captured) == 1
    assert "You are Orchestra test persona." in captured[0]
    assert "User asks this." in captured[0]


def test_cli_backed_executor_uses_external_output(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    del monkeypatch
    fallback = _fallback_executor()
    acp_client = _fake_acp_client(ok=True, output="external answer")
    executor = CliBackedAgentExecutor(
        agent=fallback.agent,
        backend=AgentCliBackend.cursor,
        backend_config=AgentBackendConfig(primary="cursor", fallbacks=["codex"]),
        acp_client=acp_client,
        fallback=fallback,
    )
    result = executor.run("hello", AgentState(active_agent_id="director"))
    assert result == "external answer"


def test_cli_backed_executor_falls_back_on_external_error(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    del monkeypatch
    fallback = _fallback_executor()
    acp_client = _fake_acp_client(ok=False, output="")
    executor = CliBackedAgentExecutor(
        agent=fallback.agent,
        backend=AgentCliBackend.codex,
        backend_config=AgentBackendConfig(primary="codex", fallbacks=[]),
        acp_client=acp_client,
        fallback=fallback,
    )
    result = executor.run("hello", AgentState(active_agent_id="director"))
    assert "No actionable tools were available" in result or "Analysis complete." in result


def _fake_acp_client(ok: bool, output: str):  # type: ignore[no-untyped-def]
    class _Client:
        def run(self, **kwargs):  # type: ignore[no-untyped-def]
            del kwargs
            return AcpClientResult(
                ok=ok,
                output=output,
                selected=ResolvedBackend(
                    backend_id="cursor",
                    source="config-chain",
                    capabilities={"streaming"},
                    metadata={},
                ),
                attempts=[
                    AcpAttempt(
                        backend_id="cursor",
                        ok=ok,
                        returncode=0 if ok else 1,
                        error="",
                    )
                ],
            )

    return _Client()
