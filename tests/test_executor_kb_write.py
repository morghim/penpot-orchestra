from __future__ import annotations

from pathlib import Path

from orchestra_config import AgentConfig, RagConfig, RetryConfig
from orchestra_core.executors import DeterministicAgentExecutor
from orchestra_core.models import AgentState
from orchestra_mcp import PenpotMcpClient, ToolSpec
from orchestra_rag import HybridRetriever, load_store_from_kb


class _NoPenpotTransport:
    async def list_tools(self) -> list[ToolSpec]:
        return []

    async def call_tool(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
        return {"name": name}


def test_executor_kb_write_blocked_without_flag(tmp_path: Path) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    rag = RagConfig(allow_kb_writes=False, kb_write_namespaces=["project-context"])
    retriever = HybridRetriever(store=load_store_from_kb(kb), rag=rag, kb_root=kb)
    ex = DeterministicAgentExecutor(
        agent=AgentConfig(
            id="director",
            description="d",
            system_prompt="s",
            allowed_tools=["project_kb_record"],
            can_delegate=False,
        ),
        penpot_client=PenpotMcpClient(_NoPenpotTransport(), RetryConfig()),
        retriever=retriever,
        write_mode="allow",
        max_tool_calls=4,
    )
    out = ex.run(
        "save to knowledge base: secret fact",
        AgentState(active_agent_id="director"),
    )
    assert "allow_kb_writes is false" in out


def test_executor_kb_write_blocked_read_only(tmp_path: Path) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    rag = RagConfig(allow_kb_writes=True)
    retriever = HybridRetriever(store=load_store_from_kb(kb), rag=rag, kb_root=kb)
    ex = DeterministicAgentExecutor(
        agent=AgentConfig(
            id="director",
            description="d",
            system_prompt="s",
            allowed_tools=["project_kb_record"],
            can_delegate=False,
        ),
        penpot_client=PenpotMcpClient(_NoPenpotTransport(), RetryConfig()),
        retriever=retriever,
        write_mode="read_only",
        max_tool_calls=4,
    )
    out = ex.run(
        "save to knowledge base: should not land",
        AgentState(active_agent_id="director"),
    )
    assert "write_mode allow" in out


def test_executor_kb_write_happy_path(tmp_path: Path) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    rag = RagConfig(allow_kb_writes=True, kb_write_namespaces=["project-context"])
    retriever = HybridRetriever(store=load_store_from_kb(kb), rag=rag, kb_root=kb)
    ex = DeterministicAgentExecutor(
        agent=AgentConfig(
            id="director",
            description="d",
            system_prompt="s",
            allowed_tools=["project_kb_record", "project_context_search"],
            can_delegate=False,
        ),
        penpot_client=PenpotMcpClient(_NoPenpotTransport(), RetryConfig()),
        retriever=retriever,
        write_mode="allow",
        max_tool_calls=4,
    )
    out = ex.run(
        "save to knowledge base: foundations page uses 8px grid",
        AgentState(active_agent_id="director"),
    )
    assert "wrote 1 chunk" in out
    assert (kb / "project-context-captured.json").is_file()
    hits = retriever.search("project-context", "grid", limit=5)
    assert len(hits) >= 1


def test_hybrid_retriever_reload_from_disk(tmp_path: Path) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "penpot-docs.json").write_text(
        '{"namespace":"penpot","source":"docs","docs":["alpha beta"]}\n',
        encoding="utf-8",
    )
    r = HybridRetriever(store=load_store_from_kb(kb), rag=RagConfig(), kb_root=kb)
    assert len(r.search("penpot", "beta", limit=3)) >= 1
    (kb / "penpot-docs.json").write_text(
        '{"namespace":"penpot","source":"docs","docs":["gamma delta"]}\n',
        encoding="utf-8",
    )
    assert len(r.search("penpot", "gamma", limit=3)) == 0
    r.reload_from_disk()
    assert len(r.search("penpot", "gamma", limit=3)) >= 1
