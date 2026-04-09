from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from orchestra_config import AgentConfig, RagConfig, RetryConfig
from orchestra_core.executors import DeterministicAgentExecutor
from orchestra_core.models import AgentState
from orchestra_mcp import PenpotMcpClient, ToolSpec
from orchestra_rag import HybridRetriever, KbAppendResult, load_store_from_kb


class _NoPenpotTransport:
    async def list_tools(self) -> list[ToolSpec]:
        return []

    async def call_tool(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
        return {"name": name}


def _kb_executor(tmp_path: Path, **rag_kw: object) -> DeterministicAgentExecutor:
    kb = tmp_path / "kb"
    kb.mkdir()
    rag = RagConfig(allow_kb_writes=True, kb_write_namespaces=["project-context"], **rag_kw)
    retriever = HybridRetriever(store=load_store_from_kb(kb), rag=rag, kb_root=kb)
    return DeterministicAgentExecutor(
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


def test_kb_write_append_failure_emits_trace(tmp_path: Path) -> None:
    ex = _kb_executor(tmp_path)
    with patch(
        "orchestra_core.executors.append_chunks_to_kb_file",
        return_value=KbAppendResult(ok=False, error="disk full"),
    ):
        out = ex.run(
            "save to knowledge base: some text",
            AgentState(active_agent_id="director"),
        )
    assert "disk full" in out
    assert any(
        isinstance(e.get("payload"), dict) and e["payload"].get("event") == "tool_kb_write_failed"
        for e in ex.last_trace
    )


def test_kb_write_empty_chunks_via_plan_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ex = _kb_executor(tmp_path)
    orig = DeterministicAgentExecutor._plan_tools

    def _inject(self, query: str, available: set[str], state: AgentState):
        planned = orig(self, query, available, state)
        planned[:] = [
            (
                "project-kb-record",
                {"namespace": "project-context", "source": "t", "chunks": []},
            )
        ]
        return planned

    monkeypatch.setattr(DeterministicAgentExecutor, "_plan_tools", _inject)
    out = ex.run("x", AgentState(active_agent_id="director"))
    assert "missing or empty chunks" in out


def test_kb_write_non_object_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ex = _kb_executor(tmp_path)
    orig = DeterministicAgentExecutor._plan_tools

    def _inject(self, query: str, available: set[str], state: AgentState):
        planned = orig(self, query, available, state)
        planned[:] = [
            (
                "project-kb-record",
                {
                    "namespace": "project-context",
                    "source": "t",
                    "chunks": [{"text": "a"}, "bad"],
                },
            )
        ]
        return planned

    monkeypatch.setattr(DeterministicAgentExecutor, "_plan_tools", _inject)
    out = ex.run("x", AgentState(active_agent_id="director"))
    assert "chunks must be objects" in out


def test_kb_write_disabled_branch_in_handler(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    rag = RagConfig(allow_kb_writes=False)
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

    def _inject(self, query: str, available: set[str], state: AgentState):
        return [
            (
                "project-kb-record",
                {
                    "namespace": "project-context",
                    "source": "t",
                    "chunks": [{"text": "z"}],
                },
            )
        ]

    monkeypatch.setattr(DeterministicAgentExecutor, "_plan_tools", _inject)
    out = ex.run("x", AgentState(active_agent_id="director"))
    assert "allow_kb_writes is false" in out
