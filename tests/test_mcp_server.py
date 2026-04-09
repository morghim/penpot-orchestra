from __future__ import annotations

from pathlib import Path

from orchestra_config import RagConfig
from orchestra_mcp import OrchestraMcpServer
from orchestra_mcp.stdio_main import build_orchestra_mcp_server, dispatch_orchestra_tool
from orchestra_rag import HybridRetriever, InMemoryVectorStore, load_store_from_kb


class FakeSearch:
    def search(self, namespace: str, query: str, limit: int = 5) -> list[dict[str, str]]:
        row = {
            "id": f"{namespace}-1",
            "text": query,
            "source": "fixture",
            "score": "1.0",
        }
        return [row][:limit]


class FakeStatus:
    def status(self) -> dict[str, str]:
        return {"active_agent": "director", "state": "idle"}


def test_search_endpoints_and_status() -> None:
    server = OrchestraMcpServer(search_service=FakeSearch(), runtime_state_provider=FakeStatus())
    assert server.penpot_kb_search("board")["results"][0]["id"] == "penpot-1"
    assert server.design_styles_search("brutalist")["results"][0]["id"] == "design-styles-1"
    assert server.project_context_search("button")["results"][0]["id"] == "project-context-1"
    assert server.orchestration_status()["active_agent"] == "director"


def test_project_kb_record_requires_retriever() -> None:
    server = OrchestraMcpServer(search_service=FakeSearch(), runtime_state_provider=FakeStatus())
    out = server.project_kb_record("project-context", "s", [{"text": "x"}])
    assert out["ok"] is False


def test_project_kb_record_with_retriever(tmp_path: Path) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    rag = RagConfig(allow_kb_writes=True, kb_write_namespaces=["project-context"])
    store = load_store_from_kb(kb)
    retriever = HybridRetriever(store=store, rag=rag, kb_root=kb)
    server = OrchestraMcpServer(
        search_service=FakeSearch(),
        runtime_state_provider=FakeStatus(),
        retriever=retriever,
    )
    out = server.project_kb_record(
        "project-context",
        "mcp",
        [{"text": "from mcp", "metadata": {"title": "t"}}],
    )
    assert out["ok"] is True
    assert (kb / "project-context-mcp.json").is_file()
    hits = retriever.search("project-context", "mcp", limit=5)
    assert len(hits) >= 1

    out2 = server.project_kb_record(
        "project-context",
        "mcp2",
        [{"text": "r"}],
        reason="manual-test",
    )
    assert out2.get("reason") == "manual-test"


def test_dispatch_unknown_tool() -> None:
    server = OrchestraMcpServer(search_service=FakeSearch(), runtime_state_provider=FakeStatus())
    try:
        dispatch_orchestra_tool(server, "nope", {})
    except ValueError as exc:
        assert "unknown tool" in str(exc).lower()
    else:
        raise AssertionError("expected ValueError")


def test_dispatch_project_kb_record_validation(tmp_path: Path) -> None:
    rag = RagConfig(allow_kb_writes=True)
    kb = tmp_path / "kb"
    kb.mkdir()
    retriever = HybridRetriever(store=InMemoryVectorStore(), rag=rag, kb_root=kb)
    server = OrchestraMcpServer(
        search_service=FakeSearch(),
        runtime_state_provider=FakeStatus(),
        retriever=retriever,
    )
    out = dispatch_orchestra_tool(
        server,
        "project_kb_record",
        {"namespace": "project-context", "source": "x", "chunks": "bad"},
    )
    assert out["ok"] is False


def test_build_orchestra_mcp_server_reads_config(tmp_path: Path) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    cfg = tmp_path / "config.json"
    cfg.write_text(
        '{"host_profile":"cursor","models":{"text_model":"x","image_model":"y","provider":"host-native"},'
        '"penpot_mcp":{"mode":"stdio","command":"c","args":[],"url":""},'
        '"retry":{"retries":1,"timeout_seconds":5},'
        '"policy":{"write_mode":"read_only","max_tool_calls_per_turn":3},'
        '"director_agent_id":"director",'
        '"agents":[{"id":"director","description":"d","system_prompt":"s","allowed_tools":[]}]}',
        encoding="utf-8",
    )
    server = build_orchestra_mcp_server(cfg)
    r = server.penpot_kb_search("q", limit=2)
    assert "results" in r
