from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from orchestra_mcp.server import OrchestraMcpServer
from orchestra_mcp.stdio_main import (
    LazyOrchestraMcp,
    StdioTransportMode,
    _read_message,
    _write_message,
    build_orchestra_mcp_server,
    dispatch_orchestra_tool,
    handle_mcp_request,
    main,
    run_stdio_session,
)


class _FakeSearch:
    def search(self, namespace: str, query: str, limit: int = 5) -> list[dict[str, str]]:
        return [{"id": "1", "text": query, "source": "s", "score": "1"}]


class _FakeStatus:
    def status(self) -> dict[str, str]:
        return {"ok": "1"}


@pytest.fixture
def fake_server() -> OrchestraMcpServer:
    return OrchestraMcpServer(search_service=_FakeSearch(), runtime_state_provider=_FakeStatus())


def test_handle_mcp_notification_no_response(fake_server: OrchestraMcpServer) -> None:
    assert handle_mcp_request(fake_server, {"method": "x"}) is None


def test_handle_mcp_initialize(fake_server: OrchestraMcpServer) -> None:
    r = handle_mcp_request(
        fake_server,
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
    )
    assert r is not None and "result" in r and r["id"] == 1


def test_handle_mcp_tools_list(fake_server: OrchestraMcpServer) -> None:
    r = handle_mcp_request(fake_server, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert r is not None
    tools = r["result"]["tools"]
    names = {t["name"] for t in tools}
    assert "project_kb_record" in names


def test_handle_mcp_tools_call_search(fake_server: OrchestraMcpServer) -> None:
    r = handle_mcp_request(
        fake_server,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "penpot_kb_search", "arguments": {"query": "q", "limit": 2}},
        },
    )
    assert r is not None and "result" in r


def test_handle_mcp_tools_call_unknown_tool(fake_server: OrchestraMcpServer) -> None:
    r = handle_mcp_request(
        fake_server,
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "nope", "arguments": {}},
        },
    )
    assert r is not None and "error" in r


def test_handle_mcp_unknown_method(fake_server: OrchestraMcpServer) -> None:
    r = handle_mcp_request(
        fake_server,
        {"jsonrpc": "2.0", "id": 5, "method": "foo/bar"},
    )
    assert r is not None and r.get("error", {}).get("code") == -32601


def test_dispatch_penpot_kb_search(fake_server: OrchestraMcpServer) -> None:
    out = dispatch_orchestra_tool(
        fake_server,
        "penpot_kb_search",
        {"query": "x", "limit": 1},
    )
    assert "results" in out


def test_dispatch_orchestration_status(fake_server: OrchestraMcpServer) -> None:
    out = dispatch_orchestra_tool(fake_server, "orchestration_status", {})
    assert out.get("ok") == "1"


def test_dispatch_design_styles_search(fake_server: OrchestraMcpServer) -> None:
    out = dispatch_orchestra_tool(
        fake_server,
        "design_styles_search",
        {"query": "palette", "limit": 3},
    )
    assert "results" in out


def test_dispatch_project_context_search(fake_server: OrchestraMcpServer) -> None:
    out = dispatch_orchestra_tool(
        fake_server,
        "project_context_search",
        {"query": "ctx", "limit": 2},
    )
    assert "results" in out


def test_build_server_orchestration_status(tmp_path: Path) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    cfg = tmp_path / "config.json"
    cfg.write_text(
        '{"host_profile":"cursor","models":{"text_model":"x","image_model":"y","provider":"host-native"},'
        '"penpot_mcp":{"mode":"stdio","command":"c","args":[],"url":""},'
        '"director_agent_id":"director",'
        '"agents":[{"id":"director","description":"d","system_prompt":"s","allowed_tools":[]}]}',
        encoding="utf-8",
    )
    server = build_orchestra_mcp_server(cfg)
    st = server.orchestration_status()
    assert st.get("service") == "orchestra-mcp"


def test_read_message_roundtrip() -> None:
    payload = {"jsonrpc": "2.0", "id": 9, "method": "x"}
    body = io.BytesIO()
    raw = io.TextIOWrapper(body, encoding="utf-8", newline="\n")
    encoded = __import__("json").dumps(payload).encode("utf-8")
    body.write(f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii") + encoded)
    body.seek(0)
    mode = StdioTransportMode()
    got = _read_message(raw, mode)
    assert got["id"] == 9
    assert mode.kind == "content_length"


def test_read_message_eof() -> None:
    empty = io.BytesIO()
    raw = io.TextIOWrapper(empty, encoding="utf-8")
    with pytest.raises(EOFError):
        _read_message(raw, StdioTransportMode())


def test_read_message_missing_content_length() -> None:
    bio = io.BytesIO(b"\r\n")
    raw = io.TextIOWrapper(bio, encoding="utf-8")
    with pytest.raises(RuntimeError, match="Content-Length"):
        _read_message(raw, StdioTransportMode())


def test_read_message_rejects_non_object_json() -> None:
    body = io.BytesIO()
    raw = io.TextIOWrapper(body, encoding="utf-8", newline="\n")
    inner = json.dumps([1, 2, 3]).encode("utf-8")
    body.write(f"Content-Length: {len(inner)}\r\n\r\n".encode("ascii") + inner)
    body.seek(0)
    with pytest.raises(ValueError, match="JSON object"):
        _read_message(raw, StdioTransportMode())


def test_read_message_ndjson_line() -> None:
    payload = {"jsonrpc": "2.0", "id": 7, "method": "ping"}
    line = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    body = io.BytesIO(line)
    raw = io.TextIOWrapper(body, encoding="utf-8", newline="\n")
    mode = StdioTransportMode()
    got = _read_message(raw, mode)
    assert got["id"] == 7
    assert mode.kind == "ndjson"


def test_write_message_writes_json() -> None:
    out = io.BytesIO()
    tw = io.TextIOWrapper(out, encoding="utf-8", newline="\n")
    _write_message(tw, {"a": 1}, StdioTransportMode())
    tw.flush()
    out.seek(0)
    data = out.getvalue()
    assert data.startswith(b"Content-Length:")
    assert b'"a":1' in data


def test_write_message_ndjson() -> None:
    out = io.BytesIO()
    tw = io.TextIOWrapper(out, encoding="utf-8", newline="\n")
    mode = StdioTransportMode()
    mode.kind = "ndjson"
    _write_message(tw, {"b": 2}, mode)
    tw.flush()
    out.seek(0)
    data = out.getvalue()
    assert data == b'{"b":2}\n'


def test_run_stdio_session_stops_on_eof(
    fake_server: OrchestraMcpServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def _read(_s: object, _m: object) -> dict:
        calls.append(1)
        if len(calls) == 1:
            return {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
        raise EOFError

    written: list[dict] = []

    def _write(_s: object, payload: dict, _m: object) -> None:
        written.append(payload)

    monkeypatch.setattr("orchestra_mcp.stdio_main._read_message", _read)
    monkeypatch.setattr("orchestra_mcp.stdio_main._write_message", _write)
    run_stdio_session(fake_server, stdin=MagicMock(), stdout=MagicMock())
    assert len(written) == 1


def test_run_stdio_skips_notification(
    fake_server: OrchestraMcpServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    n = 0

    def _read(_s: object, _m: object) -> dict:
        nonlocal n
        n += 1
        if n == 1:
            return {"method": "notifications/initialized"}
        raise EOFError

    written: list[dict] = []

    def _write(_s: object, payload: dict, _m: object) -> None:
        written.append(payload)

    monkeypatch.setattr("orchestra_mcp.stdio_main._read_message", _read)
    monkeypatch.setattr("orchestra_mcp.stdio_main._write_message", _write)
    run_stdio_session(fake_server, stdin=MagicMock(), stdout=MagicMock())
    assert written == []


def test_dispatch_project_kb_record_filters_non_dict_chunks(
    fake_server: OrchestraMcpServer,
    tmp_path: Path,
) -> None:
    from orchestra_config import RagConfig
    from orchestra_rag import HybridRetriever, InMemoryVectorStore

    kb = tmp_path / "kb"
    kb.mkdir()
    rag = RagConfig(allow_kb_writes=True)
    retriever = HybridRetriever(store=InMemoryVectorStore(), rag=rag, kb_root=kb)
    srv = OrchestraMcpServer(
        search_service=fake_server.search_service,
        runtime_state_provider=fake_server.runtime_state_provider,
        retriever=retriever,
    )
    out = dispatch_orchestra_tool(
        srv,
        "project_kb_record",
        {
            "namespace": "project-context",
            "source": "mix",
            "chunks": [{"text": "keep"}, 99, {"text": "also"}],
        },
    )
    assert out.get("ok") is True


def test_module_stdio_main_exits_on_eof(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    kb = tmp_path / "kb"
    kb.mkdir()
    cfg = tmp_path / "config.json"
    cfg.write_text(
        '{"host_profile":"cursor","models":{"text_model":"x","image_model":"y","provider":"host-native"},'
        '"penpot_mcp":{"mode":"stdio","command":"c","args":[],"url":""},'
        '"director_agent_id":"director",'
        '"agents":[{"id":"director","description":"d","system_prompt":"s","allowed_tools":[]}]}',
        encoding="utf-8",
    )
    env = {**os.environ, "ORCHESTRA_CONFIG_PATH": str(cfg), "PYTHONPATH": str(repo / "src")}
    proc = subprocess.run(
        [sys.executable, "-m", "orchestra_mcp.stdio_main"],
        input=b"",
        capture_output=True,
        cwd=str(repo),
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0


def test_main_builds_server(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    cfg = tmp_path / "config.json"
    cfg.write_text(
        '{"host_profile":"cursor","models":{"text_model":"x","image_model":"y","provider":"host-native"},'
        '"penpot_mcp":{"mode":"stdio","command":"c","args":[],"url":""},'
        '"director_agent_id":"director",'
        '"agents":[{"id":"director","description":"d","system_prompt":"s","allowed_tools":[]}]}',
        encoding="utf-8",
    )
    monkeypatch.setenv("ORCHESTRA_CONFIG_PATH", str(cfg))
    called: list[str] = []
    received_ctx: list[object] = []

    def _fake_run(ctx: object) -> None:
        called.append("run")
        received_ctx.append(ctx)

    monkeypatch.setattr("orchestra_mcp.stdio_main.run_stdio_session", _fake_run)
    main()
    assert called == ["run"]
    assert len(received_ctx) == 1 and isinstance(received_ctx[0], LazyOrchestraMcp)


def test_lazy_mcp_handshake_skips_kb_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    cfg = tmp_path / "config.json"
    cfg.write_text(
        '{"host_profile":"cursor","models":{"text_model":"x","image_model":"y","provider":"host-native"},'
        '"penpot_mcp":{"mode":"stdio","command":"c","args":[],"url":""},'
        '"director_agent_id":"director",'
        '"agents":[{"id":"director","description":"d","system_prompt":"s","allowed_tools":[]}]}',
        encoding="utf-8",
    )
    builds: list[int] = []

    def _counting_build(path: Path) -> OrchestraMcpServer:
        builds.append(1)
        return build_orchestra_mcp_server(path)

    lazy = LazyOrchestraMcp(config_path=cfg)
    import orchestra_mcp.stdio_main as sm

    monkeypatch.setattr(sm, "build_orchestra_mcp_server", _counting_build)
    hi = handle_mcp_request(lazy, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert hi is not None and hi.get("result")
    assert builds == []
    tl = handle_mcp_request(lazy, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert tl is not None and tl.get("result", {}).get("tools")
    assert builds == []
    r = handle_mcp_request(
        lazy,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "orchestration_status", "arguments": {}},
        },
    )
    assert r is not None and "result" in r
    assert builds == []
    r2 = handle_mcp_request(
        lazy,
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "penpot_kb_search", "arguments": {"query": "q", "limit": 1}},
        },
    )
    assert r2 is not None and "result" in r2
    assert builds == [1]
    r3 = handle_mcp_request(
        lazy,
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "penpot_kb_search", "arguments": {"query": "q2", "limit": 1}},
        },
    )
    assert r3 is not None and "result" in r3
    assert builds == [1]


def test_official_mcp_python_sdk_stdio_connects(tmp_path: Path) -> None:
    """modelcontextprotocol/python-sdk speaks NDJSON on stdio; orchestra-mcp must mirror framing."""
    pytest.importorskip("mcp")
    import anyio
    from mcp import ClientSession, StdioServerParameters, stdio_client

    kb = tmp_path / "kb"
    kb.mkdir()
    cfg = tmp_path / "config.json"
    cfg.write_text(
        '{"host_profile":"cursor","models":{"text_model":"x","image_model":"y","provider":"host-native"},'
        '"penpot_mcp":{"mode":"stdio","command":"c","args":[],"url":""},'
        '"director_agent_id":"director",'
        '"agents":[{"id":"director","description":"d","system_prompt":"s","allowed_tools":[]}]}',
        encoding="utf-8",
    )
    repo = Path(__file__).resolve().parents[1]

    async def run() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "orchestra_mcp.stdio_main"],
            cwd=str(repo),
            env={
                "ORCHESTRA_CONFIG_PATH": str(cfg),
                "PYTHONPATH": str(repo / "src"),
            },
        )
        async with stdio_client(params) as streams:
            read_s, write_s = streams
            async with ClientSession(read_s, write_s) as session:
                init = await session.initialize()
                assert init.serverInfo is not None
                listed = await session.list_tools()
                assert {t.name for t in listed.tools} >= {
                    "penpot_kb_search",
                    "orchestration_status",
                }
                ct = await session.call_tool("orchestration_status", {})
                assert not ct.isError
                text = ct.content[0]
                assert getattr(text, "text", "").find("orchestra-mcp") >= 0

    anyio.run(run, backend="asyncio")
