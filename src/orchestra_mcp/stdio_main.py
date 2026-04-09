"""Minimal stdio MCP server exposing Orchestra RAG tools and KB writes."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TextIO, cast

from orchestra_config import load_config_from_dict
from orchestra_mcp.server import OrchestraMcpServer

StdioFramingKind = Literal["unknown", "ndjson", "content_length"]


@dataclass
class StdioTransportMode:
    """Detect once per session: official MCP Python SDK uses NDJSON; some hosts use Content-Length."""

    kind: StdioFramingKind = "unknown"


def _parse_json_object_line(line: bytes) -> dict[str, Any]:
    data = json.loads(line.decode("utf-8").strip())
    if not isinstance(data, dict):
        raise ValueError("MCP message body must be a JSON object")
    return cast(dict[str, Any], data)


def _read_content_length_body(stream: TextIO, first_line: bytes) -> dict[str, Any]:
    content_length: int | None = None
    line = first_line
    while True:
        if line in (b"\r\n", b"\n"):
            break
        decoded = line.decode("ascii", errors="replace").strip()
        if decoded.lower().startswith("content-length:"):
            content_length = int(decoded.split(":", 1)[1].strip())
        line = stream.buffer.readline()  # type: ignore[attr-defined]
        if line == b"":
            raise EOFError
    if content_length is None:
        raise RuntimeError("Missing Content-Length")
    payload = stream.buffer.read(content_length)  # type: ignore[attr-defined]
    data = json.loads(payload.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("MCP message body must be a JSON object")
    return cast(dict[str, Any], data)


def _read_message(stream: TextIO, mode: StdioTransportMode) -> dict[str, Any]:
    if mode.kind == "ndjson":
        line = stream.buffer.readline()  # type: ignore[attr-defined]
        if line == b"":
            raise EOFError
        return _parse_json_object_line(line)
    if mode.kind == "content_length":
        first = stream.buffer.readline()  # type: ignore[attr-defined]
        if first == b"":
            raise EOFError
        return _read_content_length_body(stream, first)
    assert mode.kind == "unknown"
    first = stream.buffer.readline()  # type: ignore[attr-defined]
    if first == b"":
        raise EOFError
    if first.lstrip().startswith(b"{"):
        mode.kind = "ndjson"
        return _parse_json_object_line(first)
    mode.kind = "content_length"
    return _read_content_length_body(stream, first)


def _write_message(stream: TextIO, payload: dict[str, Any], mode: StdioTransportMode) -> None:
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    buf = stream.buffer  # type: ignore[attr-defined]
    if mode.kind == "ndjson":
        buf.write(encoded + b"\n")
    else:
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        buf.write(header + encoded)
    buf.flush()


_ORCHESTRA_TOOLS: list[dict[str, Any]] = [
    {
        "name": "penpot_kb_search",
        "description": "Search Penpot product knowledge (namespace penpot).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "design_styles_search",
        "description": "Search design styles / tokens (namespace design-styles).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "project_context_search",
        "description": "Search project-specific context (namespace project-context).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "orchestration_status",
        "description": "Lightweight Orchestra runtime status summary.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "project_kb_record",
        "description": (
            "Append structured text chunks to KB JSON (requires rag.allow_kb_writes). "
            "Re-loads the in-process index on success."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "namespace": {"type": "string"},
                "source": {"type": "string"},
                "chunks": {"type": "array"},
                "reason": {"type": "string"},
            },
            "required": ["namespace", "source", "chunks"],
        },
    },
]


class _SearchAdapter:
    def __init__(self, retriever: Any) -> None:
        self._retriever = retriever

    def search(self, namespace: str, query: str, limit: int = 5) -> list[dict[str, str]]:
        return cast(
            list[dict[str, str]],
            self._retriever.search(namespace, query, limit=limit),
        )


class _StatusAdapter:
    def status(self) -> dict[str, str]:
        return {"service": "orchestra-mcp", "status": "ok"}


class _NoSearch:
    """Placeholder search service; only used for status-only tool dispatch."""

    def search(self, namespace: str, query: str, limit: int = 5) -> list[dict[str, str]]:
        return []


def _status_only_mcp_server() -> OrchestraMcpServer:
    """Answer orchestration_status without loading KB from disk."""
    return OrchestraMcpServer(
        search_service=_NoSearch(),
        runtime_state_provider=_StatusAdapter(),
        retriever=None,
    )


def build_orchestra_mcp_server(config_path: Path) -> OrchestraMcpServer:
    from orchestra_rag import HybridRetriever, load_store_from_kb

    raw = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = load_config_from_dict(raw)
    kb_path = Path(cfg.rag.kb_root)
    store = load_store_from_kb(kb_path)
    retriever = HybridRetriever(store=store, rag=cfg.rag, kb_root=kb_path)
    return OrchestraMcpServer(
        search_service=_SearchAdapter(retriever),
        runtime_state_provider=_StatusAdapter(),
        retriever=retriever,
    )


@dataclass
class LazyOrchestraMcp:
    """Defer `load_store_from_kb` until a tool needs the retriever (faster MCP handshake)."""

    config_path: Path
    _server: OrchestraMcpServer | None = field(default=None, init=False, repr=False)

    def get_server(self) -> OrchestraMcpServer:
        if self._server is None:
            self._server = build_orchestra_mcp_server(self.config_path)
        return self._server


def _server_for_tool_call(
    ctx: OrchestraMcpServer | LazyOrchestraMcp,
    tool_name: str,
) -> OrchestraMcpServer:
    if isinstance(ctx, LazyOrchestraMcp):
        if tool_name == "orchestration_status":
            return _status_only_mcp_server()
        return ctx.get_server()
    return ctx


def dispatch_orchestra_tool(
    server: OrchestraMcpServer,
    name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """Invoke a tool by MCP name; used by stdio loop and tests."""
    if name == "penpot_kb_search":
        return dict(
            server.penpot_kb_search(
                str(arguments.get("query", "")),
                limit=int(arguments.get("limit", 5)),
            )
        )
    if name == "design_styles_search":
        return dict(
            server.design_styles_search(
                str(arguments.get("query", "")),
                limit=int(arguments.get("limit", 5)),
            )
        )
    if name == "project_context_search":
        return dict(
            server.project_context_search(
                str(arguments.get("query", "")),
                limit=int(arguments.get("limit", 5)),
            )
        )
    if name == "orchestration_status":
        return dict(server.orchestration_status())
    if name == "project_kb_record":
        chunks = arguments.get("chunks")
        if not isinstance(chunks, list):
            return {"ok": False, "error": "chunks must be an array"}
        dict_chunks = [x for x in chunks if isinstance(x, dict)]
        return dict(
            server.project_kb_record(
                str(arguments.get("namespace", "")),
                str(arguments.get("source", "")),
                dict_chunks,
                reason=str(arguments.get("reason", "")),
            )
        )
    raise ValueError(f"unknown tool: {name}")


def _tool_result_payload(data: dict[str, Any]) -> dict[str, Any]:
    text = json.dumps(data, separators=(",", ":"))
    return {"content": [{"type": "text", "text": text}], "isError": False}


def handle_mcp_request(
    ctx: OrchestraMcpServer | LazyOrchestraMcp,
    message: dict[str, Any],
) -> dict[str, Any] | None:
    """Build a JSON-RPC response dict, or None for notifications (no id)."""
    request_id = message.get("id")
    if request_id is None:
        return None
    method = message.get("method")
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "orchestra-mcp", "version": "0.1.0"},
                "capabilities": {"tools": {}},
            },
        }
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {"tools": list(_ORCHESTRA_TOOLS)},
        }
    if method == "tools/call":
        params = message.get("params") or {}
        tool_name = str(params.get("name", ""))
        raw_args = params.get("arguments") or {}
        arguments = raw_args if isinstance(raw_args, dict) else {}
        try:
            server = _server_for_tool_call(ctx, tool_name)
            out = dispatch_orchestra_tool(server, tool_name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": _tool_result_payload(out),
            }
        except ValueError as exc:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32602, "message": str(exc)},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32603, "message": str(exc)},
            }
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": -32601, "message": f"Unknown method: {method}"},
    }


def run_stdio_session(
    ctx: OrchestraMcpServer | LazyOrchestraMcp,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    transport_mode: StdioTransportMode | None = None,
) -> None:
    sin = stdin or sys.stdin
    sout = stdout or sys.stdout
    mode = transport_mode or StdioTransportMode()
    while True:
        try:
            message = _read_message(sin, mode)
        except EOFError:
            return
        response = handle_mcp_request(ctx, message)
        if response is not None:
            _write_message(sout, response, mode)


def main() -> None:
    config = Path(os.environ.get("ORCHESTRA_CONFIG_PATH", "config.json")).resolve()
    run_stdio_session(LazyOrchestraMcp(config_path=config))


if __name__ == "__main__":
    main()
