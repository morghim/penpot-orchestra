from __future__ import annotations

import asyncio
import json
from typing import Any

from orchestra_mcp import RemoteMcpTransport


class FakeRemoteTransport(RemoteMcpTransport):
    def __init__(self) -> None:
        super().__init__(url="http://localhost:8080/mcp")
        self.requests: list[dict[str, Any]] = []

    def _post_jsonrpc(self, payload: dict[str, Any]) -> str:
        self.requests.append(payload)
        method = payload.get("method")
        if "id" not in payload:
            return json.dumps({"jsonrpc": "2.0"})
        if method == "tools/list":
            return json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "tools": [
                            {
                                "name": "get-current-page",
                                "inputSchema": {"type": "object", "required": []},
                            }
                        ]
                    },
                }
            )
        return json.dumps(
            {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {"content": [{"type": "text", "text": "ok"}], "isError": False},
            }
        )


def test_remote_transport_list_and_call() -> None:
    transport = FakeRemoteTransport()
    tools = asyncio.run(transport.list_tools())
    payload = asyncio.run(transport.call_tool("get-current-page", {}))
    assert tools[0].name == "get-current-page"
    assert payload["isError"] is False
    methods = [item.get("method") for item in transport.requests]
    assert methods[0] == "initialize"
    assert "notifications/initialized" in methods
    assert "tools/list" in methods
    assert "tools/call" in methods


def test_remote_transport_normalizes_stream_path() -> None:
    transport = RemoteMcpTransport(url="http://localhost:8080/mcp/stream?token=abc")
    assert transport._rpc_url() == "http://localhost:8080/mcp?token=abc"
