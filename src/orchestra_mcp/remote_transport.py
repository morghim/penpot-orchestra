"""Remote JSON-RPC MCP transport over HTTP."""

from __future__ import annotations

import asyncio
import contextlib
import json
from dataclasses import dataclass, field
from typing import Any, cast
from urllib import error, request
from urllib.parse import urlsplit, urlunsplit

from .penpot_client import McpTransport, ToolSpec


@dataclass(slots=True)
class RemoteMcpTransport(McpTransport):
    """Call an MCP-compatible JSON-RPC endpoint over HTTP POST."""

    url: str
    timeout_seconds: float = 8.0
    _request_id: int = field(default=0, init=False)
    _initialized: bool = field(default=False, init=False)
    _session_id: str | None = field(default=None, init=False)

    def _rpc_url(self) -> str:
        """Normalize common stream endpoints to JSON-RPC compatible route."""
        parts = urlsplit(self.url)
        path = parts.path
        if path.endswith("/mcp/stream"):
            path = path[: -len("/stream")]
        return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))

    async def list_tools(self) -> list[ToolSpec]:
        await self.start()
        response = await self._rpc("tools/list", {})
        tools = response.get("tools", [])
        specs: list[ToolSpec] = []
        for tool in tools:
            schema = tool.get("inputSchema", {})
            required = tuple(schema.get("required", []))
            specs.append(ToolSpec(name=tool["name"], required_args=required))
        return specs

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        await self.start()
        return await self._rpc(
            "tools/call",
            {
                "name": name,
                "arguments": arguments,
            },
        )

    async def start(self) -> None:
        """Perform initialize handshake once for remote MCP servers."""
        if self._initialized:
            return
        await self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "penpot-orchestra", "version": "0.1.0"},
            },
            require_initialized=False,
        )
        # Some MCP gateways don't require/accept the notification phase.
        with contextlib.suppress(RuntimeError):
            await self._notify("notifications/initialized", {})
        self._initialized = True

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        await asyncio.to_thread(self._post_jsonrpc, payload)

    async def _rpc(
        self,
        method: str,
        params: dict[str, Any],
        *,
        require_initialized: bool = True,
    ) -> dict[str, Any]:
        if require_initialized and not self._initialized:
            await self.start()
        self._request_id += 1
        payload = {
            "jsonrpc": "2.0",
            "id": self._request_id,
            "method": method,
            "params": params,
        }
        raw = await asyncio.to_thread(self._post_jsonrpc, payload)
        message = json.loads(raw)
        if "error" in message:
            raise RuntimeError(f"Remote MCP error for {method}: {message['error']}")
        result = message.get("result", {})
        if not isinstance(result, dict):
            raise RuntimeError(f"Remote MCP result for {method} is not an object")
        return result

    def _post_jsonrpc(self, payload: dict[str, Any]) -> str:
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            # Some MCP gateways negotiate with SSE even for request/response.
            "Accept": "application/json, text/event-stream",
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        req = request.Request(
            self._rpc_url(),
            data=encoded,
            headers=headers,
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as handle:  # noqa: S310
                body = handle.read().decode("utf-8")
                content_type = handle.headers.get("Content-Type", "")
                session_id = handle.headers.get("Mcp-Session-Id") or handle.headers.get(
                    "mcp-session-id"
                )
                if session_id:
                    self._session_id = session_id
        except error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Remote MCP HTTP {exc.code}: {details or exc.reason}") from exc
        if "text/event-stream" not in content_type:
            return cast(str, body)
        # Parse first SSE data frame as JSON payload.
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            sse_data = line.split(":", 1)[1].strip()
            if sse_data:
                return cast(str, sse_data)
        raise RuntimeError("Remote MCP returned SSE without JSON data frame")
