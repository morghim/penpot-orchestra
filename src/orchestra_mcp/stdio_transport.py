"""Managed stdio MCP transport using JSON-RPC framing."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, cast

from .penpot_client import McpTransport, ToolSpec


@dataclass(slots=True)
class StdioMcpTransport(McpTransport):
    """Spawn and manage an MCP server process over stdio."""

    command: str
    args: list[str] = field(default_factory=list)
    startup_timeout_seconds: float = 8.0
    _process: asyncio.subprocess.Process | None = field(
        default=None,
        init=False,
    )
    _request_id: int = field(default=0, init=False)

    async def start(self) -> None:
        """Start subprocess and perform MCP initialize handshake."""
        if self._process is not None:
            return
        self._process = await asyncio.create_subprocess_exec(
            self.command,
            *self.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.wait_for(
            self._request(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "penpot-orchestra", "version": "0.1.0"},
                },
            ),
            timeout=self.startup_timeout_seconds,
        )
        await self._notify(
            "notifications/initialized",
            {},
        )

    async def stop(self) -> None:
        """Gracefully terminate the managed process."""
        if self._process is None:
            return
        proc = self._process
        self._process = None
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                proc.kill()
                await proc.wait()

    async def list_tools(self) -> list[ToolSpec]:
        await self.start()
        response = await self._request("tools/list", {})
        tools = response.get("tools", [])
        specs: list[ToolSpec] = []
        for tool in tools:
            schema = tool.get("inputSchema", {})
            required = tuple(schema.get("required", []))
            specs.append(ToolSpec(name=tool["name"], required_args=required))
        return specs

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        await self.start()
        result = await self._request(
            "tools/call",
            {
                "name": name,
                "arguments": arguments,
            },
        )
        return result

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        await self._write_payload(payload)

    async def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if self._process is None or self._process.stdin is None or self._process.stdout is None:
            raise RuntimeError("MCP process is not available")
        self._request_id += 1
        request_id = self._request_id
        await self._write_payload(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
                "params": params,
            }
        )
        while True:
            message = await self._read_payload()
            if "id" not in message:
                continue
            if message["id"] != request_id:
                continue
            if "error" in message:
                raise RuntimeError(f"MCP error for {method}: {message['error']}")
            result = message.get("result", {})
            if not isinstance(result, dict):
                raise RuntimeError(f"MCP result for {method} is not an object")
            return cast(dict[str, Any], result)

    async def _write_payload(self, payload: dict[str, Any]) -> None:
        if self._process is None or self._process.stdin is None:
            raise RuntimeError("MCP process stdin is unavailable")
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        self._process.stdin.write(header + encoded)
        await self._process.stdin.drain()

    async def _read_payload(self) -> dict[str, Any]:
        if self._process is None or self._process.stdout is None:
            raise RuntimeError("MCP process stdout is unavailable")
        headers = b""
        while b"\r\n\r\n" not in headers:
            line = await self._process.stdout.readline()
            if line == b"":
                raise RuntimeError("MCP process closed stdout")
            headers += line
        header_text, _ = headers.split(b"\r\n\r\n", 1)
        content_length: int | None = None
        for raw_line in header_text.decode("ascii").split("\r\n"):
            if raw_line.lower().startswith("content-length:"):
                content_length = int(raw_line.split(":", 1)[1].strip())
                break
        if content_length is None:
            raise RuntimeError("Missing Content-Length header from MCP response")
        raw_content = await self._process.stdout.readexactly(content_length)
        parsed = json.loads(raw_content.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise RuntimeError("MCP response JSON is not an object")
        return cast(dict[str, Any], parsed)
