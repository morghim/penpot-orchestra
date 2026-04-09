"""Penpot MCP client wrapper with validation and retries."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Protocol, cast

from orchestra_config import RetryConfig


@dataclass(slots=True)
class ToolSpec:
    """A MCP tool specification used for argument checks."""

    name: str
    required_args: tuple[str, ...] = ()


class McpTransport(Protocol):
    """Transport contract for MCP operations."""

    async def list_tools(self) -> list[ToolSpec]:
        """Fetch available tool specs."""

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute a tool call and return payload."""


class McpCallError(RuntimeError):
    """Normalized transport error."""


class PenpotMcpClient:
    """High-level client with tool cache, validation, and retries."""

    def __init__(self, transport: McpTransport, retry: RetryConfig) -> None:
        self._transport = transport
        self._retry = retry
        self._tools: dict[str, ToolSpec] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def _run_sync(self, coro: Any) -> Any:
        """Run coroutine on a dedicated loop to avoid cross-loop transport issues."""
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
        return self._loop.run_until_complete(coro)

    def discover_tools_sync(self, force_refresh: bool = False) -> dict[str, ToolSpec]:
        """Synchronous wrapper around discover_tools()."""
        return cast(
            dict[str, ToolSpec],
            self._run_sync(self.discover_tools(force_refresh=force_refresh)),
        )

    def call_sync(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Synchronous wrapper around call()."""
        return cast(dict[str, Any], self._run_sync(self.call(tool_name, arguments)))

    def close(self, stop_transport: bool = True) -> None:
        """Close transport and event loop used by sync wrappers."""
        if self._loop is None:
            return
        if stop_transport and hasattr(self._transport, "stop"):
            stop_method = self._transport.stop
            self._run_sync(stop_method())
        self._loop.close()
        self._loop = None

    async def discover_tools(self, force_refresh: bool = False) -> dict[str, ToolSpec]:
        """Load tools once and cache unless refresh is requested."""
        if self._tools is None or force_refresh:
            tools = await self._transport.list_tools()
            self._tools = {tool.name: tool for tool in tools}
        return dict(self._tools)

    async def call(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Call a Penpot MCP tool with retries and normalized errors."""
        tools = await self.discover_tools()
        if tool_name not in tools:
            raise KeyError(f"Tool '{tool_name}' is not available")
        self._validate_arguments(tools[tool_name], arguments)

        last_error: Exception | None = None
        for attempt in range(self._retry.retries + 1):
            try:
                return await asyncio.wait_for(
                    self._transport.call_tool(tool_name, arguments),
                    timeout=self._retry.timeout_seconds,
                )
            except Exception as exc:  # pragma: no cover - exact subclasses are transport-specific
                last_error = exc
                if attempt == self._retry.retries:
                    break
        raise McpCallError(f"MCP call failed for {tool_name}: {last_error}") from last_error

    @staticmethod
    def _validate_arguments(spec: ToolSpec, arguments: dict[str, Any]) -> None:
        missing = [key for key in spec.required_args if key not in arguments]
        if missing:
            raise ValueError(f"Missing required args for '{spec.name}': {', '.join(missing)}")
