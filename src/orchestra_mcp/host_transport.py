"""Host-managed MCP transport placeholder.

This mode is used when Orchestra is executed under a host that already
manages Penpot MCP wiring. The standalone CLI currently treats this as
read-only/no-op for Penpot tool calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .penpot_client import McpTransport, ToolSpec


@dataclass(slots=True)
class HostMcpTransport(McpTransport):
    """No-op transport for host-managed MCP mode."""

    async def list_tools(self) -> list[ToolSpec]:
        return []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError(
            "Host MCP mode is active. Direct Penpot tool calls are unavailable in standalone CLI."
        )
