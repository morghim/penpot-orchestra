from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from orchestra_mcp import StdioMcpTransport


def test_stdio_transport_list_and_call() -> None:
    fixture = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"
    transport = StdioMcpTransport(
        command=sys.executable,
        args=[str(fixture)],
        startup_timeout_seconds=3.0,
    )

    async def run_flow() -> tuple[list[str], dict[str, object]]:
        tools = await transport.list_tools()
        payload = await transport.call_tool("get-current-page", {})
        await transport.stop()
        return [item.name for item in tools], payload

    tool_names, payload = asyncio.run(run_flow())
    assert set(tool_names) >= {"get-current-page", "get-selected-shapes"}
    assert payload["isError"] is False
