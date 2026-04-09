from __future__ import annotations

import asyncio

import pytest

from orchestra_config import RetryConfig
from orchestra_mcp import McpCallError, PenpotMcpClient, ToolSpec


class FakeTransport:
    def __init__(self) -> None:
        self.calls = 0
        self.fail_until = 0
        self.raise_timeout = False

    async def list_tools(self) -> list[ToolSpec]:
        return [ToolSpec(name="get_page", required_args=("page_id",))]

    async def call_tool(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
        self.calls += 1
        if self.raise_timeout:
            await asyncio.sleep(0.2)
        if self.calls <= self.fail_until:
            raise RuntimeError("boom")
        return {"ok": True, "name": name, "arguments": arguments}


def test_discover_tools_cached_and_refresh() -> None:
    transport = FakeTransport()
    client = PenpotMcpClient(transport=transport, retry=RetryConfig(retries=0, timeout_seconds=0.1))
    tools1 = asyncio.run(client.discover_tools())
    tools2 = asyncio.run(client.discover_tools())
    tools3 = asyncio.run(client.discover_tools(force_refresh=True))
    assert "get_page" in tools1 and "get_page" in tools2 and "get_page" in tools3


def test_call_success() -> None:
    transport = FakeTransport()
    client = PenpotMcpClient(transport=transport, retry=RetryConfig(retries=0, timeout_seconds=0.1))
    result = asyncio.run(client.call("get_page", {"page_id": "1"}))
    assert result["ok"] is True


def test_call_missing_tool() -> None:
    transport = FakeTransport()
    client = PenpotMcpClient(transport=transport, retry=RetryConfig(retries=0, timeout_seconds=0.1))
    with pytest.raises(KeyError):
        asyncio.run(client.call("unknown", {}))


def test_call_missing_arguments() -> None:
    transport = FakeTransport()
    client = PenpotMcpClient(transport=transport, retry=RetryConfig(retries=0, timeout_seconds=0.1))
    with pytest.raises(ValueError):
        asyncio.run(client.call("get_page", {}))


def test_call_retries_then_success() -> None:
    transport = FakeTransport()
    transport.fail_until = 1
    client = PenpotMcpClient(transport=transport, retry=RetryConfig(retries=2, timeout_seconds=0.1))
    result = asyncio.run(client.call("get_page", {"page_id": "1"}))
    assert result["ok"] is True
    assert transport.calls == 2


def test_call_raises_normalized_error_after_retries() -> None:
    transport = FakeTransport()
    transport.fail_until = 5
    client = PenpotMcpClient(transport=transport, retry=RetryConfig(retries=1, timeout_seconds=0.1))
    with pytest.raises(McpCallError):
        asyncio.run(client.call("get_page", {"page_id": "1"}))


def test_call_timeout_raises_normalized_error() -> None:
    transport = FakeTransport()
    transport.raise_timeout = True
    client = PenpotMcpClient(
        transport=transport,
        retry=RetryConfig(retries=0, timeout_seconds=0.01),
    )
    with pytest.raises(McpCallError):
        asyncio.run(client.call("get_page", {"page_id": "1"}))
