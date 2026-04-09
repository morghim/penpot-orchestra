"""Render MCP config snippets for supported host clients."""

from __future__ import annotations

from orchestra_config import HostProfile


def render_host_config(host: HostProfile, penpot_cmd: str, orchestra_cmd: str) -> str:
    """Generate host-specific MCP registration snippets."""
    if host is HostProfile.cursor:
        return (
            "{\n"
            '  "mcpServers": {\n'
            f'    "penpot": {{"command": "{penpot_cmd}"}},\n'
            f'    "orchestra": {{"command": "{orchestra_cmd}"}}\n'
            "  }\n"
            "}"
        )
    if host is HostProfile.claude:
        return (
            "[mcp_servers.penpot]\n"
            f'command = "{penpot_cmd}"\n\n'
            "[mcp_servers.orchestra]\n"
            f'command = "{orchestra_cmd}"\n'
        )
    if host is HostProfile.codex:
        return (
            "mcp:\n"
            "  servers:\n"
            f"    - name: penpot\n      command: {penpot_cmd}\n"
            f"    - name: orchestra\n      command: {orchestra_cmd}\n"
        )
    if host is HostProfile.gemini:
        return (
            "{\n"
            '  "servers": [\n'
            f'    {{"name": "penpot", "command": "{penpot_cmd}"}},\n'
            f'    {{"name": "orchestra", "command": "{orchestra_cmd}"}}\n'
            "  ]\n"
            "}"
        )
    raise ValueError(f"Unsupported host profile: {host}")
