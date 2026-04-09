# Runbook

## Local Development

1. Install dependencies:
   - `pip install -e '.[dev]'`
2. Execute quality gates:
   - `ruff check .`
   - `mypy src`
   - `pytest`

## CLI Flows

- Validate config:
  - `orchestra init --config-path ./config.json`
- Health check:
  - `orchestra doctor`
- Render host MCP snippet:
  - `orchestra hosts-render-config cursor penpot-mcp orchestra-mcp`
- Build KB (example):
  - `orchestra kb-build penpot docs "path tool" "bezier nodes"`
- Search KB (example):
  - `orchestra kb-search penpot "path tool"`

## Operations Policy

- Penpot mutation commands must route via `PenpotMcpClient`.
- Any direct non-MCP Penpot mutation should be blocked by policy checks.

## Debugging

- MCP call failures are normalized into `McpCallError`.
- Use retry config (`retries`, `timeout_seconds`) in `AppConfig`.
- Confirm tools via `discover_tools(force_refresh=True)`.
