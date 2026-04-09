# Configuration Guide

This file explains how to create and validate `Penpot Orchestra` configuration.

## 1) Create a config file

Copy the example:

```bash
cp config.example.json config.json
```

## 2) Main config keys

- `host_profile`: one of `cursor`, `claude`, `codex`, `gemini`.
- `models`:
  - `text_model`: text model name.
  - `image_model`: image model name.
  - `provider`: typically `host-native`.
- `penpot_mcp`:
  - `command`: executable used to start Penpot MCP server.
  - `args`: argument list passed to that executable.
- `retry`:
  - `retries`: retry attempts for MCP/tool calls.
  - `timeout_seconds`: timeout per attempt.
- `policy`:
  - `write_mode`: `read_only` or `allow`.
  - `max_tool_calls_per_turn`: execution cap per agent turn.
- `agents`: list of agent definitions.
  - `id`, `description`, `system_prompt` are required.
  - `allowed_tools` accepts unique non-empty tool IDs.
  - `can_delegate` controls agent handoff ability.
- `director_agent_id`: must match one `agents[].id`.

## 3) Validate config

```bash
orchestra init --config-path ./config.json
```

Expected success output:

```text
Config valid for host profile: cursor
```

## 3b) Generate config interactively

```bash
orchestra init --interactive --config-path ./config.json
```

The CLI will prompt for:

- host profile (`cursor`, `claude`, `codex`, `gemini`)
- text model / image model / provider
- retries and timeout
- MCP command + policy (`write_mode`, max tool calls)
- director agent details and tool list
- optional specialist agent details

## 4) Generate MCP snippets for your IDE/CLI

Cursor:

```bash
orchestra hosts-render-config cursor penpot-mcp orchestra-mcp
```

Claude CLI:

```bash
orchestra hosts-render-config claude penpot-mcp orchestra-mcp
```

Codex CLI:

```bash
orchestra hosts-render-config codex penpot-mcp orchestra-mcp
```

Gemini CLI:

```bash
orchestra hosts-render-config gemini penpot-mcp orchestra-mcp
```

## 5) Common validation failures

- Duplicate agent IDs in `agents`.
- `director_agent_id` not found in `agents`.
- Blank tool IDs in `allowed_tools`.
- Invalid `host_profile` value.
