# Penpot Orchestra

Python-first multi-agent Penpot orchestration: Cursor, Claude CLI, Codex CLI, and Gemini CLI talk to Penpot through MCP in a consistent way.

## Contents

- [Features](#features)
- [Quick start](#quick-start)
- [Documentation](#documentation)
- [Repository layout](#repository-layout)
- [Architecture](#architecture)
- [Guardrails](#guardrails)
- [Project status](#project-status)

## Features

**Core**

- Typed config (agents, host profile, models, retry policy).
- Director/specialist runtime with bounded handoffs and delegation depth.

**Penpot & MCP**

- Penpot MCP client: tool cache, argument validation, timeouts/retries, normalized errors.
- Orchestra MCP facade: `penpot_kb_search`, `design_styles_search`, `project_context_search`, `orchestration_status`, and (when configured) `project_kb_record` for validated KB appends via the `orchestra-mcp` stdio server.

**Knowledge**

- RAG: deterministic in-memory ingest/retrieve, auto-learning feedback and versioning.
- **Namespaces** (JSON under `kb_root`, default `kb/`): `penpot` (product help), `design-styles` (tokens/visual language), `project-context` (repo/file-specific notes). Each snapshot file is `{namespace}-{source}.json` with optional `docs: string[]` and/or structured `chunks: [{ "text", "metadata"?, "tags"?, "id"? }]`. Metadata keys such as `title`, `visual_summary`, `keywords`, `source_url`, `source_path`, `page`, and `image_ref` are prefixed into retrieval text automatically.
- **Optional install** for ingestion and richer retrieval: `pip install -e '.[rag-ingest,rag-lexical,rag-embed]'` (or `.[rag-all]`). Use `orchestra kb ingest-url|ingest-pdf|ingest-path`, `kb merge`, `kb write`, and `kb build-index` for dense/hybrid indices. Hosts can run the packaged **`orchestra-mcp`** stdio server (`ORCHESTRA_CONFIG_PATH` points at `config.json`).
- **Agent KB writes** (deterministic runtime): enable `rag.allow_kb_writes`, set `policy.write_mode` to `allow`, and add `project_kb_record` to an agent’s `allowed_tools`. Users can prefix a turn with `save to knowledge base: …` (also `remember in knowledge base:` / `record to kb:`) to append a captured note into `project-context` (or another namespace listed in `rag.kb_write_namespaces`). Re-run `orchestra kb build-index` after bulk writes when using `dense`/`hybrid` retrieval.

**Tooling & hosts**

- Host config snippets for Cursor, Claude, Codex, Gemini.
- CLI: `init`, `doctor`, `run`, `chat`, `mission`, `sessions-list`, `session-show`, `trace`, `kb`, `kb-build`, `kb-search`, `hosts-render-config`.
- Optional **mission** layer: checklist state in session metadata, query injection, assistant footer sync, internal `orchestra_mission_report` tool, capped `--mission-auto` driver — see [docs/missions.md](docs/missions.md).
- ACP backend ops: `backends-sync`, `backends-list`, `backends-show`, `backend-login`, `backend-status`, `backend-logout`.
- CI: `ruff`, `mypy`, `pytest` with a line-coverage gate (see `pyproject.toml` `cov-fail-under`).

## Quick start

1. **Install**

   ```bash
   pip install -e '.[dev]'
   ```

2. **Config**

   ```bash
   cp config.example.json config.json
   orchestra init --config-path ./config.json
   ```

   Or interactively: `orchestra init --interactive --config-path ./config.json`.

3. **Wire your host** (example: Cursor + Penpot + Orchestra MCPs)

   ```bash
   orchestra hosts-render-config cursor penpot-mcp orchestra-mcp
   ```

4. **Run**

   ```bash
   orchestra run "Analyze current Penpot project"
   orchestra chat --trace
   ```

5. **Inspect sessions** (optional)

   ```bash
   orchestra sessions-list
   orchestra session-show <session-id>
   orchestra trace <session-id> --limit 20
   ```

For every command, flags, KB usage, CI commands, and troubleshooting, see [docs/usage.md](docs/usage.md).

## Documentation

| Doc | Purpose |
| --- | --- |
| [docs/configuration.md](docs/configuration.md) | Config keys, validation, MCP snippet generation |
| [docs/usage.md](docs/usage.md) | CLI reference, KB commands, troubleshooting |
| [docs/missions.md](docs/missions.md) | Mission config, slash/Typer commands, footer schema, events |
| [docs/runbook.md](docs/runbook.md) | Operations |
| [docs/release-checklist.md](docs/release-checklist.md) | Releases |

## Repository layout

- `src/orchestra_config/` — pydantic config and loading
- `src/orchestra_core/` — domain models, policy, runtime
- `src/orchestra_mcp/` — Penpot MCP client and Orchestra facade
- `src/orchestra_rag/` — ingestion, retriever, auto-learning
- `src/orchestra_adapters/` — host-specific config generation
- `src/orchestra_cli/` — Typer CLI
- `tests/` — unit and integration tests
- `.github/workflows/ci.yml` — lint, type-check, tests, coverage

## Architecture

```mermaid
flowchart LR
  subgraph hostClients [HostClients]
    cursorClient[Cursor]
    claudeClient[ClaudeCLI]
    codexClient[CodexCLI]
    geminiClient[GeminiCLI]
  end

  subgraph orchestraCore [OrchestraCorePython]
    cliEntry[orchestraCLI]
    runtime[agentRuntime]
    policy[policyGuard]
    adapters[hostAdapters]
  end

  subgraph mcpLayer [MCPLayer]
    penpotMcp[penpotMcpClient]
    orchestraMcp[orchestraMcpFacade]
  end

  subgraph kbLayer [KnowledgeLayer]
    ingest[ingestPipeline]
    retriever[hybridRetriever]
    feedback[autoLearningFeedback]
  end

  hostClients --> cliEntry
  cliEntry --> runtime
  runtime --> policy
  runtime --> penpotMcp
  hostClients --> orchestraMcp
  orchestraMcp --> retriever
  ingest --> retriever
  feedback --> ingest
  cliEntry --> adapters
```

## Guardrails

- Penpot mutation tools go through MCP.
- Query-style work can be routed through RAG before answering.
- Delegation depth is capped to avoid runaway handoffs.

## Project status

- [x] Multi-agent runtime with handoff/delegation
- [x] Penpot operations via MCP wrapper
- [x] RAG search and auto-learning
- [x] Host config rendering for Cursor, Claude, Codex, Gemini
- [x] CI with lint, type-check, tests, and coverage threshold
