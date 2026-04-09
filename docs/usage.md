# Usage Guide

## Install

```bash
pip install -e ".[dev]"
```

If `python` is not available, use `python3`/`pip3` or your virtualenv binaries.

## Run core commands

Health check:

```bash
orchestra doctor
```

Run a user query:

```bash
orchestra run "Analyze current Penpot project"
```

`--config-path` defaults to `./config.json`.  
If `--session-id` is omitted, the CLI creates a new session automatically.

Use write-capable tools explicitly when needed:

```bash
orchestra run "Create board and shapes" --allow-write --trace
```

Start interactive chat with one persistent MCP session:

```bash
orchestra chat --trace
```

### Missions (optional)

Enable in `config.json` under `mission` (see `config.example.json`). Then use chat slash commands such as `/mission start My title` and `/mission step done plan`, or the Typer subcommand `orchestra mission …`.

Capped multi-turn automation:

```bash
orchestra run "Your first instruction" --mission-auto --mission-auto-max 3
```

Details, footer JSON schema, events, and troubleshooting: [docs/missions.md](missions.md).

Inspect sessions and traces:

```bash
orchestra sessions-list
orchestra session-show <session-id>
orchestra trace <session-id> --limit 20
```

Validate configuration:

```bash
orchestra init --config-path ./config.json
```

Generate configuration interactively:

```bash
orchestra init --interactive --config-path ./config.json
```

## Knowledge base commands

### Config (`rag` block)

Optional keys in `config.json` (see `orchestra_config.schema.RagConfig`):

| Key | Role |
| --- | --- |
| `kb_root` | Directory of `*.json` KB snapshots (default `kb`). |
| `retrieval` | `lexical_only`, `bm25`, `dense`, or `hybrid`. |
| `chunk_size` / `chunk_overlap` | Defaults for `orchestra kb ingest-*` splitting. |
| `embedding_model` | fastembed model id when using dense/hybrid. |
| `rrf_k` | Reciprocal-rank fusion constant for hybrid mode. |
| `allow_kb_writes` | When `true`, enables `project_kb_record` / MCP KB appends (still requires `write_mode: allow` in the deterministic runtime). |
| `kb_write_namespaces` | Allow-list of namespaces agents may append to (default `["project-context"]`). |
| `kb_write_max_*` | Safety caps on chunk count/size per request. |

### CLI shortcuts

Build KB from inline doc strings (simple `docs` arrays):

```bash
orchestra kb-build penpot docs "path tool allows vector editing" "use bezier nodes for complex shapes"
```

Search KB in-process:

```bash
orchestra kb-search penpot "bezier nodes" --limit 5
```

### Rich ingestion (`orchestra kb …`)

Requires `pip install -e '.[rag-ingest]'` (add `rag-lexical` / `rag-embed` for BM25/dense as needed).

```bash
orchestra kb ingest-url "https://example.com/docs" --namespace penpot --source web
orchestra kb ingest-pdf ./manual.pdf --namespace project-context --source pdf
orchestra kb ingest-path ./docs --namespace project-context --source repo
orchestra kb merge ./kb/custom.json --chunks-json '[{"text":"note","metadata":{"title":"t"}}]'
orchestra kb write --namespace penpot --source manual --docs-json '["tip 1"]'
orchestra kb build-index --namespace penpot --config-path ./config.json
```

After adding chunks while using `dense` or `hybrid` retrieval, rebuild indices with `kb build-index` for affected namespaces.

## Render host-specific MCP config

```bash
orchestra hosts-render-config cursor penpot-mcp orchestra-mcp
orchestra hosts-render-config claude penpot-mcp orchestra-mcp
orchestra hosts-render-config codex penpot-mcp orchestra-mcp
orchestra hosts-render-config gemini penpot-mcp orchestra-mcp
```

## ACP backend commands

Sync and inspect registry cache:

```bash
orchestra backends-sync
orchestra backends-list
orchestra backends-show cursor
```

Manage backend auth/session lifecycle:

```bash
orchestra backend-login cursor
orchestra backend-status cursor
orchestra backend-logout cursor
```

## CI / quality commands

```bash
ruff check .
mypy src
pytest
```

## Troubleshooting

- `No module named pytest`:
  - Install dev dependencies with `pip install -e ".[dev]"`.
- Virtualenv creation fails with `ensurepip is not available`:
  - Install system package for venv support (for example `python3-venv` on Debian/Ubuntu) or use an existing Python environment manager.
- pip proxy errors (`Unable to determine SOCKS version`):
  - Verify `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY` values or use an environment without that proxy.
