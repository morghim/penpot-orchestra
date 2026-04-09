# Release Checklist

## Quality Gates

- [ ] `ruff check .` passes.
- [ ] `mypy src` passes.
- [ ] `pytest` passes with 100% branch coverage (`--cov-branch --cov-fail-under=100`).

## Functional Gates

- [ ] CLI commands run successfully:
  - `orchestra doctor`
  - `orchestra init`
  - `orchestra hosts-render-config`
  - `orchestra kb-build`
  - `orchestra kb-search`
- [ ] Penpot MCP wrapper validated against a real MCP endpoint.
- [ ] Orchestra MCP facade returns expected search/status payloads.

## Documentation Gates

- [ ] `README.md` reflects actual commands and architecture.
- [ ] `docs/runbook.md` is current.
- [ ] Any host setup snippets match current host formats.
