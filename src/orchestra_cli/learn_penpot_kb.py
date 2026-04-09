"""User-turn prompts for Penpot KB learn / validate slash commands."""

from __future__ import annotations

# Short kickoff when `rag.penpot_learn_agent_id` is set (methodology is in that agent's prompt).
LEARN_SPECIALIST_KICKOFF = (
    "**Penpot → KB learning pass** — execute now for the **current Penpot file** open in MCP. "
    "Follow your system instructions end-to-end: inspect the project broadly, write many "
    "focused `project_kb_record` chunks (`source` `penpot-learned`, tags `penpot` + "
    "`kb-auto-learn`), use `export-shape` where visuals matter, then close with the required "
    "summary and `orchestra kb build-index` reminder."
)

# Short kickoff when `rag.penpot_learn_validate_agent_id` is set.
VALIDATE_SPECIALIST_KICKOFF = (
    "**Validate this session's Penpot KB learning** — follow your system instructions. "
    "Use `project_context_search` for `penpot-learned` / `kb-auto-learn`, compare against "
    "live Penpot via read tools, and produce the structured audit report. Stay read-only for "
    "KB writes unless the user explicitly asked to append chunks."
)

# Director (or generic entry) fallback: full learn instructions inline.
LEARN_PENPOT_KB_TURN_QUERY = (
    "Penpot project learning pass — build a **detailed, retrieval-friendly knowledge base** "
    "from the **current Penpot file** (whatever is open in Penpot MCP right now).\n\n"
    "## What to extract (be exhaustive; prefer accuracy over brevity)\n"
    "1. **Structure** — Pages, boards/frames, grouping, component/main instances, naming "
    "conventions, reusable regions, grids and layout habits.\n"
    "2. **Design system** — Color roles, typography scale, spacing rhythm, radii, "
    "elevation/shadows, tokens or styles if tools expose them; map names to usage "
    "(e.g. primary CTA, surface, border).\n"
    "3. **Screens & UI patterns** — Each major screen or template: sections, hierarchy, "
    "key components, responsive hints from frame names or presets.\n"
    "4. **Visual / composition** — For representative frames or components, call "
    "**`export-shape`** when it helps. Describe hierarchy, alignment, whitespace, contrast, "
    "imagery, and states in **dense prose** (the KB is text-first; encode what another "
    "designer would *see*).\n"
    "5. **Interaction** — Flows, prototypes, hotspots, navigation patterns if tools "
    "expose them.\n"
    "6. **Copy & voice** — Recurring labels, tone, microcopy patterns worth reusing.\n\n"
    "## How to write KB chunks\n"
    "- Emit **many smaller chunks** (focused topics), not one giant document — future "
    "`project_context_search` should hit precise facts.\n"
    "- Use **`project_kb_record`** when available:\n"
    "  - `namespace`: `project-context` (must stay inside configured "
    "`rag.kb_write_namespaces`).\n"
    "  - `source`: `penpot-learned` (stable merge key for this auto-ingest stream).\n"
    "  - `chunks`: list of objects with `text`, optional `metadata`, optional `tags`.\n"
    "- **metadata** values must be strings. Suggested keys when applicable: `kind` "
    "(one of: structure, tokens, screen, component, flow, visual, copy), `penpot_page`, "
    "`penpot_board`, `penpot_shape_id`, `name`, `design_intent`, `layout_notes`, "
    "`related_components`, `export_note` (what you exported and why).\n"
    "- **tags**: always include `penpot` and `kb-auto-learn`; add `structure`, `visual`, "
    "`tokens`, `component`, `flow`, `copy` as appropriate.\n\n"
    "## If KB write tools are blocked\n"
    "If `project_kb_record` fails or is not allowed: print the same chunk objects as "
    "**JSON** for manual `orchestra kb merge`, and say exactly which `config.json` flags "
    "to enable (`rag.allow_kb_writes`, `policy.write_mode`, `project_kb_record` on the "
    "active/director agent).\n\n"
    "## Closing\n"
    "End with a brief summary: areas covered, number of chunks written (or JSON blocks "
    "provided), and remind to run **`orchestra kb build-index`** when using dense/hybrid "
    "retrieval.\n\n"
    "Start by reading the current file/page context from Penpot tools, then broaden until "
    "the **whole** project surface is represented in the KB — not only one frame.\n"
)

# Director fallback for /validate-penpot-learn when no validator agent id is configured.
VALIDATE_PENPOT_KB_TURN_QUERY = (
    "**Validate Penpot KB learning for this same chat session.**\n\n"
    "## Context\n"
    "A learn pass may have run earlier in this conversation (e.g. via /learn-penpot). "
    "Treat recent turns as ground truth for what was attempted.\n\n"
    "## Steps\n"
    "1. Run **`project_context_search`** (and other search tools if useful) for "
    "`penpot-learned`, `kb-auto-learn`, and distinctive names from the project.\n"
    "2. Inspect **live Penpot** with read tools (`get-current-page`, `get-selected-shapes`, "
    "`export-shape` when needed) and compare to what KB chunks claim.\n\n"
    "## Report\n"
    "Produce: **Coverage**, **Gaps**, **Contradictions**, **Chunk quality** (metadata/tags), "
    "**Recommendations** (e.g. re-run learn, add exports). Cite tool outputs. Do **not** call "
    "`project_kb_record` unless the user explicitly wants KB fixes written for them.\n"
)
