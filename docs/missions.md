# Mission management

Missions are **session-scoped goals with a checklist** stored in `AgentState.metadata["mission"]`. They are optional and **disabled by default** (`mission.enabled: false` in config).

When enabled, Orchestra can:

- Prepend a short **mission context** to each user query (injection).
- Parse a trailing **HTML comment** in assistant replies to advance steps or complete the mission.
- Expose an internal deterministic tool **`orchestra_mission_report`** for the planner (no Penpot MCP round-trip).
- Run a **capped auto-continue loop** from `orchestra run` when configured.

Full behavior is composable with the existing director/delegation runtime; missions do not replace routing.

## Configuration

See `config.example.json` → `mission`. Important fields:

| Field | Purpose |
| --- | --- |
| `enabled` | Master switch (default `false`). |
| `inject_into_queries` | Prepend mission summary to each turn when a mission is active. |
| `parse_assistant_footer` | After each turn, scan the assistant message for a mission footer block. |
| `default_step_templates` | Seed step ids/titles when starting a mission without explicit steps. |
| `max_auto_iterations` | Hard cap for `--mission-auto` (`0` = auto driver disabled by config). |
| `auto_loop_seed_prompt` | Text used from the second auto iteration onward (first iteration uses your query). |
| `require_all_steps_done` | If `true`, footer `mission_complete` is ignored until every step is `done` or `skipped`. |

## Chat slash commands

In `orchestra chat`, lines starting with `/mission` are handled locally (no LLM call for pure admin commands):

- `/mission` — status table (steps, blockers, pending approvals count when provided).
- `/mission help` — short help.
- `/mission start …` — first line = title, remainder = objective; steps come from `default_step_templates` if any.
- `/mission step done|block|skip <id> [reason]`
- `/mission complete` / `/mission cancel`
- `/mission auto on|off|<n>` — session scratch override for max auto iterations in chat (stored in metadata).

## Typer: `orchestra mission`

Uses the same `--config-path` and SQLite session store as other commands:

```bash
orchestra mission start --session-id <id> --title "Ship v1" --objective "Wire login flow"
orchestra mission status --session-id <id>
orchestra mission export --session-id <id>
orchestra mission step --session-id <id> --id plan --status done
orchestra mission complete --session-id <id>
orchestra mission cancel --session-id <id>
```

`start` accepts repeated `--step id:title` to define steps explicitly.

## `orchestra run` auto driver

When `mission.enabled` is true and `max_auto_iterations > 0`:

```bash
orchestra run "Implement the board layout" --mission-auto
orchestra run "…" --mission-auto --mission-auto-max 5
```

The driver loops internal turns until the mission is terminal (`completed`, `cancelled`, `blocked`), iterations are exhausted, approvals block continuation, or a hard error occurs. Each iteration emits trace events (see below).

**Cost warning:** each iteration invokes the full agent stack; keep caps low and monitor traces.

## Assistant footer JSON

When `parse_assistant_footer` is true, the **last** occurrence in the assistant message of this pattern is parsed:

```text
<!-- orchestra_mission: {"version":1,"actions":[...]} -->
```

Payload shape:

- `version` (int): use `1` for the current schema.
- `actions` (array): each item has `type` and optional fields.

Supported `type` values:

| type | Fields | Effect |
| --- | --- | --- |
| `step_done` | `step_id` | Mark step `done`. |
| `step_block` | `step_id`, optional `reason` | Mark step `blocked`. |
| `step_skip` | `step_id`, optional `reason` | Mark step `skipped`. |
| `mission_complete` | optional `reason` | Complete mission (subject to `require_all_steps_done`). |
| `mission_block` | optional `reason` | Block whole mission. |

Malformed JSON or unknown types are ignored (no state change for that block). Models may omit the footer; use the deterministic tool or slash/CLI commands instead.

## Deterministic tool: `orchestra_mission_report`

For runs that use the deterministic executor with mission enabled and an active mission, the planner may call:

```json
{
  "action": "step_done",
  "step_id": "implement",
  "reason": "optional"
}
```

`action` is one of: `step_done`, `step_block`, `step_skip`, `mission_complete`, `mission_block` (mirroring footer semantics). Updates merge with footer parsing in the same turn.

## Approvals

If the approval queue has pending items, `mission_blocking_reason` treats that as blocking for **auto** continuation and the driver stops with a clear reason. Human `/mission` commands still work to inspect or adjust state.

## Trace events

New `EventType` values (for `--listen` / trace consumers):

- `mission_updated` — mission id, status, summary metadata.
- `mission_step_transition` — `step_id`, `from`, `to` statuses.
- `mission_auto_iteration` — iteration index, max, `stop_reason` when the driver finishes.

## Troubleshooting

- **Prompt bloat:** injection caps how many incomplete steps are listed; shorten step titles or complete steps.
- **Footer ignored:** rely on `orchestra_mission_report` or human `/mission step …`.
- **Auto loop won’t start:** check `mission.enabled`, active mission, and `max_auto_iterations` / `--mission-auto-max`.
- **False completion:** enable `require_all_steps_done` so `mission_complete` only applies when the checklist is finished.

See also [docs/usage.md](usage.md) for general CLI flags and session commands.
