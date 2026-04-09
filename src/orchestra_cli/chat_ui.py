"""Rich layouts and slash commands for the interactive chat CLI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from rich.console import Console, RenderableType
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from orchestra_config import AgentConfig, AppConfig

from .learn_penpot_kb import (
    LEARN_PENPOT_KB_TURN_QUERY,
    LEARN_SPECIALIST_KICKOFF,
    VALIDATE_PENPOT_KB_TURN_QUERY,
    VALIDATE_SPECIALIST_KICKOFF,
)
from .live_format import format_live_event_line


@dataclass(frozen=True, slots=True)
class SlashCommandResult:
    """Outcome of handling a chat line (slash commands or passthrough)."""

    action: Literal["exit", "continue_turn", "run_query"]
    turn_query: str | None = None
    entry_agent_id: str | None = None


def _agent_by_id(config: AppConfig, agent_id: str) -> AgentConfig | None:
    aid = agent_id.strip()
    if not aid:
        return None
    return next((a for a in config.agents if a.id == aid), None)


def print_chat_welcome(
    console: Console,
    *,
    session_id: str,
    auto_created: bool,
    active_agent_id: str,
    director_agent_id: str,
    orchestrate_via_director: bool,
    live_listen_on: bool = True,
) -> None:
    if auto_created:
        console.print(f"Created new session: {session_id}")
    console.print(
        f"Orchestra chat started. Session: {session_id}. "
        "[dim]exit · quit · /help · /clear · /session · /agents · /last · /mission · "
        "/learn-penpot · /validate-penpot-learn[/]"
    )
    meta = Table.grid(padding=(0, 2))
    meta.add_column(style="dim", justify="right")
    meta.add_column()
    meta.add_row("Active agent", Text(active_agent_id, style="cyan"))
    meta.add_row("Director", Text(director_agent_id, style="green"))
    meta.add_row(
        "Orchestration",
        Text(
            "every turn via director" if orchestrate_via_director else "active agent",
            style="yellow" if orchestrate_via_director else "dim",
        ),
    )
    listen_hint = (
        "[dim]Live tool stream on · [cyan]--no-listen[/] for quiet mode[/]"
        if live_listen_on
        else "[dim]Quiet mode · [cyan]--listen[/] to stream tools live[/]"
    )
    console.print(
        Panel(
            meta,
            title="[bold bright_blue]Penpot Orchestra[/]",
            subtitle=listen_hint,
            border_style="bright_blue",
        ),
    )
    console.print(Rule(style="dim"))


def prompt_user_message(console: Console) -> str:
    return Prompt.ask(
        "\n[bold bright_cyan]You[/bold bright_cyan]",
        default="",
        show_default=False,
    ).strip()


def print_user_message(console: Console, query: str) -> None:
    console.print(
        Panel(
            Text(query, overflow="fold"),
            title="[bold bright_cyan]You[/]",
            border_style="cyan",
            title_align="left",
        ),
    )


def _assistant_body(text: str) -> RenderableType:
    try:
        return Markdown(text, code_theme="monokai", inline_code_lexer="python")
    except Exception:
        return Text(text)


def print_assistant_message(console: Console, *, body: str, active_agent_id: str) -> None:
    title = f"[bold green]Orchestra[/] [dim]·[/] [cyan]{active_agent_id}[/]"
    console.print(
        Panel(
            _assistant_body(body),
            title=title,
            border_style="green",
            title_align="left",
        ),
    )
    console.print(Rule(style="dim"))


def print_chat_help(console: Console) -> None:
    console.print(
        Panel(
            "[bold]Slash commands[/]\n"
            "  [cyan]/help[/]     This panel\n"
            "  [cyan]/clear[/]   Clear the terminal\n"
            "  [cyan]/session[/] Session, routing, backend, approvals\n"
            "  [cyan]/agents[/]  Agents table ([cyan]/agents id[/] for allowed tools)\n"
            "  [cyan]/last[/]    Human-readable trace for the last completed turn\n"
            "  [cyan]/mission[/] Mission status; see [cyan]/mission help[/]\n"
            "  [cyan]/learn-penpot[/] Record structured KB chunks from the open Penpot file; "
            "optional [cyan]rag.penpot_learn_agent_id[/] for a dedicated learner agent\n"
            "  [cyan]/validate-penpot-learn[/] Audit learn quality vs live Penpot in this "
            "session; optional [cyan]rag.penpot_learn_validate_agent_id[/]\n"
            "  [cyan]/exit[/]    Same as exit or quit\n"
            "\n[dim]Flags:[/] [cyan]--listen/--no-listen[/] live stream (default: on) · "
            "[cyan]--trace[/] JSON trace after each reply",
            title="[bold]Help[/]",
            border_style="dim",
        ),
    )


def print_session_info(
    console: Console,
    *,
    session_id: str,
    active_agent_id: str,
    director_agent_id: str,
    orchestrate_via_director: bool,
    agent_backend: str | None = None,
    allow_write: bool | None = None,
    approval_mode: str | None = None,
    auto_approve: bool | None = None,
    live_listen: bool | None = None,
) -> None:
    routing = (
        "via director each turn" if orchestrate_via_director else "follows active agent"
    )
    body = (
        f"[dim]session[/]  [bold]{session_id}[/]\n"
        f"[dim]active[/]   [cyan]{active_agent_id}[/]\n"
        f"[dim]director[/] [green]{director_agent_id}[/]\n"
        f"[dim]routing[/]  {routing}"
    )
    if agent_backend is not None:
        body += f"\n[dim]backend[/]  [yellow]{agent_backend}[/]"
    if allow_write is not None:
        aw = "yes" if allow_write else "no"
        body += f"\n[dim]allow-write[/] [bold]{aw}[/]"
    if approval_mode is not None:
        body += f"\n[dim]approval[/]  [bold]{approval_mode}[/]"
    if auto_approve is not None:
        aa = "on" if auto_approve else "off"
        body += f"\n[dim]auto-approve[/] [bold]{aa}[/]"
    if live_listen is not None:
        ls = "on" if live_listen else "off"
        body += f"\n[dim]live stream[/] [bold]{ls}[/]"
    console.print(
        Panel(
            body,
            title="Session",
            border_style="magenta",
        ),
    )


def print_mission_help(console: Console) -> None:
    console.print(
        Panel(
            "[cyan]/mission[/] — status\n"
            "[cyan]/mission start[/] Title [| objective]\n"
            "[cyan]/mission step[/] done|block|skip [italic]id[/] [reason]\n"
            "[cyan]/mission complete[/] · [cyan]/mission cancel[/] · "
            "[cyan]/mission block[/] reason\n"
            "[cyan]/mission auto[/] N | off — store max for [cyan]orchestra run --mission-auto[/]\n"
            "[dim]Requires mission.enabled in config for start.[/]",
            title="Mission commands",
            border_style="blue",
        ),
    )


def print_mission_status(
    console: Console,
    *,
    config: AppConfig,
    metadata: dict[str, Any],
    pending_approval_count: int,
) -> None:
    from orchestra_mission import (
        get_mission_auto_max_override,
        load_mission_from_metadata,
        mission_step_summary_hash,
    )

    m = load_mission_from_metadata(metadata)
    if m is None:
        console.print(
            Panel(
                "[dim]No mission.[/] Use [cyan]/mission start Title | objective[/]",
                title="Mission",
                border_style="dim",
            ),
        )
        return
    tbl = Table.grid(padding=(0, 2))
    tbl.add_column(style="dim", justify="right")
    tbl.add_column()
    tbl.add_row("id", Text(m.id, style="cyan"))
    tbl.add_row("title", Text(m.title))
    tbl.add_row("status", Text(m.status.value, style="yellow"))
    tbl.add_row("summary", Text(mission_step_summary_hash(m), style="dim"))
    tbl.add_row("pending approvals", Text(str(pending_approval_count)))
    ov = get_mission_auto_max_override(metadata)
    tbl.add_row(
        "auto override",
        Text(str(ov) if ov is not None else "(none)", style="dim"),
    )
    tbl.add_row("mission.enabled", Text(str(config.mission.enabled), style="dim"))
    console.print(Panel(tbl, title="[bold]Mission[/]", border_style="blue"))
    st = Table(title="Steps", show_header=True, header_style="bold")
    st.add_column("id", style="cyan")
    st.add_column("title")
    st.add_column("status", style="yellow")
    for step in m.steps:
        st.add_row(step.id, step.title, step.status.value)
    console.print(st)


def print_agents_overview(
    console: Console,
    config: AppConfig,
    *,
    active_agent_id: str | None = None,
) -> None:
    table = Table(title="Configured agents", show_lines=False, header_style="bold")
    table.add_column("", width=2, style="bold green", justify="center")
    table.add_column("id", style="cyan")
    table.add_column("role", style="yellow")
    table.add_column("tools", style="dim", max_width=28, overflow="fold")
    table.add_column("description", style="dim", max_width=36, overflow="fold")
    for agent in config.agents:
        mark = "▸" if active_agent_id and agent.id == active_agent_id else ""
        n_tools = len(agent.allowed_tools)
        if n_tools == 0:
            tools_cell = "0"
        else:
            preview = ", ".join(agent.allowed_tools[:3])
            if n_tools > 3:
                preview += ", …"
            tools_cell = f"{n_tools}: {preview}"
        table.add_row(mark, agent.id, agent.role.value, tools_cell, agent.description)
    console.print(table)
    console.print(
        "[dim]Tip:[/] [cyan]/agents[/] [italic]id[/] lists all [bold]allowed_tools[/] "
        "for one agent.",
    )


def print_agent_tools_detail(console: Console, agent: AgentConfig) -> None:
    title = f"Agent [cyan]{agent.id}[/]"
    if not agent.allowed_tools:
        console.print(
            Panel(
                "[dim]No allowed_tools in config.[/]",
                title=title,
                border_style="cyan",
            ),
        )
        return
    lines = "\n".join(f"  • {t}" for t in agent.allowed_tools)
    console.print(
        Panel(
            lines,
            title=f"{title} · [dim]{len(agent.allowed_tools)} tools[/]",
            border_style="cyan",
        ),
    )


def print_last_turn_summary(
    console: Console,
    trace: list[dict[str, Any]] | None,
) -> None:
    if not trace:
        console.print(
            Panel(
                "[dim]No completed turn yet.[/] Send a message first.",
                title="Last turn",
                border_style="dim",
            ),
        )
        return
    out_lines: list[str] = []
    for ev in trace:
        line = format_live_event_line(ev, compact=True)
        if line:
            out_lines.append(line)
    if not out_lines:
        console.print(
            Panel(
                "[dim](No displayable steps in trace.)[/] Try [cyan]--trace[/] for raw JSON.",
                title="Last turn",
                border_style="dim",
            ),
        )
        return
    console.print(
        Panel(
            "\n".join(out_lines),
            title="[bold]Last turn[/] [dim](same style as live stream)[/]",
            border_style="dim",
        ),
    )


def process_slash_command(
    console: Console,
    raw: str,
    *,
    session_id: str,
    active_agent_id: str,
    config: AppConfig,
    metadata: dict[str, Any],
    on_persist: Callable[[], None],
    pending_approval_count: int = 0,
    agent_backend: str | None = None,
    allow_write: bool | None = None,
    approval_mode: str | None = None,
    auto_approve: bool | None = None,
    live_listen: bool | None = None,
    last_turn_trace: list[dict[str, Any]] | None = None,
) -> SlashCommandResult:
    """Handle leading-slash input. Returns how the REPL should proceed."""
    text = raw.strip()
    if not text.startswith("/"):
        return SlashCommandResult(action="run_query")
    parts = text.split(maxsplit=1)
    cmd = parts[0].lower()
    if cmd in {"/exit", "/quit"}:
        return SlashCommandResult(action="exit")
    if cmd == "/help":
        print_chat_help(console)
        return SlashCommandResult(action="continue_turn")
    if cmd == "/clear":
        console.clear()
        console.print(
            "[dim]Screen cleared.[/] "
            f"Session [bold]{session_id}[/] · [cyan]/session[/] · [cyan]/help[/]"
        )
        return SlashCommandResult(action="continue_turn")
    if cmd == "/session":
        print_session_info(
            console,
            session_id=session_id,
            active_agent_id=active_agent_id,
            director_agent_id=config.director_agent_id,
            orchestrate_via_director=config.orchestrate_via_director,
            agent_backend=agent_backend,
            allow_write=allow_write,
            approval_mode=approval_mode,
            auto_approve=auto_approve,
            live_listen=live_listen,
        )
        return SlashCommandResult(action="continue_turn")
    if cmd == "/last":
        print_last_turn_summary(console, last_turn_trace)
        return SlashCommandResult(action="continue_turn")
    if cmd == "/agents":
        rest_ag = (parts[1] if len(parts) > 1 else "").strip()
        if not rest_ag:
            print_agents_overview(console, config, active_agent_id=active_agent_id)
            return SlashCommandResult(action="continue_turn")
        want_id = rest_ag.split()[0]
        found = next((a for a in config.agents if a.id == want_id), None)
        if found is None:
            console.print(
                f"[red]Unknown agent[/] [bold]{want_id}[/]. "
                "Try [cyan]/agents[/] for ids.",
            )
        else:
            print_agent_tools_detail(console, found)
        return SlashCommandResult(action="continue_turn")
    if cmd in {"/learn-penpot", "/penpot-learn"}:
        learn_id = config.rag.penpot_learn_agent_id.strip()
        specialist = _agent_by_id(config, learn_id) if learn_id else None
        entry: str | None = None
        if learn_id and specialist is None:
            console.print(
                "[red]rag.penpot_learn_agent_id[/] does not match any agent — "
                "check [cyan]config.json[/]. Using director-sized learn prompt instead.",
            )
            turn_query = LEARN_PENPOT_KB_TURN_QUERY
        elif specialist is not None:
            turn_query = LEARN_SPECIALIST_KICKOFF
            entry = learn_id
            tools_sp = specialist.allowed_tools
            if "project_kb_record" not in tools_sp and "*" not in tools_sp:
                console.print(
                    "[yellow]Learn agent[/] [bold]"
                    f"{specialist.id}[/] has no [cyan]project_kb_record[/] — "
                    "KB auto-append will fail unless you add the tool.",
                )
        else:
            turn_query = LEARN_PENPOT_KB_TURN_QUERY

        if not config.rag.allow_kb_writes:
            console.print(
                "[yellow]rag.allow_kb_writes is false[/] — enable it so `project_kb_record` "
                "can append chunks; the model may still emit JSON for manual merge.",
            )
        if specialist is None:
            director = next(
                (a for a in config.agents if a.id == config.director_agent_id),
                None,
            )
            tools = director.allowed_tools if director else []
            if "project_kb_record" not in tools and "*" not in tools:
                console.print(
                    "[yellow]Director agent[/] [bold]"
                    f"{config.director_agent_id}[/] has no [cyan]project_kb_record[/] tool — "
                    "add it to [cyan]allowed_tools[/] for automatic KB writes.",
                )
        console.print(
            "[dim]Running Penpot → KB learning turn (structured chunks + visual notes)…[/]",
        )
        return SlashCommandResult(
            action="run_query",
            turn_query=turn_query,
            entry_agent_id=entry,
        )
    if cmd in {"/validate-penpot-learn", "/learn-penpot-validate"}:
        val_id = config.rag.penpot_learn_validate_agent_id.strip()
        validator = _agent_by_id(config, val_id) if val_id else None
        vent: str | None = None
        if val_id and validator is None:
            console.print(
                "[red]rag.penpot_learn_validate_agent_id[/] does not match any agent — "
                "using the built-in validate prompt on the director instead.",
            )
            vquery = VALIDATE_PENPOT_KB_TURN_QUERY
        elif validator is not None:
            vquery = VALIDATE_SPECIALIST_KICKOFF
            vent = val_id
            vt = validator.allowed_tools
            if "project_context_search" not in vt and "*" not in vt:
                console.print(
                    "[yellow]Validate agent[/] [bold]"
                    f"{validator.id}[/] has no [cyan]project_context_search[/] — "
                    "validation will be weaker without RAG reads.",
                )
        else:
            vquery = VALIDATE_PENPOT_KB_TURN_QUERY
        console.print(
            "[dim]Validating Penpot KB learning for this session (RAG + live canvas)…[/]",
        )
        return SlashCommandResult(
            action="run_query",
            turn_query=vquery,
            entry_agent_id=vent,
        )
    if cmd == "/mission":
        from orchestra_mission import (
            block_mission,
            cancel_mission,
            complete_mission,
            set_mission_auto_max_override,
            set_step_status,
            start_mission,
        )
        from orchestra_mission.models import MissionStepStatus

        rest = (parts[1] if len(parts) > 1 else "").strip()
        if not rest or rest.lower() == "status":
            print_mission_status(
                console,
                config=config,
                metadata=metadata,
                pending_approval_count=pending_approval_count,
            )
            return SlashCommandResult(action="continue_turn")
        if rest.lower() == "help":
            print_mission_help(console)
            return SlashCommandResult(action="continue_turn")
        head, _, tail = rest.partition(" ")
        sub = head.lower()
        arg = tail.strip()
        if sub == "start":
            if not config.mission.enabled:
                console.print("[red]Enable mission.enabled in config.json first.[/]")
                return SlashCommandResult(action="continue_turn")
            if "|" in arg:
                title, _, obj = arg.partition("|")
                title, obj = title.strip(), obj.strip()
            else:
                title = arg.strip()
                obj = ""
            if not title:
                console.print("[red]Usage:[/] /mission start Title [| objective]")
                return SlashCommandResult(action="continue_turn")
            start_mission(
                metadata,
                title=title,
                objective=obj,
                steps=None,
                cfg=config.mission,
            )
            on_persist()
            console.print(f"[green]Mission started:[/] {title}")
            return SlashCommandResult(action="continue_turn")
        if sub == "complete":
            m = complete_mission(metadata)
            if m is None:
                console.print("[red]No mission to complete.[/]")
            else:
                on_persist()
                console.print("[green]Mission marked completed.[/]")
            return SlashCommandResult(action="continue_turn")
        if sub == "cancel":
            m = cancel_mission(metadata)
            if m is None:
                console.print("[red]No mission to cancel.[/]")
            else:
                on_persist()
                console.print("[yellow]Mission cancelled.[/]")
            return SlashCommandResult(action="continue_turn")
        if sub == "block":
            m = block_mission(metadata, reason=arg)
            if m is None:
                console.print("[red]No mission to block.[/]")
            else:
                on_persist()
                console.print("[yellow]Mission blocked.[/]")
            return SlashCommandResult(action="continue_turn")
        if sub == "step":
            bits = arg.split(maxsplit=2)
            if len(bits) < 2:
                console.print(
                    "[red]Usage:[/] /mission step done|block|skip step_id [reason]",
                )
                return SlashCommandResult(action="continue_turn")
            op_raw, sid, reason = bits[0], bits[1], bits[2] if len(bits) > 2 else ""
            op = op_raw.lower()
            mapping = {
                "done": MissionStepStatus.done,
                "block": MissionStepStatus.blocked,
                "skip": MissionStepStatus.skipped,
            }
            if op not in mapping:
                console.print("[red]step op must be done, block, or skip.[/]")
                return SlashCommandResult(action="continue_turn")
            updated = set_step_status(metadata, sid, mapping[op], reason=reason)
            if updated is None:
                console.print("[red]No mission or unknown step id.[/]")
            else:
                on_persist()
                console.print(f"[green]Step {sid} → {mapping[op].value}[/]")
            return SlashCommandResult(action="continue_turn")
        if sub == "auto":
            if arg.lower() in {"off", "none", "0", ""}:
                set_mission_auto_max_override(metadata, None)
                on_persist()
                console.print("[dim]Cleared mission auto max override.[/]")
                return SlashCommandResult(action="continue_turn")
            try:
                n = int(arg.split()[0])
            except (ValueError, IndexError):
                console.print("[red]Usage:[/] /mission auto N | off")
                return SlashCommandResult(action="continue_turn")
            if n <= 0:
                set_mission_auto_max_override(metadata, None)
            else:
                set_mission_auto_max_override(metadata, n)
            on_persist()
            console.print(f"[green]Mission auto max override =[/] {n if n > 0 else 'off'}")
            return SlashCommandResult(action="continue_turn")
        console.print(f"[red]Unknown /mission subcommand:[/] {sub}. Try /mission help.")
        return SlashCommandResult(action="continue_turn")
    console.print(
        Panel(
            f"Unknown command [bold]{cmd}[/]. Try [cyan]/help[/].",
            border_style="red",
        ),
    )
    return SlashCommandResult(action="continue_turn")
