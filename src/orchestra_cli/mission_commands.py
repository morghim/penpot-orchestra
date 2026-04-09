"""Typer subcommands for session mission management."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from orchestra_config import AppConfig, load_config_from_dict
from orchestra_mission import (
    cancel_mission,
    complete_mission,
    load_mission_from_metadata,
    mission_step_summary_hash,
    set_step_status,
    start_mission,
)
from orchestra_mission.models import MissionStep, MissionStepStatus
from orchestra_state import SessionStore

mission_app = typer.Typer(help="Manage missions stored in session metadata.")
console = Console()


def _load_context(
    *,
    config_path: Path,
    session_id: str,
) -> tuple[AppConfig, SessionStore, dict]:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    config = load_config_from_dict(raw)
    store = SessionStore(root=Path(".orchestra/sessions"))
    state = store.load_state(
        session_id=session_id,
        default_agent_id=config.director_agent_id,
    )
    return config, store, state.metadata


def _save_meta(store: SessionStore, session_id: str, metadata: dict, agent_id: str) -> None:
    state = store.load_state(session_id=session_id, default_agent_id=agent_id)
    state.metadata = metadata
    store.save_state(session_id=session_id, state=state)


@mission_app.command("start")
def mission_start(
    session_id: Annotated[str, typer.Option(help="Session id")],
    title: Annotated[str, typer.Option(help="Mission title")],
    objective: Annotated[str, typer.Option(help="Mission objective")] = "",
    config_path: Annotated[Path, typer.Option(help="Config path")] = Path("config.json"),
    step: Annotated[
        list[str] | None,
        typer.Option(
            help="Step as id:title (repeatable); default template used if omitted",
        ),
    ] = None,
) -> None:
    """Start a mission on a session."""
    steps_opt = step or []
    config, store, metadata = _load_context(config_path=config_path, session_id=session_id)
    if not config.mission.enabled:
        raise typer.BadParameter("mission.enabled must be true in config.json")
    steps = None
    if steps_opt:
        parsed: list[MissionStep] = []
        for raw in steps_opt:
            if ":" not in raw:
                raise typer.BadParameter(f"Invalid --step {raw!r}; use id:title")
            sid, _, rest = raw.partition(":")
            parsed.append(
                MissionStep(
                    id=sid.strip(),
                    title=rest.strip() or sid.strip(),
                    description="",
                )
            )
        steps = parsed
    m = start_mission(
        metadata,
        title=title,
        objective=objective,
        steps=steps,
        cfg=config.mission,
    )
    _save_meta(store, session_id, metadata, config.director_agent_id)
    console.print(
        f"Mission [bold]{m.id}[/] started: [cyan]{m.title}[/] "
        f"([dim]{len(m.steps)} steps[/])"
    )


@mission_app.command("status")
def mission_status(
    session_id: Annotated[str, typer.Option(help="Session id")],
    config_path: Annotated[Path, typer.Option(help="Config path")] = Path("config.json"),
) -> None:
    """Print mission summary for a session."""
    config, _store, metadata = _load_context(config_path=config_path, session_id=session_id)
    m = load_mission_from_metadata(metadata)
    if m is None:
        console.print("[dim]No mission in session.[/]")
        raise typer.Exit(code=1)
    console.print_json(
        data={
            "id": m.id,
            "title": m.title,
            "objective": m.objective,
            "status": m.status.value,
            "summary": mission_step_summary_hash(m),
            "steps": [s.model_dump(mode="json") for s in m.steps],
        }
    )


@mission_app.command("export")
def mission_export(
    session_id: Annotated[str, typer.Option(help="Session id")],
    config_path: Annotated[Path, typer.Option(help="Config path")] = Path("config.json"),
) -> None:
    """Export mission JSON to stdout."""
    _config, _store, metadata = _load_context(config_path=config_path, session_id=session_id)
    m = load_mission_from_metadata(metadata)
    if m is None:
        typer.echo("{}")
        raise typer.Exit(code=1)
    typer.echo(json.dumps(m.model_dump(mode="json"), separators=(",", ":")))


@mission_app.command("step")
def mission_step(
    session_id: Annotated[str, typer.Option(help="Session id")],
    step_id: Annotated[str, typer.Option("--id", help="Step id")],
    status: Annotated[str, typer.Option(help="done|block|skip")],
    reason: Annotated[str, typer.Option(help="Reason for block")] = "",
    config_path: Annotated[Path, typer.Option(help="Config path")] = Path("config.json"),
) -> None:
    """Update a mission step status."""
    config, store, metadata = _load_context(config_path=config_path, session_id=session_id)
    st = status.strip().lower()
    mapping = {
        "done": MissionStepStatus.done,
        "block": MissionStepStatus.blocked,
        "skip": MissionStepStatus.skipped,
    }
    if st not in mapping:
        raise typer.BadParameter("status must be one of: done, block, skip")
    updated = set_step_status(metadata, step_id, mapping[st], reason=reason)
    if updated is None:
        console.print("[red]No mission or step not found.[/]")
        raise typer.Exit(code=1)
    _save_meta(store, session_id, metadata, config.director_agent_id)
    console.print(f"Step [cyan]{step_id}[/] set to [bold]{mapping[st].value}[/].")


@mission_app.command("complete")
def mission_complete_cmd(
    session_id: Annotated[str, typer.Option(help="Session id")],
    config_path: Annotated[Path, typer.Option(help="Config path")] = Path("config.json"),
) -> None:
    config, store, metadata = _load_context(config_path=config_path, session_id=session_id)
    m = complete_mission(metadata)
    if m is None:
        console.print("[red]No mission to complete.[/]")
        raise typer.Exit(code=1)
    _save_meta(store, session_id, metadata, config.director_agent_id)
    console.print(f"Mission [cyan]{m.id}[/] marked [bold]completed[/].")


@mission_app.command("cancel")
def mission_cancel_cmd(
    session_id: Annotated[str, typer.Option(help="Session id")],
    config_path: Annotated[Path, typer.Option(help="Config path")] = Path("config.json"),
) -> None:
    config, store, metadata = _load_context(config_path=config_path, session_id=session_id)
    m = cancel_mission(metadata)
    if m is None:
        console.print("[red]No mission to cancel.[/]")
        raise typer.Exit(code=1)
    _save_meta(store, session_id, metadata, config.director_agent_id)
    console.print(f"Mission [cyan]{m.id}[/] [bold]cancelled[/].")
