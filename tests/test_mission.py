"""Mission package, executor tool, Typer mission commands, and metadata."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console
from test_executor import FakeTransport
from typer.testing import CliRunner

from orchestra_cli.chat_ui import process_slash_command
from orchestra_cli.learn_penpot_kb import (
    LEARN_SPECIALIST_KICKOFF,
    VALIDATE_PENPOT_KB_TURN_QUERY,
    VALIDATE_SPECIALIST_KICKOFF,
)
from orchestra_cli.main import _execute_turn, _RuntimeContext
from orchestra_cli.mission_commands import mission_app
from orchestra_config import load_config_from_dict
from orchestra_core import AgentCliBackend, AgentRuntime
from orchestra_core.executors import DeterministicAgentExecutor
from orchestra_core.models import AgentState
from orchestra_mission import (
    dump_mission_to_metadata,
    load_mission_from_metadata,
    mission_step_summary_hash,
    sync_mission_from_assistant_footer,
)
from orchestra_mission.actions import apply_mission_actions, apply_tool_arguments
from orchestra_mission.controller import (
    block_mission,
    cancel_mission,
    complete_mission,
    inject_mission_prefix,
    mission_blocking_reason,
    mission_is_active,
    set_step_status,
    start_mission,
    templates_from_pairs,
)
from orchestra_mission.footer import FooterParseError, parse_mission_footer, strip_mission_footer
from orchestra_mission.metadata import (
    get_mission_auto_max_override,
    set_mission_auto_max_override,
)
from orchestra_mission.models import (
    Mission,
    MissionStatus,
    MissionStep,
    MissionStepStatus,
    all_steps_terminal,
)
from orchestra_orchestrator import ApprovalMode
from orchestra_state import SessionStore


def _mcfg() -> dict:
    return {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "agents": [
            {
                "id": "director",
                "description": "d",
                "system_prompt": "p",
                "allowed_tools": ["penpot_kb_search"],
                "can_delegate": True,
            }
        ],
        "director_agent_id": "director",
        "mission": {
            "enabled": True,
            "max_auto_iterations": 5,
            "inject_into_queries": True,
            "parse_assistant_footer": True,
            "require_all_steps_done": True,
        },
    }


def test_models_terminal_and_hash() -> None:
    m = Mission(title="x", steps=[])
    assert all_steps_terminal(m) is True
    m2 = Mission(
        title="y",
        steps=[
            MissionStep(id="a", title="a", status=MissionStepStatus.done),
            MissionStep(id="b", title="b", status=MissionStepStatus.skipped),
        ],
    )
    assert all_steps_terminal(m2) is True
    m3 = Mission(
        title="z",
        steps=[MissionStep(id="a", title="a", status=MissionStepStatus.pending)],
    )
    assert all_steps_terminal(m3) is False
    assert "mis_" in mission_step_summary_hash(m3)


def test_metadata_roundtrip() -> None:
    meta: dict = {}
    m = Mission(title="t", status=MissionStatus.active, steps=[])
    dump_mission_to_metadata(meta, m)
    assert load_mission_from_metadata(meta) is not None
    dump_mission_to_metadata(meta, None)
    assert load_mission_from_metadata(meta) is None


def test_metadata_invalid() -> None:
    assert load_mission_from_metadata({"mission": "bad"}) is None
    meta: dict = {}
    assert get_mission_auto_max_override({}) is None
    set_mission_auto_max_override(meta, 3)
    assert get_mission_auto_max_override(meta) == 3
    set_mission_auto_max_override(meta, None)
    assert get_mission_auto_max_override(meta) is None
    set_mission_auto_max_override(meta, -1)
    assert get_mission_auto_max_override(meta) is None


def test_footer_parse_and_strip() -> None:
    body = 'Hello\n<!-- orchestra_mission: {"version": 1, "actions": []} -->'
    assert parse_mission_footer(body) == []
    assert strip_mission_footer(body) == "Hello"
    assert parse_mission_footer("no footer") is None
    bad = '<!-- orchestra_mission: {broken -->'
    with pytest.raises(FooterParseError):
        parse_mission_footer(bad)
    bad2 = '<!-- orchestra_mission: {"version": 2} -->'
    with pytest.raises(FooterParseError):
        parse_mission_footer(bad2)
    bad3 = '<!-- orchestra_mission: {"version": 1, "actions": "nope"} -->'
    with pytest.raises(FooterParseError):
        parse_mission_footer(bad3)


def test_apply_actions_and_tool() -> None:
    m = Mission(
        title="t",
        status=MissionStatus.active,
        steps=[
            MissionStep(id="p", title="p"),
            MissionStep(id="q", title="q"),
        ],
    )
    m2, tr = apply_mission_actions(
        m,
        [{"type": "step_done", "step_id": "p"}],
        require_all_steps_done=True,
    )
    assert tr
    assert m2.steps[0].status == MissionStepStatus.done
    m3, _ = apply_mission_actions(
        m2,
        [{"type": "step_block", "step_id": "q", "reason": "r"}],
        require_all_steps_done=True,
    )
    assert m3.status == MissionStatus.blocked
    m4, _ = apply_mission_actions(
        Mission(
            title="s",
            status=MissionStatus.active,
            steps=[MissionStep(id="a", title="a", status=MissionStepStatus.done)],
        ),
        [{"type": "mission_complete"}],
        require_all_steps_done=True,
    )
    assert m4.status == MissionStatus.completed
    m5, _ = apply_mission_actions(
        Mission(
            title="s2",
            status=MissionStatus.active,
            steps=[MissionStep(id="a", title="a")],
        ),
        [{"type": "mission_complete"}],
        require_all_steps_done=True,
    )
    assert m5.status == MissionStatus.active
    m6, _ = apply_mission_actions(
        m5,
        [{"type": "step_skip", "step_id": "a"}],
        require_all_steps_done=True,
    )
    assert m6.steps[0].status == MissionStepStatus.skipped
    m7, _ = apply_mission_actions(
        Mission(title="mb", status=MissionStatus.active, steps=[]),
        [{"type": "mission_block", "reason": "x"}],
        require_all_steps_done=True,
    )
    assert m7.status == MissionStatus.blocked
    _, tr2 = apply_mission_actions(
        m,
        [{"type": "step_done", "step_id": "unknown"}],
        require_all_steps_done=True,
    )
    assert tr2 == []
    _, tr3 = apply_mission_actions(
        m,
        [{"type": "noop"}],
        require_all_steps_done=True,
    )
    assert tr3 == []
    same, tr4 = apply_tool_arguments(
        m,
        {"action": "noop"},
        require_all_steps_done=True,
    )
    assert tr4 == [] and same.id == m.id
    same2, trx = apply_tool_arguments(
        m,
        {"action": "weird_action"},
        require_all_steps_done=True,
    )
    assert trx == [] and same2.id == m.id
    m8, tr5 = apply_tool_arguments(
        m,
        {"action": "step_done", "step_id": "p"},
        require_all_steps_done=True,
    )
    assert tr5


def test_sync_footer_branches() -> None:
    m = Mission(title="t", status=MissionStatus.active, steps=[MissionStep(id="a", title="a")])
    u, tr, err, seen = sync_mission_from_assistant_footer(
        "x",
        None,
        require_all_steps_done=True,
    )
    assert u is None and tr == [] and err is None and seen is False
    u2, tr2, err2, seen2 = sync_mission_from_assistant_footer(
        "x",
        m,
        require_all_steps_done=True,
    )
    assert u2 is not None and tr2 == [] and err2 is None and seen2 is False


def test_controller_flow() -> None:
    cfg = load_config_from_dict(_mcfg()).mission
    meta: dict = {}
    m = start_mission(meta, title="T", objective="O", steps=None, cfg=cfg)
    assert mission_is_active(m)
    assert "MISSION" in inject_mission_prefix("hi", load_mission_from_metadata(meta))
    cancel_mission(meta)
    assert load_mission_from_metadata(meta).status == MissionStatus.cancelled
    start_mission(meta, title="T2", objective="", steps=None, cfg=cfg)
    complete_mission(meta)
    assert load_mission_from_metadata(meta).status == MissionStatus.completed
    start_mission(meta, title="T3", objective="", steps=None, cfg=cfg)
    block_mission(meta, reason="b")
    assert load_mission_from_metadata(meta).status == MissionStatus.blocked
    meta2: dict = {}
    start_mission(meta2, title="S", objective="", steps=None, cfg=cfg)
    set_step_status(meta2, "plan", MissionStepStatus.done)
    assert mission_blocking_reason(pending_approval_count=1) is not None
    assert mission_blocking_reason(pending_approval_count=0) is None
    pairs = templates_from_pairs([("x", "X")])
    assert pairs[0].id == "x"


def test_executor_mission_report() -> None:
    cfg = load_config_from_dict(_mcfg())
    store = __import__("orchestra_rag", fromlist=["InMemoryVectorStore"]).InMemoryVectorStore()
    from orchestra_config import RetryConfig
    from orchestra_mcp import PenpotMcpClient
    from orchestra_rag import HybridRetriever

    executor = DeterministicAgentExecutor(
        agent=cfg.agents[0],
        penpot_client=PenpotMcpClient(FakeTransport(), RetryConfig()),
        retriever=HybridRetriever(store=store),
    )
    rt = AgentRuntime(config=cfg, executors={"director": executor})
    executor.runtime = rt
    meta: dict = {}
    start_mission(meta, title="m", objective="", steps=None, cfg=cfg.mission)
    state = AgentState(active_agent_id="director", metadata=meta)
    out = executor.run("MISSION_REPORT step_done plan", state)
    assert "orchestra_mission_report" in out
    assert load_mission_from_metadata(meta).steps[0].status == MissionStepStatus.done


def test_mission_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = CliRunner()
    monkeypatch.chdir(tmp_path)
    cfg = _mcfg()
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    store = SessionStore(root=Path(".orchestra/sessions"))
    store.save_state("s1", AgentState(active_agent_id="director"))
    r = cli.invoke(
        mission_app,
        ["start", "--session-id", "s1", "--title", "CLI", "--objective", "O"],
    )
    assert r.exit_code == 0
    r2 = cli.invoke(mission_app, ["status", "--session-id", "s1"])
    assert r2.exit_code == 0
    r3 = cli.invoke(mission_app, ["export", "--session-id", "s1"])
    assert r3.exit_code == 0 and "CLI" in r3.output
    r4 = cli.invoke(
        mission_app,
        ["step", "--session-id", "s1", "--id", "plan", "--status", "done"],
    )
    assert r4.exit_code == 0
    r5 = cli.invoke(mission_app, ["complete", "--session-id", "s1"])
    assert r5.exit_code == 0
    store.save_state("s2", AgentState(active_agent_id="director"))
    cli.invoke(mission_app, ["start", "--session-id", "s2", "--title", "X"])
    r6 = cli.invoke(mission_app, ["cancel", "--session-id", "s2"])
    assert r6.exit_code == 0
    r7 = cli.invoke(mission_app, ["export", "--session-id", "missing"])
    assert r7.exit_code == 1


def test_mission_cli_start_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = CliRunner()
    monkeypatch.chdir(tmp_path)
    c = _mcfg()
    c["mission"]["enabled"] = False
    (tmp_path / "config.json").write_text(json.dumps(c), encoding="utf-8")
    SessionStore(root=Path(".orchestra/sessions")).save_state(
        "s1", AgentState(active_agent_id="director")
    )
    r = cli.invoke(
        mission_app,
        ["start", "--session-id", "s1", "--title", "T"],
    )
    assert r.exit_code != 0


def test_slash_passthrough_and_exit() -> None:
    cfg = load_config_from_dict(_mcfg())
    console = Console(file=StringIO(), width=80)
    passthrough = process_slash_command(
        console,
        "plain user text",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata={},
        on_persist=lambda: None,
    )
    assert passthrough.action == "run_query"
    assert passthrough.turn_query is None
    exiting = process_slash_command(
        console,
        "/exit",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata={},
        on_persist=lambda: None,
    )
    assert exiting.action == "exit"


def test_slash_unknown_command() -> None:
    cfg = load_config_from_dict(_mcfg())
    console = Console(file=StringIO(), width=80)
    unknown = process_slash_command(
        console,
        "/not-a-real-orchestra-command",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata={},
        on_persist=lambda: None,
    )
    assert unknown.action == "continue_turn"


def test_chat_learn_penpot_slash() -> None:
    cfg = load_config_from_dict(_mcfg())
    console = Console(file=StringIO(), width=80)
    out = process_slash_command(
        console,
        "/learn-penpot",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata={},
        on_persist=lambda: None,
    )
    assert out.action == "run_query"
    assert out.turn_query is not None
    assert "Penpot project learning" in out.turn_query
    alias = process_slash_command(
        console,
        "/penpot-learn",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata={},
        on_persist=lambda: None,
    )
    assert alias.turn_query == out.turn_query


def test_chat_validate_penpot_learn_slash() -> None:
    cfg = load_config_from_dict(_mcfg())
    console = Console(file=StringIO(), width=80)
    out = process_slash_command(
        console,
        "/validate-penpot-learn",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata={},
        on_persist=lambda: None,
    )
    assert out.action == "run_query"
    assert out.turn_query == VALIDATE_PENPOT_KB_TURN_QUERY
    assert out.entry_agent_id is None
    alias = process_slash_command(
        console,
        "/learn-penpot-validate",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata={},
        on_persist=lambda: None,
    )
    assert alias.turn_query == out.turn_query


def test_chat_validate_with_specialist_config() -> None:
    m = _mcfg()
    m["agents"].append(
        {
            "id": "penpot-kb-validator",
            "description": "v",
            "system_prompt": "sp",
            "allowed_tools": ["project_context_search"],
        },
    )
    m["rag"] = {
        "allow_kb_writes": False,
        "kb_write_namespaces": ["project-context"],
        "penpot_learn_validate_agent_id": "penpot-kb-validator",
    }
    cfg = load_config_from_dict(m)
    console = Console(file=StringIO(), width=80)
    out = process_slash_command(
        console,
        "/validate-penpot-learn",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata={},
        on_persist=lambda: None,
    )
    assert out.entry_agent_id == "penpot-kb-validator"
    assert out.turn_query == VALIDATE_SPECIALIST_KICKOFF


def test_chat_learn_with_specialist_config() -> None:
    m = _mcfg()
    m["agents"].append(
        {
            "id": "penpot-kb-learner",
            "description": "l",
            "system_prompt": "sp",
            "allowed_tools": ["project_kb_record"],
        },
    )
    m["rag"] = {
        "allow_kb_writes": True,
        "kb_write_namespaces": ["project-context"],
        "penpot_learn_agent_id": "penpot-kb-learner",
    }
    cfg = load_config_from_dict(m)
    console = Console(file=StringIO(), width=80)
    out = process_slash_command(
        console,
        "/learn-penpot",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata={},
        on_persist=lambda: None,
    )
    assert out.entry_agent_id == "penpot-kb-learner"
    assert out.turn_query == LEARN_SPECIALIST_KICKOFF


def test_chat_learn_penpot_slash_kb_ready_config() -> None:
    """Exercise /learn-penpot when KB write warnings are not emitted."""
    m = _mcfg()
    m["rag"] = {"allow_kb_writes": True, "kb_write_namespaces": ["project-context"]}
    m["agents"][0]["allowed_tools"] = ["project_kb_record"]
    cfg = load_config_from_dict(m)
    console = Console(file=StringIO(), width=80)
    out = process_slash_command(
        console,
        "/learn-penpot",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata={},
        on_persist=lambda: None,
    )
    assert out.action == "run_query"
    assert out.turn_query is not None


def test_chat_mission_slash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_config_from_dict(_mcfg())
    buf = StringIO()
    console = Console(file=buf, width=100)
    meta: dict = {}
    saved: list[int] = []

    def persist() -> None:
        saved.append(1)

    assert (
        process_slash_command(
            console,
            "/mission help",
            session_id="s",
            active_agent_id="director",
            config=cfg,
            metadata=meta,
            on_persist=persist,
        ).action
        == "continue_turn"
    )
    process_slash_command(
        console,
        "/mission start A | B",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata=meta,
        on_persist=persist,
    )
    assert saved
    process_slash_command(
        console,
        "/mission",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata=meta,
        on_persist=persist,
    )
    process_slash_command(
        console,
        "/mission step done plan",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata=meta,
        on_persist=persist,
    )
    process_slash_command(
        console,
        "/mission auto 2",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata=meta,
        on_persist=persist,
    )
    process_slash_command(
        console,
        "/mission auto off",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata=meta,
        on_persist=persist,
    )
    process_slash_command(
        console,
        "/mission complete",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata=meta,
        on_persist=persist,
    )
    c_off = load_config_from_dict({**_mcfg(), "mission": {"enabled": False}})
    process_slash_command(
        console,
        "/mission start X",
        session_id="s",
        active_agent_id="director",
        config=c_off,
        metadata={},
        on_persist=persist,
    )
    process_slash_command(
        console,
        "/mission bogus",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata=meta,
        on_persist=persist,
    )
    process_slash_command(
        console,
        "/mission step done",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata=meta,
        on_persist=persist,
    )
    process_slash_command(
        console,
        "/mission auto",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata=meta,
        on_persist=persist,
    )
    process_slash_command(
        console,
        "/mission cancel",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata={},
        on_persist=persist,
    )
    process_slash_command(
        console,
        "/mission block stuck",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata=meta,
        on_persist=persist,
    )


def test_runtime_context_mission_footer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(_mcfg()), encoding="utf-8")

    def fake_run_turn(self: object, user_query: str, state: AgentState) -> str:
        from orchestra_core.models import Message, MessageRole

        state.messages.append(Message(role=MessageRole.user, content=user_query))
        state.messages.append(Message(role=MessageRole.assistant, content="r"))
        return (
            'r\n<!-- orchestra_mission: {"version":1,'
            '"actions":[{"type":"step_done","step_id":"plan"}]} -->'
        )

    monkeypatch.setattr(
        "orchestra_core.runtime.AgentRuntime.run_turn",
        fake_run_turn,
    )
    ctx = _RuntimeContext(
        config_path=tmp_path / "config.json",
        session_id="rc1",
        allow_write=False,
        agent_cli_backend=AgentCliBackend.deterministic,
        approval_mode=ApprovalMode.strict,
        auto_approve=True,
    )
    try:
        start_mission(
            ctx.state.metadata,
            title="t",
            objective="",
            steps=None,
            cfg=ctx.config.mission,
        )
        ctx.run_turn("hello")
        lm = load_mission_from_metadata(ctx.state.metadata)
        assert lm is not None
        assert lm.steps[0].status == MissionStepStatus.done
    finally:
        ctx.close()


def test_execute_turn_mission_auto(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(_mcfg()), encoding="utf-8")

    def _auto(
        self: object,
        initial_query: str,
        *,
        max_iterations: int,
    ) -> list[tuple[str, list[dict[str, object]]]]:
        return [(f"{initial_query}-auto", [])]

    monkeypatch.setattr(_RuntimeContext, "run_mission_auto", _auto)
    res, tr = _execute_turn(
        query="q",
        config_path=tmp_path / "config.json",
        session_id="s9",
        allow_write=False,
        agent_cli_backend=AgentCliBackend.deterministic,
        approval_mode=ApprovalMode.strict,
        auto_approve=True,
        mission_auto=True,
        mission_auto_max=2,
    )
    assert res == "q-auto" and tr == []


def test_runtime_context_footer_parse_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(_mcfg()), encoding="utf-8")

    def bad_footer(self: object, user_query: str, state: AgentState) -> str:
        return "<!-- orchestra_mission: {broken -->"

    monkeypatch.setattr(
        "orchestra_core.runtime.AgentRuntime.run_turn",
        bad_footer,
    )
    ctx = _RuntimeContext(
        config_path=tmp_path / "config.json",
        session_id="rc2",
        allow_write=False,
        agent_cli_backend=AgentCliBackend.deterministic,
        approval_mode=ApprovalMode.strict,
        auto_approve=True,
    )
    try:
        start_mission(
            ctx.state.metadata,
            title="t",
            objective="",
            steps=None,
            cfg=ctx.config.mission,
        )
        _res, tr = ctx.run_turn("x")
        assert any(
            isinstance(e.get("payload"), dict)
            and e.get("payload", {}).get("event") == "mission_footer_parse_error"
            for e in tr
        )
    finally:
        ctx.close()


def test_run_mission_auto_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(_mcfg()), encoding="utf-8")
    ctx = _RuntimeContext(
        config_path=tmp_path / "config.json",
        session_id="auto1",
        allow_write=False,
        agent_cli_backend=AgentCliBackend.deterministic,
        approval_mode=ApprovalMode.strict,
        auto_approve=True,
    )
    try:
        start_mission(
            ctx.state.metadata,
            title="t",
            objective="",
            steps=None,
            cfg=ctx.config.mission,
        )

        def steady(self: object, user_query: str, state: AgentState) -> str:
            from orchestra_core.models import Message, MessageRole

            state.messages.append(Message(role=MessageRole.user, content=user_query))
            state.messages.append(Message(role=MessageRole.assistant, content="x"))
            return "x"

        monkeypatch.setattr(
            "orchestra_core.runtime.AgentRuntime.run_turn",
            steady,
        )
        out = ctx.run_mission_auto("first", max_iterations=2)
        assert len(out) == 2
        ctx.approvals.create_item(
            session_id="auto1",
            agent_id="director",
            action_type="t",
            tool_name="x",
            arguments={},
        )
        blocked = ctx.run_mission_auto("q", max_iterations=2)
        assert blocked and blocked[0][0] == ""
    finally:
        ctx.close()


def test_mission_cli_custom_steps_and_status_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = CliRunner()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(_mcfg()), encoding="utf-8")
    SessionStore(root=Path(".orchestra/sessions")).save_state(
        "sx", AgentState(active_agent_id="director")
    )
    r = cli.invoke(
        mission_app,
        [
            "start",
            "--session-id",
            "sx",
            "--title",
            "T",
            "--step",
            "a:Alpha",
        ],
    )
    assert r.exit_code == 0
    st = cli.invoke(mission_app, ["status", "--session-id", "empty"])
    assert st.exit_code == 1
    bad_step = cli.invoke(
        mission_app,
        ["start", "--session-id", "sx", "--title", "Y", "--step", "bad"],
    )
    assert bad_step.exit_code != 0


def test_chat_mission_edge_branches() -> None:
    cfg = load_config_from_dict(_mcfg())
    console = Console(file=StringIO(), width=80)
    meta: dict = {}

    def persist() -> None:
        pass

    process_slash_command(
        console,
        "/mission complete",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata=meta,
        on_persist=persist,
    )
    process_slash_command(
        console,
        "/mission cancel",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata=meta,
        on_persist=persist,
    )
    process_slash_command(
        console,
        "/mission block x",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata=meta,
        on_persist=persist,
    )
    start_mission(meta, title="t", objective="", steps=None, cfg=cfg.mission)
    process_slash_command(
        console,
        "/mission step nope plan",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata=meta,
        on_persist=persist,
    )
    process_slash_command(
        console,
        "/mission step done unknown_step",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata=meta,
        on_persist=persist,
    )
    process_slash_command(
        console,
        "/mission auto bogus",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata=meta,
        on_persist=persist,
    )
    process_slash_command(
        console,
        "/mission start",
        session_id="s",
        active_agent_id="director",
        config=cfg,
        metadata=meta,
        on_persist=persist,
    )


def test_mission_cli_step_bad(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = CliRunner()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(_mcfg()), encoding="utf-8")
    SessionStore(root=Path(".orchestra/sessions")).save_state(
        "s1", AgentState(active_agent_id="director")
    )
    cli.invoke(mission_app, ["start", "--session-id", "s1", "--title", "T"])
    bad = cli.invoke(
        mission_app,
        ["step", "--session-id", "s1", "--id", "plan", "--status", "nope"],
    )
    assert bad.exit_code != 0
