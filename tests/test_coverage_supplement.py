"""Tests targeting branch coverage gaps in CLI helpers and ancillary commands."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from orchestra_acp import AcpRegistryCache
from orchestra_cli.live_format import format_live_event_line
from orchestra_cli.main import (
    _parse_tools_csv,
    _resolve_session_id,
    app,
)
from orchestra_events import EventType
from orchestra_orchestrator import ApprovalItem, ApprovalMode

runner = CliRunner()


def test_format_live_event_branches() -> None:
    assert "thinking" in format_live_event_line(
        {"event_type": "x", "actor_id": "a", "payload": {"event": "agent_started"}}
    )
    assert "planned" in format_live_event_line(
        {"event_type": "x", "payload": {"event": "planner_ready", "planned_count": 2}}
    )
    assert "skipped unavailable" in format_live_event_line(
        {"event_type": "x", "payload": {"event": "tool_skipped_unavailable", "tool": "t"}}
    )
    assert "drafting" in format_live_event_line(
        {"event_type": "x", "payload": {"event": "assistant_delta"}}
    )
    assert "done" in format_live_event_line(
        {"event_type": "x", "payload": {"event": "final_response"}}
    )
    assert "[live]" in format_live_event_line(
        {"event_type": "custom", "payload": {"event": "other"}}
    )
    assert "[live]" in format_live_event_line({"event_type": "e", "payload": "not-a-dict"})
    assert "mission updated" in format_live_event_line(
        {
            "event_type": EventType.mission_updated.value,
            "actor_id": "o",
            "payload": {"event": "mission_footer_applied"},
        },
    )
    assert "mission step" in format_live_event_line(
        {
            "event_type": EventType.mission_step_transition.value,
            "actor_id": "o",
            "payload": {"event": "mission_step_transition", "step_id": "plan"},
        },
    )
    assert "mission auto" in format_live_event_line(
        {
            "event_type": EventType.mission_auto_iteration.value,
            "actor_id": "o",
            "payload": {"event": "mission_auto_stopped"},
        },
    )
    assert "mission" in format_live_event_line(
        {
            "event_type": EventType.mission_updated.value,
            "actor_id": "a",
            "payload": {"event": "x"},
        },
        compact=True,
    )
    assert "KB write" in format_live_event_line(
        {
            "event_type": "x",
            "actor_id": "a",
            "payload": {"event": "tool_called_kb_write", "chunks_written": 2},
        },
        compact=True,
    )
    assert "KB chunk" in format_live_event_line(
        {
            "event_type": "x",
            "actor_id": "a",
            "payload": {"event": "tool_called_kb_write", "chunks_written": 1},
        },
    )


def test_parse_tools_csv_and_resolve_session_id() -> None:
    assert _parse_tools_csv(" a , , b ") == ["a", "b"]
    sid, auto = _resolve_session_id("  abc  ")
    assert sid == "abc" and auto is False
    sid2, auto2 = _resolve_session_id(None)
    assert auto2 is True
    assert sid2.startswith("session-")


def test_bridge_stdio_jsonrpc(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "penpot_mcp": {"mode": "host", "command": "", "args": [], "url": ""},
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
        "acp_enabled": False,
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")

    monkeypatch.setattr(
        "orchestra_cli.main._execute_turn",
        lambda **kwargs: ("turn-ok", [{"event": "trace"}]),
    )
    script = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/start", "params": {}}),
            json.dumps(
                {"jsonrpc": "2.0", "id": 3, "method": "turn/run", "params": {"query": "hi"}}
            ),
            json.dumps({"jsonrpc": "2.0", "id": 4, "method": "bogus"}),
        ]
    )
    result = runner.invoke(app, ["bridge-stdio", "--config-path", str(config_path)], input=script)
    assert result.exit_code == 0
    assert "orchestra-bridge" in result.output
    assert "turn-ok" in result.output
    assert "Unknown method" in result.output


def test_chat_skips_empty_lines(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "penpot_mcp": {"command": __import__("sys").executable, "args": [str(fixture)]},
        "agents": [
            {
                "id": "director",
                "description": "d",
                "system_prompt": "p",
                "allowed_tools": ["penpot_kb_search", "project_context_search"],
                "can_delegate": True,
            }
        ],
        "director_agent_id": "director",
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    result = runner.invoke(
        app,
        ["chat", "--config-path", str(config_path), "--session-id", "empty-lines", "--listen"],
        input="\n\nexit\n",
    )
    assert result.exit_code == 0
    assert "Chat ended." in result.output


def test_session_resume_invokes_chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_chat(**kwargs: object) -> None:
        calls.append(str(kwargs.get("session_id")))

    monkeypatch.setattr("orchestra_cli.main.chat", fake_chat)
    cfg = tmp_path / "config.json"
    cfg.write_text("{}", encoding="utf-8")
    result = runner.invoke(app, ["session-resume", "sess-1", "--config-path", str(cfg)])
    assert result.exit_code == 0
    assert calls == ["sess-1"]


def test_agent_use_updates_or_errors(tmp_path: Path) -> None:
    with runner.isolated_filesystem(temp_dir=tmp_path):
        store_root = Path(".orchestra/sessions")
        store_root.mkdir(parents=True, exist_ok=True)
        from orchestra_state import SessionStore

        SessionStore(root=store_root).save_state(
            "exists", __import__("orchestra_core.models").models.AgentState(active_agent_id="a")
        )  # noqa: E501

        ok = runner.invoke(app, ["agent-use", "exists", "director"])
        assert ok.exit_code == 0
        assert "Active agent set" in ok.output

        bad = runner.invoke(app, ["agent-use", "missing-session", "director"])
        assert bad.exit_code != 0


def test_reject_command(tmp_path: Path) -> None:
    with runner.isolated_filesystem(temp_dir=tmp_path):
        from orchestra_state import SessionStore

        store = SessionStore(root=Path(".orchestra/sessions"))
        item = ApprovalItem.create(
            session_id="rj",
            agent_id="a",
            action_type="penpot_tool_call",
            tool_name="t",
            arguments={},
        )
        store.save_approvals("rj", [item])
        res = runner.invoke(app, ["reject", "rj", item.id])
        assert res.exit_code == 0
        assert "Rejected" in res.output


def test_approvals_list_all_sessions(tmp_path: Path) -> None:
    with runner.isolated_filesystem(temp_dir=tmp_path):
        from orchestra_state import SessionStore

        store = SessionStore(root=Path(".orchestra/sessions"))
        p1 = ApprovalItem.create(
            session_id="s-a",
            agent_id="a",
            action_type="penpot_tool_call",
            tool_name="t",
            arguments={},
        )
        store.save_approvals("s-a", [p1])
        res = runner.invoke(app, ["approvals", "--session-id", "s-a"])
        assert res.exit_code == 0
        assert p1.id in res.output


def test_backends_list_triggers_sync_when_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_path = tmp_path / "registry.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"fetched_at": 0, "registry_url": "http://x", "payload": {"agents": []}}),
        encoding="utf-8",
    )

    class _CacheForTest(AcpRegistryCache):
        def __init__(self) -> None:
            super().__init__()
            self.cache_path = cache_path

        def sync(self, force: bool = False) -> dict[str, object]:  # noqa: ARG002
            return self.load()

    monkeypatch.setattr("orchestra_cli.main.AcpRegistryCache", _CacheForTest)

    res = runner.invoke(app, ["backends-list"])
    assert res.exit_code == 0


def test_run_with_acp_disabled_forces_deterministic(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "penpot_mcp": {"command": __import__("sys").executable, "args": [str(fixture)]},
        "agents": [
            {
                "id": "director",
                "description": "d",
                "system_prompt": "p",
                "allowed_tools": [
                    "get-current-page",
                    "get-selected-shapes",
                    "project_context_search",
                    "penpot_kb_search",
                ],
                "can_delegate": True,
            }
        ],
        "director_agent_id": "director",
        "acp_enabled": False,
        "agent_cli_backend": "cursor",
    }
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    res = runner.invoke(
        app,
        ["run", "Analyze current project", "--config-path", str(p), "--session-id", "acp-off"],
    )
    assert res.exit_code == 0


def test_run_with_agent_cli_override_non_deterministic(tmp_path: Path) -> None:
    """Exercise _RuntimeContext branch that pins ACP primary to the selected CLI backend."""
    fixture = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "penpot_mcp": {"command": __import__("sys").executable, "args": [str(fixture)]},
        "agents": [
            {
                "id": "director",
                "description": "d",
                "system_prompt": "p",
                "allowed_tools": ["penpot_kb_search", "project_context_search"],
                "can_delegate": True,
            }
        ],
        "director_agent_id": "director",
        "acp_enabled": True,
    }
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    res = runner.invoke(
        app,
        [
            "run",
            "Hello",
            "--config-path",
            str(p),
            "--session-id",
            "cli-override",
            "--agent-cli",
            "codex",
        ],
    )
    assert res.exit_code == 0


def test_context_apply_penpot_patch_from_trace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Cover penpot context aggregation when tool payloads include structured content."""
    from orchestra_cli.main import _RuntimeContext
    from orchestra_events import EventType

    fixture = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "penpot_mcp": {"command": __import__("sys").executable, "args": [str(fixture)]},
        "agents": [
            {
                "id": "director",
                "description": "d",
                "system_prompt": "p",
                "allowed_tools": ["get-current-page"],
                "can_delegate": True,
            }
        ],
        "director_agent_id": "director",
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")

    trace = [
        {
            "event_type": EventType.tool_penpot_call_completed.value,
            "payload": {
                "tool": "get-current-page",
                "payload": {
                    "content": [{"type": "text", "text": "page-a"}],
                },
            },
        }
    ]
    ctx = _RuntimeContext(
        config_path=path,
        session_id="pc",
        allow_write=False,
        agent_cli_backend=None,
        approval_mode=ApprovalMode.strict,
        auto_approve=False,
    )
    ctx._apply_penpot_context_updates(trace)  # noqa: SLF001
    assert ctx.penpot_context["total_entities"] >= 1


def test_auto_approve_resolves_pending_mutation(tmp_path: Path) -> None:
    """Cover approval auto-approve path inside _RuntimeContext._request_approval."""
    from orchestra_cli.main import _RuntimeContext

    fixture = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "penpot_mcp": {"command": __import__("sys").executable, "args": [str(fixture)]},
        "policy": {"write_mode": "allow", "max_tool_calls_per_turn": 6},
        "agents": [
            {
                "id": "director",
                "description": "d",
                "system_prompt": "p",
                "allowed_tools": ["update-shape"],
                "can_delegate": True,
            }
        ],
        "director_agent_id": "director",
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")

    fake_client = MagicMock()

    class FakeExec:
        def __init__(self) -> None:
            self.last_trace: list[dict[str, object]] = []

        def run(self, query: str, state: object) -> str:
            return "ok"

    class WrappedCli:
        def __init__(self, fb: FakeExec) -> None:
            self.fallback = fb

        def run(self, query: str, state: object) -> str:
            return self.fallback.run(query, state)

    ctx = _RuntimeContext(
        config_path=path,
        session_id="auto-apr",
        allow_write=True,
        agent_cli_backend=None,
        approval_mode=ApprovalMode.strict,
        auto_approve=True,
    )
    ctx.penpot_client = fake_client  # noqa: SLF001
    ctx.executors = {"director": WrappedCli(FakeExec())}  # noqa: SLF001
    approved, _aid = ctx._request_approval("director", "update-shape", {}, "high")  # noqa: SLF001
    assert approved is True
