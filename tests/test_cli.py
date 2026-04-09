from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from orchestra_cli.main import app
from orchestra_core.models import AgentState
from orchestra_orchestrator import ApprovalItem
from orchestra_state import SessionStore

runner = CliRunner()


def test_doctor_command() -> None:
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "Diagnostics OK" in result.output


def test_run_command(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "penpot_mcp": {
            "command": sys.executable,
            "args": [str(fixture)],
        },
        "agents": [
            {
                "id": "director",
                "description": "Director",
                "system_prompt": "Director prompt",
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
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "run",
            "Help me analyze current project",
            "--config-path",
            str(config_path),
            "--session-id",
            "test-session",
        ],
    )
    assert result.exit_code == 0
    assert "Analysis complete." in result.output
    assert "Session: test-session" in result.output


def test_run_command_with_trace(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "penpot_mcp": {
            "command": sys.executable,
            "args": [str(fixture)],
        },
        "agents": [
            {
                "id": "director",
                "description": "Director",
                "system_prompt": "Director prompt",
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
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "run",
            "Help me analyze current project",
            "--config-path",
            str(config_path),
            "--session-id",
            "test-session-trace",
            "--trace",
        ],
    )
    assert result.exit_code == 0
    assert '"trace"' in result.output
    assert "tool_planned" in result.output
    assert "Session: test-session-trace" in result.output


def test_run_command_with_listen(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "penpot_mcp": {
            "command": sys.executable,
            "args": [str(fixture)],
        },
        "agents": [
            {
                "id": "director",
                "description": "Director",
                "system_prompt": "Director prompt",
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
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "run",
            "Help me analyze current project",
            "--config-path",
            str(config_path),
            "--session-id",
            "test-session-listen",
            "--listen",
        ],
    )
    assert result.exit_code == 0
    assert "director> planning tool:" in result.output


def test_run_command_with_listen_json(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "penpot_mcp": {
            "command": sys.executable,
            "args": [str(fixture)],
        },
        "agents": [
            {
                "id": "director",
                "description": "Director",
                "system_prompt": "Director prompt",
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
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "run",
            "Help me analyze current project",
            "--config-path",
            str(config_path),
            "--session-id",
            "test-session-listen-json",
            "--listen",
            "--listen-json",
        ],
    )
    assert result.exit_code == 0
    assert '"live"' in result.output
    assert "tool_planned" in result.output


def test_run_command_auto_creates_session_id(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "penpot_mcp": {
            "command": sys.executable,
            "args": [str(fixture)],
        },
        "agents": [
            {
                "id": "director",
                "description": "Director",
                "system_prompt": "Director prompt",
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
        [
            "run",
            "Analyze current project",
            "--config-path",
            str(config_path),
        ],
    )
    assert result.exit_code == 0
    assert "Created new session: session-" in result.output
    assert "Session: session-" in result.output


def test_run_command_with_host_mcp_mode(tmp_path: Path) -> None:
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "penpot_mcp": {
            "mode": "host",
            "command": "",
            "args": [],
        },
        "agents": [
            {
                "id": "director",
                "description": "Director",
                "system_prompt": "Director prompt",
                "allowed_tools": ["penpot_kb_search"],
                "can_delegate": True,
            }
        ],
        "director_agent_id": "director",
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "run",
            "Hello from host mode",
            "--config-path",
            str(config_path),
            "--session-id",
            "host-mode-session",
            "--trace",
        ],
    )
    assert result.exit_code == 0
    assert "Analysis complete." in result.output
    assert "mcp_discovery_failed" not in result.output


def test_chat_command_single_turn_with_trace(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "penpot_mcp": {
            "command": sys.executable,
            "args": [str(fixture)],
        },
        "agents": [
            {
                "id": "director",
                "description": "Director",
                "system_prompt": "Director prompt",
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
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "chat",
            "--config-path",
            str(config_path),
            "--session-id",
            "chat-session",
            "--trace",
        ],
        input="Analyze current project\nexit\n",
    )
    assert result.exit_code == 0
    assert "Orchestra chat started." in result.output
    assert "Analysis complete." in result.output
    assert '"trace"' in result.output
    assert "Chat ended." in result.output


def test_chat_command_auto_creates_session_id(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "penpot_mcp": {
            "command": sys.executable,
            "args": [str(fixture)],
        },
        "agents": [
            {
                "id": "director",
                "description": "Director",
                "system_prompt": "Director prompt",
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
        [
            "chat",
            "--config-path",
            str(config_path),
        ],
        input="Analyze current project\nexit\n",
    )
    assert result.exit_code == 0
    assert "Created new session: session-" in result.output
    assert "Session: session-" in result.output


def test_init_command(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "agents": [
            {
                "id": "director",
                "description": "Director",
                "system_prompt": "Director prompt",
                "allowed_tools": [],
                "can_delegate": True,
            }
        ],
        "director_agent_id": "director",
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    result = runner.invoke(app, ["init", "--config-path", str(config_path)])
    assert result.exit_code == 0
    assert "Config valid for host profile: cursor" in result.output


def test_init_interactive_generates_config(tmp_path) -> None:  # type: ignore[no-untyped-def]
    config_path = tmp_path / "generated-config.json"
    user_input = "\n".join(
        [
            "cursor",
            "gpt-4.1",
            "gpt-image-1",
            "host-native",
            "2",
            "8",
            "stdio",
            "python",
            "read_only",
            "cursor",
            "cursor",
            "codex",
            "priority-first",
            "y",
            "6",
            "penpot_kb_search,design_styles_search",
            "director",
            "Routes requests",
            "You are director",
            "director",
            "y",
            "designer",
            "Design specialist",
            "You are specialist",
            "design_styles_search",
            "implementer",
            "",
        ]
    )
    result = runner.invoke(
        app,
        ["init", "--interactive", "--config-path", str(config_path)],
        input=user_input,
    )
    assert result.exit_code == 0
    assert "Config generated at:" in result.output
    generated = json.loads(config_path.read_text(encoding="utf-8"))
    assert generated["host_profile"] == "cursor"
    assert generated["director_agent_id"] == "director"
    assert len(generated["agents"]) == 2


def test_init_interactive_reprompts_invalid_host(tmp_path) -> None:  # type: ignore[no-untyped-def]
    config_path = tmp_path / "generated-config.json"
    user_input = "\n".join(
        [
            "invalid-host",
            "cursor",
            "gpt-4.1",
            "gpt-image-1",
            "host-native",
            "2",
            "8",
            "stdio",
            "python",
            "read_only",
            "deterministic",
            "cursor",
            "codex",
            "priority-first",
            "y",
            "6",
            "penpot_kb_search",
            "director",
            "Routes requests",
            "You are director",
            "director",
            "n",
            "",
        ]
    )
    result = runner.invoke(
        app,
        ["init", "--interactive", "--config-path", str(config_path)],
        input=user_input,
    )
    assert result.exit_code == 0
    assert "Invalid host profile" in result.output
    generated = json.loads(config_path.read_text(encoding="utf-8"))
    assert len(generated["agents"]) == 1


def test_kb_build_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    shutil.copy(
        Path(__file__).resolve().parents[1] / "config.example.json",
        tmp_path / "config.json",
    )
    result = runner.invoke(app, ["kb-build", "penpot", "docs", "path tool", "bezier"])
    assert result.exit_code == 0
    assert "Indexed chunks: 2" in result.output


def test_kb_search_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    shutil.copy(
        Path(__file__).resolve().parents[1] / "config.example.json",
        tmp_path / "config.json",
    )
    runner.invoke(app, ["kb-build", "penpot", "docs", "path tool"])
    result = runner.invoke(app, ["kb-search", "penpot", "path", "--limit", "5"])
    assert result.exit_code == 0
    assert "path tool" in result.output


def test_hosts_render_config_command() -> None:
    result = runner.invoke(
        app,
        ["hosts-render-config", "cursor", "penpot-mcp", "orchestra-mcp"],
    )
    assert result.exit_code == 0
    assert '"mcpServers"' in result.output


def test_sessions_and_trace_commands(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "penpot_mcp": {
            "command": sys.executable,
            "args": [str(fixture)],
        },
        "agents": [
            {
                "id": "director",
                "description": "Director",
                "system_prompt": "Director prompt",
                "allowed_tools": ["penpot_kb_search", "project_context_search"],
                "can_delegate": True,
            }
        ],
        "director_agent_id": "director",
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    run_result = runner.invoke(
        app,
        [
            "run",
            "Analyze current project",
            "--config-path",
            str(config_path),
            "--session-id",
            "trace-test",
            "--trace",
        ],
    )
    assert run_result.exit_code == 0
    sessions_result = runner.invoke(app, ["sessions-list"])
    assert sessions_result.exit_code == 0
    assert "trace-test" in sessions_result.output
    show_result = runner.invoke(app, ["session-show", "trace-test"])
    assert show_result.exit_code == 0
    assert '"active_agent_id"' in show_result.output
    trace_result = runner.invoke(app, ["trace", "trace-test", "--limit", "1"])
    assert trace_result.exit_code == 0
    assert '"entries"' in trace_result.output


def test_approvals_commands(tmp_path: Path) -> None:
    with runner.isolated_filesystem(temp_dir=tmp_path):
        store = SessionStore(root=Path(".orchestra/sessions"))
        item = ApprovalItem.create(
            session_id="s1",
            agent_id="director",
            action_type="penpot_tool_call",
            tool_name="update-shape",
            arguments={"id": "shape-1"},
        )
        store.save_approvals("s1", [item])
        result = runner.invoke(app, ["approvals", "--session-id", "s1"])
        assert result.exit_code == 0
        assert item.id in result.output
        approve_result = runner.invoke(app, ["approve", "s1", item.id])
        assert approve_result.exit_code == 0
        assert "Approved" in approve_result.output


def test_agent_list_and_penpot_context_commands(tmp_path: Path) -> None:
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "agents": [
            {
                "id": "director",
                "description": "Director",
                "system_prompt": "Director prompt",
                "allowed_tools": [],
                "can_delegate": True,
                "role": "director",
            }
        ],
        "director_agent_id": "director",
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    result = runner.invoke(app, ["agent-list", "--config-path", str(config_path)])
    assert result.exit_code == 0
    assert '"role"' in result.output

    with runner.isolated_filesystem(temp_dir=tmp_path):
        store = SessionStore(root=Path(".orchestra/sessions"))
        store.save_state(
            "ctx",
            AgentState(
                active_agent_id="director",
                metadata={
                    "penpot_context": {
                        "total_entities": 1,
                        "entities_by_kind": {"page": 1},
                    }
                },
            ),
        )
        ctx_result = runner.invoke(app, ["penpot-context", "ctx"])
        assert ctx_result.exit_code == 0
        assert '"total_entities": 1' in ctx_result.output


def test_backends_cache_commands(tmp_path: Path) -> None:
    with runner.isolated_filesystem(temp_dir=tmp_path):
        cache_path = Path(".orchestra/registry/registry.json")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "fetched_at": 9999999999,
                    "registry_url": "http://example",
                    "payload": {
                        "agents": [
                            {"id": "cursor", "name": "Cursor"},
                            {"id": "codex", "name": "Codex"},
                        ]
                    },
                }
            ),
            encoding="utf-8",
        )
        list_result = runner.invoke(app, ["backends-list"])
        assert list_result.exit_code == 0
        assert '"cursor"' in list_result.output
        show_result = runner.invoke(app, ["backends-show", "codex"])
        assert show_result.exit_code == 0
        assert '"Codex"' in show_result.output


def test_backend_status_command_unsupported_backend() -> None:
    result = runner.invoke(app, ["backend-status", "unknown"])
    assert result.exit_code == 0
    assert '"ok": false' in result.output


def test_run_mission_auto_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "penpot_mcp": {"command": sys.executable, "args": [str(fixture)]},
        "agents": [
            {
                "id": "director",
                "description": "Director",
                "system_prompt": "Director prompt",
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
        "mission": {"enabled": True, "max_auto_iterations": 3},
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")

    def _auto(
        self: object,
        initial_query: str,
        *,
        max_iterations: int,
    ) -> list[tuple[str, list[dict[str, object]]]]:
        return [(f"{initial_query}-auto", [])]

    monkeypatch.setattr(
        "orchestra_cli.main._RuntimeContext.run_mission_auto",
        _auto,
    )
    result = runner.invoke(
        app,
        [
            "run",
            "hello",
            "--config-path",
            str(config_path),
            "--session-id",
            "mission-cli",
            "--mission-auto",
        ],
    )
    assert result.exit_code == 0
    assert "hello-auto" in result.output


def test_run_mission_auto_rejects_when_disabled(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "fake_mcp_server.py"
    cfg = {
        "host_profile": "cursor",
        "models": {"text_model": "t", "image_model": "i", "provider": "host-native"},
        "penpot_mcp": {"command": sys.executable, "args": [str(fixture)]},
        "agents": [
            {
                "id": "director",
                "description": "Director",
                "system_prompt": "Director prompt",
                "allowed_tools": ["penpot_kb_search"],
                "can_delegate": True,
            }
        ],
        "director_agent_id": "director",
        "acp_enabled": False,
        "mission": {"enabled": False, "max_auto_iterations": 3},
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "run",
            "hello",
            "--config-path",
            str(config_path),
            "--session-id",
            "m2",
            "--mission-auto",
        ],
    )
    assert result.exit_code != 0
