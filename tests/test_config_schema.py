from __future__ import annotations

import pytest

from orchestra_config import HostProfile, RagConfig, load_config_from_dict


def valid_config() -> dict:
    return {
        "host_profile": "cursor",
        "models": {
            "text_model": "gpt-4.1",
            "image_model": "gpt-image-1",
            "provider": "host-native",
        },
        "retry": {"retries": 1, "timeout_seconds": 1.5},
        "agents": [
            {
                "id": "director",
                "description": "Routes work",
                "system_prompt": "You are director",
                "allowed_tools": ["penpot_kb_search", "penpot_kb_search", " design_styles_search "],
                "can_delegate": True,
            }
        ],
        "director_agent_id": "director",
    }


def test_load_config_success_and_tool_normalization() -> None:
    config = load_config_from_dict(valid_config())
    assert config.host_profile is HostProfile.cursor
    assert config.agents[0].allowed_tools == ["penpot_kb_search", "design_styles_search"]


def test_load_config_rejects_blank_tool() -> None:
    raw = valid_config()
    raw["agents"][0]["allowed_tools"] = ["ok", " "]
    with pytest.raises(ValueError):
        load_config_from_dict(raw)


def test_load_config_rejects_duplicate_agent_ids() -> None:
    raw = valid_config()
    raw["agents"] = [raw["agents"][0], dict(raw["agents"][0])]
    with pytest.raises(ValueError):
        load_config_from_dict(raw)


def test_load_config_rejects_missing_director() -> None:
    raw = valid_config()
    raw["director_agent_id"] = "unknown"
    with pytest.raises(ValueError):
        load_config_from_dict(raw)


def test_load_config_accepts_host_mode_without_command() -> None:
    raw = valid_config()
    raw["penpot_mcp"] = {"mode": "host", "command": "", "args": []}
    config = load_config_from_dict(raw)
    assert config.penpot_mcp.mode == "host"


def test_load_config_rejects_invalid_mcp_mode() -> None:
    raw = valid_config()
    raw["penpot_mcp"] = {"mode": "invalid", "command": "penpot-mcp", "args": []}
    with pytest.raises(ValueError):
        load_config_from_dict(raw)


def test_load_config_accepts_remote_mode_with_url() -> None:
    raw = valid_config()
    raw["penpot_mcp"] = {
        "mode": "remote",
        "command": "",
        "args": [],
        "url": "http://localhost:8080/mcp",
    }
    config = load_config_from_dict(raw)
    assert config.penpot_mcp.mode == "remote"
    assert config.penpot_mcp.url == "http://localhost:8080/mcp"


def test_load_config_rejects_remote_mode_without_url() -> None:
    raw = valid_config()
    raw["penpot_mcp"] = {"mode": "remote", "command": "", "args": [], "url": ""}
    with pytest.raises(ValueError):
        load_config_from_dict(raw)


def test_load_config_accepts_agent_cli_backend_value() -> None:
    raw = valid_config()
    raw["agent_cli_backend"] = "cursor"
    config = load_config_from_dict(raw)
    assert config.agent_cli_backend.value == "cursor"


def test_load_config_rejects_invalid_agent_cli_backend() -> None:
    raw = valid_config()
    raw["agent_cli_backend"] = "invalid-backend"
    with pytest.raises(ValueError):
        load_config_from_dict(raw)


def test_load_config_accepts_agent_backend_object() -> None:
    raw = valid_config()
    raw["agent_backend"] = {
        "primary": "cursor",
        "fallbacks": ["codex", "deterministic"],
        "strategy": "capability-first",
        "allow_deterministic_fallback": True,
    }
    config = load_config_from_dict(raw)
    assert config.agent_backend.primary == "cursor"
    assert config.agent_backend.strategy.value == "capability-first"


def test_load_config_accepts_external_agent_timeout() -> None:
    raw = valid_config()
    raw["agent_backend"] = {
        "primary": "cursor",
        "fallbacks": [],
        "external_agent_timeout_seconds": 600,
    }
    config = load_config_from_dict(raw)
    assert config.agent_backend.external_agent_timeout_seconds == 600.0


def test_rag_allow_kb_writes_requires_non_empty_namespaces() -> None:
    with pytest.raises(ValueError, match="kb_write_namespaces"):
        RagConfig(allow_kb_writes=True, kb_write_namespaces=[])


def test_load_config_accepts_rag_block() -> None:
    raw = valid_config()
    raw["rag"] = {"kb_root": "k", "retrieval": "bm25", "allow_kb_writes": True}
    config = load_config_from_dict(raw)
    assert config.rag.kb_root == "k"
    assert config.rag.allow_kb_writes is True
