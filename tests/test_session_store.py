from __future__ import annotations

import json
from pathlib import Path

from orchestra_core.models import AgentState, Message, MessageRole
from orchestra_orchestrator import ApprovalItem
from orchestra_state import SessionStore


def test_session_store_load_default(tmp_path: Path) -> None:
    store = SessionStore(root=tmp_path)
    state = store.load_state("s1", default_agent_id="director")
    assert state.active_agent_id == "director"
    assert state.messages == []


def test_session_store_save_and_reload_and_transcript(tmp_path: Path) -> None:
    store = SessionStore(root=tmp_path)
    state = AgentState(active_agent_id="director")
    state.messages.append(Message(role=MessageRole.user, content="hello"))
    store.save_state("s2", state)
    loaded = store.load_state("s2", default_agent_id="x")
    assert loaded.active_agent_id == "director"
    assert loaded.messages[0].content == "hello"
    store.append_transcript("s2", {"event": "ok"})
    transcript = store.read_transcript("s2", limit=1)
    assert transcript[0]["event"] == "ok"
    assert store.list_sessions() == ["s2"]
    assert store.load_raw_session("s2")["active_agent_id"] == "director"
    assert (tmp_path / "sessions.db").exists()


def test_session_store_approvals_and_set_active_agent(tmp_path: Path) -> None:
    store = SessionStore(root=tmp_path)
    store.save_state("s3", AgentState(active_agent_id="director"))
    item = ApprovalItem.create(
        session_id="s3",
        agent_id="designer",
        action_type="penpot_tool_call",
        tool_name="update-shape",
        arguments={"id": "1"},
    )
    store.save_approvals("s3", [item])
    loaded = store.load_approvals("s3")
    assert loaded[0].id == item.id
    assert store.set_active_agent("s3", "designer")
    assert store.load_raw_session("s3")["active_agent_id"] == "designer"


def test_set_active_agent_unknown_session(tmp_path: Path) -> None:
    store = SessionStore(root=tmp_path)
    assert store.set_active_agent("missing", "director") is False


def test_session_store_migrate_legacy_json(tmp_path: Path) -> None:
    sid = "legacy-session"
    (tmp_path / f"{sid}.json").write_text(
        json.dumps(
            {
                "active_agent_id": "planner",
                "delegation_depth": 1,
                "metadata": {"k": "v"},
                "messages": [{"role": "user", "content": "hi", "metadata": {}}],
            }
        ),
        encoding="utf-8",
    )
    store = SessionStore(root=tmp_path)
    state = store.load_state(sid, default_agent_id="director")
    assert state.active_agent_id == "planner"


def test_session_store_legacy_json_invalid_payload(tmp_path: Path) -> None:
    sid = "badlegacy"
    (tmp_path / f"{sid}.json").write_text("[]", encoding="utf-8")
    store = SessionStore(root=tmp_path)
    state = store.load_state(sid, default_agent_id="fallback")
    assert state.active_agent_id == "fallback"


def test_backend_state_sqlite_and_file_sync(tmp_path: Path) -> None:
    store = SessionStore(root=tmp_path)
    store.save_backend_state({"backends": {"cursor": {"ok": True}}})
    loaded = store.load_backend_state()
    assert loaded["backends"]["cursor"]["ok"] is True
    path = store.backend_state_path()
    assert path.is_file()
    disk = json.loads(path.read_text(encoding="utf-8"))
    assert disk["backends"]["cursor"]["ok"] is True


def test_backend_state_fallback_json_file(tmp_path: Path) -> None:
    store = SessionStore(root=tmp_path)
    path = store.backend_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"backends":{"only":"file"}}', encoding="utf-8")
    assert store.load_backend_state()["backends"]["only"] == "file"


def test_backend_state_file_not_dict(tmp_path: Path) -> None:
    store = SessionStore(root=tmp_path)
    path = store.backend_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[]", encoding="utf-8")
    assert store.load_backend_state() == {"backends": {}}


def test_legacy_migration_skips_when_session_exists(tmp_path: Path) -> None:
    sid = "dup"
    store = SessionStore(root=tmp_path)
    store.save_state(sid, AgentState(active_agent_id="director"))
    (tmp_path / f"{sid}.json").write_text(
        json.dumps({"active_agent_id": "intruder", "messages": []}),
        encoding="utf-8",
    )
    loaded = store.load_state(sid, default_agent_id="x")
    assert loaded.active_agent_id == "director"
