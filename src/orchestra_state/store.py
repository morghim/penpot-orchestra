"""Persist and load orchestration session state."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, cast

from orchestra_core.models import AgentState, Message, MessageRole
from orchestra_orchestrator import ApprovalItem, ApprovalStatus


class SessionStore:
    """SQLite-backed persistence for run sessions."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._root.mkdir(parents=True, exist_ok=True)
        self._db_path = self._root / "sessions.db"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    active_agent_id TEXT NOT NULL,
                    delegation_depth INTEGER NOT NULL DEFAULT 0,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    messages_json TEXT NOT NULL DEFAULT '[]'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS transcripts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    event_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS approvals (
                    session_id TEXT NOT NULL,
                    approval_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (session_id, approval_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS backend_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    payload_json TEXT NOT NULL
                )
                """
            )

    def _legacy_state_path(self, session_id: str) -> Path:
        return self._root / f"{session_id}.json"

    def _legacy_transcript_path(self, session_id: str) -> Path:
        return self._root / f"{session_id}.jsonl"

    def _legacy_approvals_path(self, session_id: str) -> Path:
        return self._root / f"{session_id}.approvals.json"

    def _load_legacy_state(self, session_id: str) -> dict[str, Any] | None:
        path = self._legacy_state_path(session_id)
        if not path.exists():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return cast(dict[str, Any], raw)
        return None

    def _migrate_legacy_state_if_present(self, session_id: str) -> None:
        legacy = self._load_legacy_state(session_id)
        if legacy is None:
            return
        with self._connect() as conn:
            row = conn.execute(
                "SELECT session_id FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is not None:
                return
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id,
                    active_agent_id,
                    delegation_depth,
                    metadata_json,
                    messages_json
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    str(legacy.get("active_agent_id", "")),
                    int(legacy.get("delegation_depth", 0)),
                    json.dumps(legacy.get("metadata", {})),
                    json.dumps(legacy.get("messages", [])),
                ),
            )

    def load_state(self, session_id: str, default_agent_id: str) -> AgentState:
        self._migrate_legacy_state_if_present(session_id)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT active_agent_id, delegation_depth, metadata_json, messages_json
                FROM sessions
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
        if row is None:
            return AgentState(active_agent_id=default_agent_id, metadata={})
        raw_messages = json.loads(str(row["messages_json"]))
        raw_metadata = json.loads(str(row["metadata_json"]))
        messages = [
            Message(
                role=MessageRole(item["role"]),
                content=item["content"],
                metadata=item.get("metadata", {}),
            )
            for item in raw_messages
        ]
        return AgentState(
            active_agent_id=str(row["active_agent_id"]),
            messages=messages,
            delegation_depth=int(row["delegation_depth"]),
            metadata=cast(dict[str, Any], raw_metadata if isinstance(raw_metadata, dict) else {}),
        )

    def save_state(self, session_id: str, state: AgentState) -> None:
        messages = [
            {
                "role": message.role.value,
                "content": message.content,
                "metadata": message.metadata,
            }
            for message in state.messages
        ]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id,
                    active_agent_id,
                    delegation_depth,
                    metadata_json,
                    messages_json
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    active_agent_id = excluded.active_agent_id,
                    delegation_depth = excluded.delegation_depth,
                    metadata_json = excluded.metadata_json,
                    messages_json = excluded.messages_json
                """,
                (
                    session_id,
                    state.active_agent_id,
                    state.delegation_depth,
                    json.dumps(state.metadata),
                    json.dumps(messages),
                ),
            )

    def append_transcript(self, session_id: str, event: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO transcripts (session_id, event_json)
                VALUES (?, ?)
                """,
                (session_id, json.dumps(event, separators=(",", ":"))),
            )

    def list_sessions(self) -> list[str]:
        """Return sorted session ids."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT session_id FROM sessions ORDER BY session_id ASC"
            ).fetchall()
        ids = [str(row["session_id"]) for row in rows]
        if ids:
            return ids
        # Legacy fallback when DB has not been populated yet.
        return [path.stem for path in sorted(self._root.glob("*.json"))]

    def load_raw_session(self, session_id: str) -> dict[str, Any]:
        """Return raw payload for a persisted session."""
        self._migrate_legacy_state_if_present(session_id)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT active_agent_id, delegation_depth, metadata_json, messages_json
                FROM sessions
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
        if row is None:
            legacy = self._load_legacy_state(session_id)
            return legacy if legacy is not None else {}
        metadata = json.loads(str(row["metadata_json"]))
        messages = json.loads(str(row["messages_json"]))
        return {
            "active_agent_id": str(row["active_agent_id"]),
            "delegation_depth": int(row["delegation_depth"]),
            "metadata": metadata if isinstance(metadata, dict) else {},
            "messages": messages if isinstance(messages, list) else [],
        }

    def read_transcript(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]:
        """Read latest transcript events for a session."""
        if limit <= 0:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT event_json
                FROM transcripts
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        if rows:
            events = [json.loads(str(row["event_json"])) for row in reversed(rows)]
            return cast(list[dict[str, Any]], events)
        # Legacy fallback for old transcript files.
        path = self._legacy_transcript_path(session_id)
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        return [cast(dict[str, Any], json.loads(line)) for line in lines[-limit:]]

    def approvals_path(self, session_id: str) -> Path:
        return self._legacy_approvals_path(session_id)

    def load_approvals(self, session_id: str) -> list[ApprovalItem]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT payload_json
                FROM approvals
                WHERE session_id = ?
                ORDER BY approval_id ASC
                """,
                (session_id,),
            ).fetchall()
        if rows:
            raw = [json.loads(str(row["payload_json"])) for row in rows]
        else:
            # Legacy fallback for existing JSON approval files.
            path = self.approvals_path(session_id)
            if not path.exists():
                return []
            raw = json.loads(path.read_text(encoding="utf-8"))
        items: list[ApprovalItem] = []
        for item in raw:
            status = ApprovalStatus(item["status"])
            items.append(
                ApprovalItem(
                    id=item["id"],
                    session_id=item["session_id"],
                    agent_id=item["agent_id"],
                    action_type=item["action_type"],
                    tool_name=item["tool_name"],
                    arguments=item["arguments"],
                    risk_level=item.get("risk_level", "medium"),
                    status=status,
                    reason=item.get("reason", ""),
                )
            )
        return items

    def save_approvals(self, session_id: str, items: list[ApprovalItem]) -> None:
        payload_rows = [
            {
                "id": item.id,
                "session_id": item.session_id,
                "agent_id": item.agent_id,
                "action_type": item.action_type,
                "tool_name": item.tool_name,
                "arguments": item.arguments,
                "risk_level": item.risk_level,
                "status": item.status.value,
                "reason": item.reason,
            }
            for item in items
        ]
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM approvals WHERE session_id = ?",
                (session_id,),
            )
            for payload in payload_rows:
                conn.execute(
                    """
                    INSERT INTO approvals (session_id, approval_id, payload_json)
                    VALUES (?, ?, ?)
                    """,
                    (session_id, str(payload["id"]), json.dumps(payload)),
                )

    def set_active_agent(self, session_id: str, agent_id: str) -> bool:
        self._migrate_legacy_state_if_present(session_id)
        with self._connect() as conn:
            current = conn.execute(
                "SELECT session_id FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if current is None:
                return False
            conn.execute(
                """
                UPDATE sessions
                SET active_agent_id = ?
                WHERE session_id = ?
                """,
                (agent_id, session_id),
            )
        return True

    def backend_state_path(self) -> Path:
        return self._root.parent / "backends" / "sessions.json"

    def load_backend_state(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT payload_json
                FROM backend_state
                WHERE id = 1
                """
            ).fetchone()
        if row is not None:
            parsed = json.loads(str(row["payload_json"]))
            if isinstance(parsed, dict):
                return cast(dict[str, Any], parsed)
        # Legacy fallback to JSON file if present.
        path = self.backend_state_path()
        if not path.exists():
            return {"backends": {}}
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {"backends": {}}
        return cast(dict[str, Any], raw)

    def save_backend_state(self, payload: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO backend_state (id, payload_json)
                VALUES (1, ?)
                ON CONFLICT(id) DO UPDATE SET
                    payload_json = excluded.payload_json
                """,
                (json.dumps(payload),),
            )
        # Keep legacy JSON in sync for compatibility.
        path = self.backend_state_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
