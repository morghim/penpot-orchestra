"""Persisted ACP backend auth/session metadata."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class AcpSessionStore:
    """Stores ACP backend session/auth metadata."""

    def __init__(self, root: Path = Path(".orchestra/backends")) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "sessions.json"

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"backends": {}}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {"backends": {}}
        if "backends" not in raw or not isinstance(raw["backends"], dict):
            raw["backends"] = {}
        return raw

    def save(self, payload: dict[str, Any]) -> None:
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def get_backend(self, backend_id: str) -> dict[str, Any]:
        data = self.load()
        backends = data.get("backends", {})
        if not isinstance(backends, dict):
            return {}
        entry = backends.get(backend_id, {})
        return entry if isinstance(entry, dict) else {}

    def set_backend(self, backend_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        data = self.load()
        backends = data.setdefault("backends", {})
        if not isinstance(backends, dict):
            backends = {}
            data["backends"] = backends
        current = backends.get(backend_id, {})
        if not isinstance(current, dict):
            current = {}
        merged = {**current, **patch, "updated_at": int(time.time())}
        backends[backend_id] = merged
        self.save(data)
        return merged

    def redact(self, backend_id: str) -> dict[str, Any]:
        entry = dict(self.get_backend(backend_id))
        for key in ("access_token", "refresh_token", "id_token", "secret"):
            if key in entry:
                entry[key] = "***redacted***"
        return entry
