"""ACP registry fetch/cache helpers."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from urllib import request

DEFAULT_REGISTRY_URL = "https://cdn.agentclientprotocol.com/registry/v1/latest/registry.json"


@dataclass(slots=True)
class AcpRegistryCache:
    """Local cache for ACP registry metadata."""

    cache_path: Path = Path(".orchestra/registry/registry.json")
    stale_after_seconds: int = 3600
    registry_url: str = DEFAULT_REGISTRY_URL

    def load(self) -> dict[str, Any]:
        if not self.cache_path.exists():
            return {}
        return cast(dict[str, Any], json.loads(self.cache_path.read_text(encoding="utf-8")))

    def save(self, payload: dict[str, Any]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        wrapped = {
            "fetched_at": int(time.time()),
            "registry_url": self.registry_url,
            "payload": payload,
        }
        self.cache_path.write_text(json.dumps(wrapped, indent=2) + "\n", encoding="utf-8")

    def is_stale(self) -> bool:
        data = self.load()
        fetched_at = int(data.get("fetched_at", 0))
        if fetched_at <= 0:
            return True
        return (int(time.time()) - fetched_at) > self.stale_after_seconds

    def sync(self, force: bool = False) -> dict[str, Any]:
        if not force and not self.is_stale():
            return self.load()
        payload = fetch_registry(self.registry_url)
        self.save(payload)
        return self.load()

    def list_agents(self) -> list[dict[str, Any]]:
        data = self.load()
        payload = data.get("payload", {})
        if isinstance(payload, dict):
            agents = payload.get("agents", [])
            if isinstance(agents, list):
                return [item for item in agents if isinstance(item, dict)]
        return []

    def get_agent(self, agent_id: str) -> dict[str, Any] | None:
        for item in self.list_agents():
            if str(item.get("id", "")) == agent_id:
                return item
        return None


def fetch_registry(url: str) -> dict[str, Any]:
    req = request.Request(
        url,
        headers={"Accept": "application/json"},
        method="GET",
    )
    with request.urlopen(req, timeout=20) as handle:  # noqa: S310
        body = handle.read().decode("utf-8")
    raw = json.loads(body)
    if not isinstance(raw, dict):
        raise RuntimeError("ACP registry response must be a JSON object")
    return raw
