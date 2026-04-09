"""ACP backend resolution and capability routing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from orchestra_config import AgentBackendConfig, RoutingStrategy

from .registry import AcpRegistryCache

KNOWN_CAPABILITIES = {
    "cursor": {"streaming", "tools", "files", "shell"},
    "codex": {"streaming", "tools", "files", "shell"},
    "deterministic": {"tools"},
}


@dataclass(slots=True)
class ResolvedBackend:
    """Resolved backend decision for one turn."""

    backend_id: str
    source: str
    capabilities: set[str]
    metadata: dict[str, Any]


def resolve_backend_chain(
    *,
    config: AgentBackendConfig,
    requested: str | None,
) -> list[str]:
    if requested:
        return [requested]
    chain: list[str] = [config.primary, *config.fallbacks]
    if config.allow_deterministic_fallback and "deterministic" not in chain:
        chain.append("deterministic")
    normalized: list[str] = []
    for item in chain:
        stripped = item.strip()
        if stripped and stripped not in normalized:
            normalized.append(stripped)
    return normalized


def classify_required_capabilities(query: str) -> set[str]:
    lowered = query.lower()
    required = {"tools"}
    if any(token in lowered for token in ("stream", "chat", "conversation")):
        required.add("streaming")
    if any(token in lowered for token in ("file", "edit", "refactor", "write")):
        required.add("files")
    if any(token in lowered for token in ("terminal", "command", "shell", "run")):
        required.add("shell")
    return required


def choose_backend(
    *,
    query: str,
    chain: list[str],
    strategy: RoutingStrategy,
    registry_cache: AcpRegistryCache,
) -> ResolvedBackend:
    required = classify_required_capabilities(query)
    registry_agents = {str(item.get("id", "")): item for item in registry_cache.list_agents()}

    if strategy is RoutingStrategy.priority_first:
        backend_id = chain[0] if chain else "deterministic"
        caps = KNOWN_CAPABILITIES.get(backend_id, {"tools"})
        source = "config-chain"
        metadata = registry_agents.get(backend_id, {})
        return ResolvedBackend(
            backend_id=backend_id,
            source=source,
            capabilities=set(caps),
            metadata=metadata if isinstance(metadata, dict) else {},
        )

    for backend_id in chain:
        caps = set(KNOWN_CAPABILITIES.get(backend_id, {"tools"}))
        if required.issubset(caps):
            metadata = registry_agents.get(backend_id, {})
            return ResolvedBackend(
                backend_id=backend_id,
                source="capability-match",
                capabilities=caps,
                metadata=metadata if isinstance(metadata, dict) else {},
            )

    backend_id = chain[0] if chain else "deterministic"
    metadata = registry_agents.get(backend_id, {})
    return ResolvedBackend(
        backend_id=backend_id,
        source="fallback-first",
        capabilities=set(KNOWN_CAPABILITIES.get(backend_id, {"tools"})),
        metadata=metadata if isinstance(metadata, dict) else {},
    )
