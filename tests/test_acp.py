from __future__ import annotations

from pathlib import Path

from orchestra_acp import AcpRegistryCache, AcpSessionStore, resolve_backend_chain
from orchestra_acp.client import AcpProtocolClient
from orchestra_acp.resolver import choose_backend
from orchestra_config import AgentBackendConfig, RoutingStrategy


class _OkAdapter:
    backend_id = "cursor"

    def run(  # type: ignore[no-untyped-def]
        self,
        query: str,
        timeout_seconds: float,
        on_stream=None,
    ):
        del query, timeout_seconds
        if on_stream is not None:
            on_stream("chunk")
        from orchestra_acp.adapters import AcpRunResult

        return AcpRunResult(ok=True, output="hello", returncode=0)


class _FailAdapter:
    backend_id = "codex"

    def run(  # type: ignore[no-untyped-def]
        self,
        query: str,
        timeout_seconds: float,
        on_stream=None,
    ):
        del query, timeout_seconds, on_stream
        from orchestra_acp.adapters import AcpRunResult

        return AcpRunResult(ok=False, output="", error="failed", returncode=1)


def test_registry_cache_load_list_and_get(tmp_path: Path) -> None:
    cache = AcpRegistryCache(cache_path=tmp_path / "registry.json")
    cache.save({"agents": [{"id": "cursor"}, {"id": "codex"}]})
    assert len(cache.list_agents()) == 2
    assert cache.get_agent("cursor") is not None
    assert cache.get_agent("missing") is None


def test_resolver_chain_and_strategy_selection(tmp_path: Path) -> None:
    cache = AcpRegistryCache(cache_path=tmp_path / "registry.json")
    cache.save({"agents": [{"id": "cursor"}, {"id": "codex"}]})
    cfg = AgentBackendConfig(
        primary="codex",
        fallbacks=["cursor"],
        strategy=RoutingStrategy.capability_first,
        allow_deterministic_fallback=True,
    )
    chain = resolve_backend_chain(config=cfg, requested=None)
    assert chain[0] == "codex"
    selected = choose_backend(
        query="stream this chat",
        chain=chain,
        strategy=RoutingStrategy.capability_first,
        registry_cache=cache,
    )
    assert selected.backend_id in {"codex", "cursor"}


def test_session_store_redacts_tokens(tmp_path: Path) -> None:
    store = AcpSessionStore(root=tmp_path / "backends")
    store.set_backend(
        "cursor",
        {"status": "ok", "access_token": "secret-token"},
    )
    redacted = store.redact("cursor")
    assert redacted["access_token"] == "***redacted***"


def test_acp_client_uses_fallback_and_succeeds(tmp_path: Path) -> None:
    cache = AcpRegistryCache(cache_path=tmp_path / "registry.json")
    cache.save({"agents": [{"id": "codex"}, {"id": "cursor"}]})
    client = AcpProtocolClient(
        adapters={"codex": _FailAdapter(), "cursor": _OkAdapter()},
        registry_cache=cache,
        retries=1,
    )
    result = client.run(
        query="hello",
        backend_chain=["codex", "cursor"],
        strategy=RoutingStrategy.priority_first,
        timeout_seconds=1.0,
    )
    assert result.ok is True
    assert result.output == "hello"
    assert len(result.attempts) >= 1
