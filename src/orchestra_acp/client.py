"""ACP protocol client facade with adapter routing."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from orchestra_config import RoutingStrategy
from orchestra_observability import BackendHealthTracker

from .adapters import AcpAdapter, AcpRunResult
from .registry import AcpRegistryCache
from .resolver import ResolvedBackend, choose_backend


@dataclass(slots=True)
class AcpAttempt:
    backend_id: str
    ok: bool
    returncode: int
    error: str


@dataclass(slots=True)
class AcpClientResult:
    ok: bool
    output: str
    selected: ResolvedBackend
    attempts: list[AcpAttempt]


class AcpProtocolClient:
    """Normalized ACP client over backend adapters."""

    def __init__(
        self,
        *,
        adapters: Mapping[str, AcpAdapter],
        registry_cache: AcpRegistryCache | None = None,
        health: BackendHealthTracker | None = None,
        retries: int = 1,
    ) -> None:
        self.adapters = adapters
        self.registry_cache = registry_cache or AcpRegistryCache()
        self.health = health or BackendHealthTracker()
        self.retries = max(1, retries)

    def run(
        self,
        *,
        query: str,
        backend_chain: list[str],
        strategy: RoutingStrategy,
        timeout_seconds: float,
        on_stream: Callable[[str], None] | None = None,
    ) -> AcpClientResult:
        selected = choose_backend(
            query=query,
            chain=backend_chain,
            strategy=strategy,
            registry_cache=self.registry_cache,
        )
        attempts: list[AcpAttempt] = []
        ordered_candidates = [
            selected.backend_id,
            *[item for item in backend_chain if item != selected.backend_id],
        ]

        for backend_id in ordered_candidates:
            adapter = self.adapters.get(backend_id)
            if adapter is None:
                attempts.append(
                    AcpAttempt(
                        backend_id=backend_id,
                        ok=False,
                        returncode=127,
                        error="missing_adapter",
                    )
                )
                continue
            if self.health.is_open(backend_id):
                attempts.append(
                    AcpAttempt(
                        backend_id=backend_id,
                        ok=False,
                        returncode=429,
                        error="circuit_open",
                    )
                )
                continue
            result = self._run_with_retry(adapter, query, timeout_seconds, on_stream)
            attempts.append(
                AcpAttempt(
                    backend_id=backend_id,
                    ok=result.ok,
                    returncode=result.returncode,
                    error=result.error,
                )
            )
            if result.ok:
                self.health.record_success(backend_id)
                return AcpClientResult(
                    ok=True,
                    output=result.output,
                    selected=selected,
                    attempts=attempts,
                )
            self.health.record_failure(backend_id)

        return AcpClientResult(ok=False, output="", selected=selected, attempts=attempts)

    def _run_with_retry(
        self,
        adapter: AcpAdapter,
        query: str,
        timeout_seconds: float,
        on_stream: Callable[[str], None] | None = None,
    ) -> AcpRunResult:
        latest: AcpRunResult | None = None
        for _ in range(self.retries):
            latest = adapter.run(query=query, timeout_seconds=timeout_seconds, on_stream=on_stream)
            if latest.ok:
                return latest
        if latest is None:
            return AcpRunResult(ok=False, output="", error="no_attempt")
        return latest
