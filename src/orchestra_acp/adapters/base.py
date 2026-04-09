"""Base ACP adapter interfaces."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol


@dataclass(slots=True)
class AcpRunResult:
    ok: bool
    output: str
    error: str = ""
    returncode: int = 0


class AcpAdapter(Protocol):
    """Adapter protocol for ACP-compatible backends."""

    backend_id: str

    def run(
        self,
        query: str,
        timeout_seconds: float,
        on_stream: Callable[[str], None] | None = None,
    ) -> AcpRunResult: ...
