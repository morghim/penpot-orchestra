"""Backend health, retry and circuit-breaker primitives."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass(slots=True)
class CircuitState:
    failures: int = 0
    opened_until: float = 0.0


@dataclass(slots=True)
class BackendHealthTracker:
    """Simple in-memory backend health tracker."""

    failure_threshold: int = 3
    cool_down_seconds: float = 20.0
    states: dict[str, CircuitState] = field(default_factory=dict)

    def _state(self, backend_id: str) -> CircuitState:
        state = self.states.get(backend_id)
        if state is None:
            state = CircuitState()
            self.states[backend_id] = state
        return state

    def is_open(self, backend_id: str) -> bool:
        state = self._state(backend_id)
        return state.opened_until > time.time()

    def record_success(self, backend_id: str) -> None:
        state = self._state(backend_id)
        state.failures = 0
        state.opened_until = 0.0

    def record_failure(self, backend_id: str) -> None:
        state = self._state(backend_id)
        state.failures += 1
        if state.failures >= self.failure_threshold:
            state.opened_until = time.time() + self.cool_down_seconds

    def snapshot(self) -> dict[str, dict[str, float | int | bool]]:
        now = time.time()
        payload: dict[str, dict[str, float | int | bool]] = {}
        for backend_id, state in self.states.items():
            payload[backend_id] = {
                "failures": state.failures,
                "opened_until": state.opened_until,
                "circuit_open": state.opened_until > now,
            }
        return payload
