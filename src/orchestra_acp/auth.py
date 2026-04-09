"""ACP backend auth lifecycle helpers."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Any

from .session import AcpSessionStore

AUTH_COMMANDS = {
    "cursor": {
        "login": ["cursor-agent", "login"],
        "logout": ["cursor-agent", "logout"],
        "status": ["cursor-agent", "--version"],
    },
    "codex": {
        "login": ["codex", "login"],
        "logout": ["codex", "logout"],
        "status": ["codex", "--version"],
    },
}


@dataclass(slots=True)
class AuthResult:
    ok: bool
    backend_id: str
    action: str
    detail: dict[str, Any]


class AcpAuthManager:
    """Manages backend login/status/logout and persisted state."""

    def __init__(self, session_store: AcpSessionStore | None = None) -> None:
        self.session_store = session_store or AcpSessionStore()

    def login(self, backend_id: str) -> AuthResult:
        result = self._run_auth_command(backend_id, "login", interactive=True)
        self.session_store.set_backend(
            backend_id,
            {
                "status": "authenticated" if result.ok else "auth_failed",
                "last_action": "login",
                "last_result": result.detail,
            },
        )
        return result

    def logout(self, backend_id: str) -> AuthResult:
        result = self._run_auth_command(backend_id, "logout", interactive=False)
        self.session_store.set_backend(
            backend_id,
            {
                "status": "logged_out" if result.ok else "logout_failed",
                "last_action": "logout",
                "last_result": result.detail,
            },
        )
        return result

    def status(self, backend_id: str) -> AuthResult:
        probe = self._run_auth_command(backend_id, "status", interactive=False)
        persisted = self.session_store.redact(backend_id)
        detail = {"probe": probe.detail, "persisted": persisted}
        return AuthResult(ok=probe.ok, backend_id=backend_id, action="status", detail=detail)

    def _run_auth_command(self, backend_id: str, action: str, interactive: bool) -> AuthResult:
        backend_commands = AUTH_COMMANDS.get(backend_id)
        if backend_commands is None or action not in backend_commands:
            return AuthResult(
                ok=False,
                backend_id=backend_id,
                action=action,
                detail={"error": f"Unsupported backend for auth action: {backend_id}"},
            )
        command = backend_commands[action]
        try:
            completed = subprocess.run(  # noqa: S603
                command,
                check=False,
                capture_output=not interactive,
                text=True,
                timeout=30,
            )
        except Exception as exc:  # noqa: BLE001
            return AuthResult(
                ok=False,
                backend_id=backend_id,
                action=action,
                detail={"error": str(exc), "command": command},
            )
        stdout = (completed.stdout or "").strip() if completed.stdout is not None else ""
        stderr = (completed.stderr or "").strip() if completed.stderr is not None else ""
        return AuthResult(
            ok=completed.returncode == 0,
            backend_id=backend_id,
            action=action,
            detail={
                "command": command,
                "returncode": completed.returncode,
                "stdout": stdout[:500],
                "stderr": stderr[:500],
            },
        )
