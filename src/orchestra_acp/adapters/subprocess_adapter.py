"""Subprocess adapter used by ACP client."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass

from .base import AcpRunResult


def _capture_text(chunk: bytes | str | None) -> str:
    if chunk is None:
        return ""
    if isinstance(chunk, bytes):
        return chunk.decode(errors="replace").strip()
    return chunk.strip()


@dataclass(slots=True)
class SubprocessAcpAdapter:
    """ACP adapter backed by a subprocess command template.

    Note: This is **not** the JSON-RPC Agent Client Protocol wire format.
    It runs vendor CLIs (e.g. cursor-agent) that may implement ACP internally.
    Stdin is closed so agents do not block waiting for a TTY.
    """

    backend_id: str
    command_builder: Callable[[str], list[str]]

    def run(
        self,
        query: str,
        timeout_seconds: float,
        on_stream: Callable[[str], None] | None = None,
    ) -> AcpRunResult:
        command = self.command_builder(query)
        try:
            completed = subprocess.run(  # noqa: S603
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired as exc:
            out = _capture_text(exc.stdout)
            err = _capture_text(exc.stderr)
            detail = f"timed out after {timeout_seconds}s"
            if err:
                detail = f"{detail}; stderr: {err[:400]}"
            elif out:
                detail = f"{detail}; partial stdout: {out[:400]}"
            return AcpRunResult(
                ok=False,
                output=out,
                error=detail,
                returncode=-1,
            )
        except Exception as exc:  # noqa: BLE001
            return AcpRunResult(ok=False, output="", error=str(exc), returncode=-1)
        output = (completed.stdout or "").strip()
        if on_stream and output:
            on_stream(output)
        error = (completed.stderr or "").strip()
        return AcpRunResult(
            ok=completed.returncode == 0 and bool(output),
            output=output,
            error=error[:500],
            returncode=completed.returncode,
        )
