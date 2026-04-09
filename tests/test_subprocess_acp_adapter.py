from __future__ import annotations

import subprocess
from unittest.mock import patch

from orchestra_acp.adapters.subprocess_adapter import SubprocessAcpAdapter


def test_subprocess_adapter_passes_devnull_stdin() -> None:
    adapter = SubprocessAcpAdapter(
        backend_id="cursor",
        command_builder=lambda q: ["echo", q],
    )
    with patch("orchestra_acp.adapters.subprocess_adapter.subprocess.run") as mock_run:
        mock_run.return_value = subprocess.CompletedProcess(
            args=["echo", "hi"],
            returncode=0,
            stdout="hi\n",
            stderr="",
        )
        result = adapter.run(query="hi", timeout_seconds=5.0)
        assert result.ok is True
        assert result.output == "hi"
        mock_run.assert_called_once()
        kwargs = mock_run.call_args.kwargs
        assert kwargs["stdin"] is subprocess.DEVNULL


def test_subprocess_adapter_timeout_returns_partial_and_negative_code() -> None:
    adapter = SubprocessAcpAdapter(
        backend_id="cursor",
        command_builder=lambda q: ["sleep", "999"],
    )
    exc = subprocess.TimeoutExpired(
        cmd=["sleep", "999"],
        timeout=1.0,
        output="partial\n",
        stderr="err",
    )
    with patch("orchestra_acp.adapters.subprocess_adapter.subprocess.run") as mock_run:
        mock_run.side_effect = exc
        result = adapter.run(query="x", timeout_seconds=1.0)
        assert result.ok is False
        assert result.returncode == -1
        assert "timed out" in result.error
        assert result.output == "partial"
