from __future__ import annotations

import pytest

from orchestra_adapters import render_host_config
from orchestra_config import HostProfile


@pytest.mark.parametrize(
    "host",
    [HostProfile.cursor, HostProfile.claude, HostProfile.codex, HostProfile.gemini],
)
def test_render_host_config_all_profiles(host: HostProfile) -> None:
    snippet = render_host_config(host=host, penpot_cmd="penpot-mcp", orchestra_cmd="orchestra-mcp")
    assert "penpot" in snippet
    assert "orchestra" in snippet


def test_render_host_config_unsupported_host() -> None:
    with pytest.raises(ValueError):
        render_host_config(host="unknown", penpot_cmd="a", orchestra_cmd="b")  # type: ignore[arg-type]
