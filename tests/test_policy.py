from __future__ import annotations

import pytest

from orchestra_core.policy import (
    enforce_penpot_mcp_path,
    is_penpot_mutation_tool,
    requires_rag_query,
)


def test_penpot_mutation_detection() -> None:
    assert is_penpot_mutation_tool("create_shape")
    assert not is_penpot_mutation_tool("read_layers")


def test_enforce_penpot_mcp_path_allows_non_mutation() -> None:
    enforce_penpot_mcp_path("read_layers", "any-source")


def test_enforce_penpot_mcp_path_blocks_wrong_source() -> None:
    with pytest.raises(ValueError):
        enforce_penpot_mcp_path("update_shape", "direct-http")


def test_enforce_penpot_mcp_path_allows_mcp_source() -> None:
    enforce_penpot_mcp_path("update_shape", "penpot-mcp")


def test_requires_rag_query_keyword_heuristics() -> None:
    assert requires_rag_query("what typography should i use")
    assert not requires_rag_query("hello world")
