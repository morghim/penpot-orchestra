from __future__ import annotations

from pathlib import Path

from orchestra_config import RagConfig
from orchestra_rag.kb_write import append_chunks_to_kb_file, kb_snapshot_path
from orchestra_rag.persistence import read_kb_file


def test_kb_snapshot_path() -> None:
    p = kb_snapshot_path(Path("/k"), "project-context", "notes")
    assert p == Path("/k/project-context-notes.json")


def test_append_chunks_success(tmp_path: Path) -> None:
    rag = RagConfig(
        allow_kb_writes=True,
        kb_write_namespaces=["project-context"],
    )
    kb = tmp_path / "kb"
    res = append_chunks_to_kb_file(
        kb,
        "project-context",
        "agent",
        [
            {"text": "hello", "metadata": {"title": "t1"}},
            {"text": "world", "tags": ["a", "b"], "id": "x1"},
        ],
        rag,
    )
    assert res.ok
    assert res.chunks_written == 2
    assert res.path is not None
    raw = read_kb_file(res.path)
    assert raw["namespace"] == "project-context"
    chunks = raw.get("chunks")
    assert isinstance(chunks, list) and len(chunks) == 2
    assert chunks[0]["text"] == "hello"
    assert chunks[1]["id"] == "x1"


def test_append_namespace_not_allowed(tmp_path: Path) -> None:
    rag = RagConfig(kb_write_namespaces=["project-context"])
    res = append_chunks_to_kb_file(
        tmp_path,
        "penpot",
        "x",
        [{"text": "nope"}],
        rag,
    )
    assert not res.ok
    assert "not in" in (res.error or "")


def test_append_too_many_chunks(tmp_path: Path) -> None:
    rag = RagConfig(
        kb_write_namespaces=["project-context"],
        kb_write_max_chunks_per_call=2,
    )
    res = append_chunks_to_kb_file(
        tmp_path,
        "project-context",
        "s",
        [{"text": "a"}, {"text": "b"}, {"text": "c"}],
        rag,
    )
    assert not res.ok


def test_append_chunk_too_long(tmp_path: Path) -> None:
    rag = RagConfig(
        kb_write_namespaces=["project-context"],
        kb_write_max_chars_per_chunk=256,
    )
    res = append_chunks_to_kb_file(
        tmp_path,
        "project-context",
        "s",
        [{"text": "x" * 300}],
        rag,
    )
    assert not res.ok


def test_append_total_chars_cap(tmp_path: Path) -> None:
    rag = RagConfig(
        kb_write_namespaces=["project-context"],
        kb_write_max_total_chars=1024,
        kb_write_max_chars_per_chunk=10_000,
    )
    res = append_chunks_to_kb_file(
        tmp_path,
        "project-context",
        "s",
        [{"text": "a" * 600}, {"text": "b" * 600}],
        rag,
    )
    assert not res.ok


def test_append_skip_allowlist_for_cli(tmp_path: Path) -> None:
    rag = RagConfig(kb_write_namespaces=["project-context"])
    res = append_chunks_to_kb_file(
        tmp_path,
        "penpot",
        "manual",
        [{"text": "ok"}],
        rag,
        enforce_namespace_allowlist=False,
    )
    assert res.ok


def test_kb_write_namespaces_dedupe() -> None:
    r = RagConfig(kb_write_namespaces=["project-context", " project-context ", "penpot"])
    assert r.kb_write_namespaces == ["project-context", "penpot"]


def test_append_invalid_metadata_type(tmp_path: Path) -> None:
    rag = RagConfig(kb_write_namespaces=["project-context"])
    res = append_chunks_to_kb_file(
        tmp_path,
        "project-context",
        "s",
        [{"text": "a", "metadata": "bad"}],
        rag,
    )
    assert not res.ok


def test_append_invalid_tags_type(tmp_path: Path) -> None:
    rag = RagConfig(kb_write_namespaces=["project-context"])
    res = append_chunks_to_kb_file(
        tmp_path,
        "project-context",
        "s",
        [{"text": "a", "tags": "bad"}],
        rag,
    )
    assert not res.ok


def test_append_empty_namespace(tmp_path: Path) -> None:
    rag = RagConfig(kb_write_namespaces=["project-context"])
    res = append_chunks_to_kb_file(
        tmp_path,
        "",
        "s",
        [{"text": "a"}],
        rag,
        enforce_namespace_allowlist=False,
    )
    assert not res.ok


def test_normalize_whitespace_only_text() -> None:
    from orchestra_rag.kb_write import _normalize_chunk_dict

    out, err = _normalize_chunk_dict({"text": "   \n"})
    assert out is None and err == "chunk text is empty"


def test_append_missing_text_key(tmp_path: Path) -> None:
    rag = RagConfig(kb_write_namespaces=["project-context"])
    res = append_chunks_to_kb_file(
        tmp_path,
        "project-context",
        "s",
        [{"metadata": {"x": "y"}}],
        rag,
    )
    assert not res.ok


def test_append_chunk_not_object(tmp_path: Path) -> None:
    rag = RagConfig(kb_write_namespaces=["project-context"])
    res = append_chunks_to_kb_file(
        tmp_path,
        "project-context",
        "s",
        ["x"],
        rag,
    )
    assert not res.ok
