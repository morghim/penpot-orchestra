from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from orchestra_cli.main import app
from orchestra_config import RagConfig, RagRetrievalMode, load_config_from_dict
from orchestra_rag import (
    DocumentChunk,
    HybridRetriever,
    InMemoryVectorStore,
    hit_to_dict,
    ingest_chunk_records,
    load_store_from_kb,
    merge_kb_file,
    rebuild_dense_index_from_store,
    split_text_recursive,
    tokenize_for_bm25,
    write_kb_payload,
)
from orchestra_rag.bm25_search import bm25_available, bm25_ranked_chunk_ids
from orchestra_rag.chunking import split_text_recursive as st
from orchestra_rag.dense_index import (
    cosine_top_ids,
    index_dir,
    load_dense_namespace,
    numpy_available,
    rebuild_dense_index_namespace,
    save_dense_namespace,
)
from orchestra_rag.fusion import reciprocal_rank_fusion
from orchestra_rag.ingest import stable_chunk_id
from orchestra_rag.ingest_sources import extract_pdf_pages, fetch_url_text, iter_text_files
from orchestra_rag.persistence import read_kb_file, save_kb_snapshot
from orchestra_rag.vision_caption import caption_image_openai

runner = CliRunner()


def test_document_chunk_retrieval_text() -> None:
    chunk = DocumentChunk(
        id="1",
        namespace="n",
        text="body",
        source="s",
        metadata={"title": "T", "visual_summary": "Blue hero"},
    )
    assert "Blue hero" in chunk.retrieval_text()
    assert "body" in chunk.retrieval_text()


def test_stable_chunk_id_explicit_and_hash() -> None:
    assert stable_chunk_id("n", "s", explicit_id="x", text="", index=1) == "n:x"
    h = stable_chunk_id("n", "s", explicit_id=None, text="hello", index=9)
    assert h.startswith("n:s:") and len(h) > 8


def test_ingest_chunk_records_and_load_kb(tmp_path: Path) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    path = kb / "penpot-test.json"
    path.write_text(
        json.dumps(
            {
                "namespace": "penpot",
                "source": "test",
                "docs": ["legacy doc"],
                "chunks": [
                    {
                        "id": "custom1",
                        "text": "penpot components",
                        "metadata": {"title": "Guide", "keywords": "penpot board"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    store = load_store_from_kb(kb)
    assert store.count("penpot") == 2
    hits = store.search("penpot", "penpot", limit=5)
    assert len(hits) >= 1


def test_merge_kb_file_and_write_payload(tmp_path: Path) -> None:
    target = tmp_path / "out.json"
    p1 = merge_kb_file(
        target,
        namespace="design-styles",
        source="brand",
        append_docs=["alpha"],
    )
    write_kb_payload(target, p1)
    p2 = merge_kb_file(
        target,
        namespace="design-styles",
        source="brand",
        append_chunks=[{"text": "beta chunk", "metadata": {"title": "B"}}],
    )
    write_kb_payload(target, p2)
    raw = read_kb_file(target)
    assert raw["docs"] == ["alpha"]
    assert len(raw["chunks"]) == 1


def test_save_kb_snapshot(tmp_path: Path) -> None:
    p = save_kb_snapshot(
        tmp_path,
        "penpot",
        "snap",
        docs=["a"],
        chunks=[{"text": "c", "metadata": {}}],
    )
    assert p.is_file()
    raw = json.loads(p.read_text(encoding="utf-8"))
    assert raw["chunks"][0]["text"] == "c"


def test_split_text_recursive_short_and_long() -> None:
    assert st("hi", chunk_size=10, overlap=0) == ["hi"]
    long = "word " * 200
    parts = split_text_recursive(long, chunk_size=30, overlap=5)
    assert len(parts) >= 2
    assert split_text_recursive("", chunk_size=100, overlap=0) == []


def test_split_text_recursive_oversized_overlap() -> None:
    parts = split_text_recursive("abcdefgh", chunk_size=4, overlap=10)
    assert parts


def test_reciprocal_rank_fusion() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60, limit=2)
    assert len(fused) == 2
    fused_k = reciprocal_rank_fusion([["x"]], k=0, limit=5)
    assert fused_k[0][0] == "x"


def test_tokenize_for_bm25() -> None:
    assert tokenize_for_bm25("Hello world") == ["hello", "world"]


def test_hit_to_dict_serializes_metadata() -> None:
    ch = DocumentChunk(
        id="i",
        namespace="n",
        text="t",
        source="s",
        metadata={"k": "v"},
        tags=("a", "b"),
    )
    row = hit_to_dict(ch, 0.5)
    assert "metadata" in row
    assert "tags" in row


def test_store_namespaces_and_chunk_by_id() -> None:
    store = InMemoryVectorStore()
    assert store.namespaces() == []
    c = DocumentChunk(id="n:s:1", namespace="n", text="x", source="s")
    store.upsert(c)
    assert store.namespaces() == ["n"]
    assert store.chunk_by_id("n", "n:s:1") is c
    assert store.chunk_by_id("n", "missing") is None


def test_bm25_ranked_chunk_ids_when_available() -> None:
    if not bm25_available():
        pytest.skip("rank-bm25 not installed")
    chunks = [
        DocumentChunk(id="a", namespace="n", text="foo bar", source="s"),
        DocumentChunk(id="b", namespace="n", text="baz qux", source="s"),
    ]
    ranked = bm25_ranked_chunk_ids(chunks, "foo bar", limit=2)
    assert ranked[0] == "a"


def test_hybrid_retriever_lexical_and_bm25() -> None:
    store = InMemoryVectorStore()
    store.upsert(
        DocumentChunk(
            id="penpot:d:1",
            namespace="penpot",
            text="path tool guide",
            source="d",
        )
    )
    rag = RagConfig(retrieval=RagRetrievalMode.lexical_only)
    r = HybridRetriever(store=store, rag=rag, kb_root=Path("kb"))
    out = r.search("penpot", "path", limit=3)
    assert out and "path" in out[0]["text"]

    if bm25_available():
        rag_bm25 = RagConfig(retrieval=RagRetrievalMode.bm25)
        r2 = HybridRetriever(store=store, rag=rag_bm25, kb_root=Path("kb"))
        out2 = r2.search("penpot", "path tool", limit=2)
        assert out2


def test_hybrid_retriever_dense_and_hybrid_mock_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not numpy_available():
        pytest.skip("numpy not installed")
    kb = tmp_path / "kb"
    kb.mkdir()
    store = InMemoryVectorStore()
    store.upsert(
        DocumentChunk(
            id="penpot:x:1",
            namespace="penpot",
            text="tokens palette",
            source="x",
            metadata={"keywords": "design color"},
        )
    )
    emb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    save_dense_namespace(
        kb,
        "penpot",
        chunk_ids=["penpot:x:1", "missing"],
        embeddings=emb,
        model_name="test-model",
    )

    def fake_embed(model: str, q: str) -> np.ndarray:
        assert model == "test-model"
        return np.array([1.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(
        "orchestra_rag.retriever.embed_query_fastembed",
        fake_embed,
    )
    rag_d = RagConfig(retrieval=RagRetrievalMode.dense, embedding_model="test-model")
    r = HybridRetriever(store=store, rag=rag_d, kb_root=kb)
    hits = r.search("penpot", "palette", limit=2)
    assert hits

    if bm25_available():
        rag_h = RagConfig(retrieval=RagRetrievalMode.hybrid, embedding_model="test-model")
        r3 = HybridRetriever(store=store, rag=rag_h, kb_root=kb)
        hhits = r3.search("penpot", "color design", limit=2)
        assert hhits


def test_dense_cosine_top_ids_mismatch_rows() -> None:
    if not numpy_available():
        pytest.skip("numpy not installed")
    assert (
        cosine_top_ids(
            np.array([1.0, 0.0]),
            np.array([[1.0, 0.0]]),
            ["a", "b"],
            limit=2,
        )
        == []
    )


def test_rebuild_dense_index_namespace_with_embed_fn(tmp_path: Path) -> None:
    if not numpy_available():
        pytest.skip("numpy not installed")

    def fake_embed(_model: str, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 2), dtype=np.float32)

    n = rebuild_dense_index_namespace(
        tmp_path,
        "penpot",
        chunk_ids=["a", "b"],
        texts=["one", "two"],
        model_name="m",
        embed_fn=fake_embed,
    )
    assert n == 2
    loaded = load_dense_namespace(tmp_path, "penpot")
    assert loaded is not None
    assert loaded[0].shape[0] == 2


def test_rebuild_dense_from_store(tmp_path: Path) -> None:
    if not numpy_available():
        pytest.skip("numpy not installed")
    store = InMemoryVectorStore()
    store.upsert(DocumentChunk(id="n:s:1", namespace="n", text="hello", source="s"))

    def fake_embed(_m: str, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 3), dtype=np.float32)

    n = rebuild_dense_index_from_store(tmp_path, "n", store, "m", embed_fn=fake_embed)
    assert n == 1


def test_fetch_url_text_with_stub_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    class Resp:
        text = "<html><body>x</body></html>"

        def raise_for_status(self) -> None:
            return None

    httpx_mod = type(sys)("httpx")
    httpx_mod.get = lambda *a, **k: Resp()

    def extract(html: str, **kwargs: object) -> str:
        if not kwargs.get("include_tables"):
            return ""
        return "extracted body"

    tr_mod = type(sys)("trafilatura")
    tr_mod.extract = extract
    monkeypatch.setitem(sys.modules, "httpx", httpx_mod)
    monkeypatch.setitem(sys.modules, "trafilatura", tr_mod)
    assert "extracted body" in fetch_url_text("http://example.test")


def test_extract_pdf_pages_stub_fitz(monkeypatch: pytest.MonkeyPatch) -> None:
    class Page:
        def get_text(self) -> str:
            return "page-one"

    class Doc:
        def __len__(self) -> int:
            return 1

        def load_page(self, i: int) -> Page:
            return Page()

        def close(self) -> None:
            return None

    fitz_mod = type(sys)("fitz")
    fitz_mod.open = lambda path: Doc()
    monkeypatch.setitem(sys.modules, "fitz", fitz_mod)
    pages = extract_pdf_pages(Path("any.pdf"))
    assert pages[0] == (1, "page-one")


def test_iter_text_files(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("x", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("y", encoding="utf-8")
    files = iter_text_files(tmp_path)
    assert len(files) == 2


def test_caption_image_openai_mock_httpx(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    img = tmp_path / "x.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 40)

    class Resp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"choices": [{"message": {"content": "A red button"}}]}

    httpx_mod = type(sys)("httpx")
    httpx_mod.HTTPError = Exception

    def post(*a: object, **k: object) -> Resp:
        return Resp()

    httpx_mod.post = post
    monkeypatch.setitem(sys.modules, "httpx", httpx_mod)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    text = caption_image_openai(img, prompt="describe", model="gpt-4o-mini")
    assert "button" in text


def test_caption_image_without_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    img = tmp_path / "x.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 40)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert caption_image_openai(img, prompt="x") == ""


def test_rag_config_validation() -> None:
    load_config_from_dict(
        {
            "host_profile": "cursor",
            "models": {"text_model": "t", "image_model": "i", "provider": "p"},
            "agents": [
                {
                    "id": "d",
                    "description": "x",
                    "system_prompt": "y",
                    "allowed_tools": [],
                }
            ],
            "director_agent_id": "d",
            "rag": {"kb_root": "kb", "retrieval": "bm25"},
        }
    )
    with pytest.raises(ValidationError):
        RagConfig(chunk_size=100, chunk_overlap=100)


def test_kb_merge_cli(tmp_path: Path) -> None:
    target = tmp_path / "m.json"
    result = runner.invoke(
        app,
        [
            "kb",
            "merge",
            str(target),
            "--namespace",
            "penpot",
            "--source",
            "s",
            "--docs-json",
            '["d"]',
        ],
    )
    assert result.exit_code == 0
    assert target.is_file()


def test_kb_write_cli(tmp_path: Path) -> None:
    cfg = tmp_path / "config.json"
    kbdir = tmp_path / "kb"
    kbdir.mkdir()
    cfg.write_text(
        json.dumps(
            {
                "host_profile": "cursor",
                "models": {"text_model": "t", "image_model": "i", "provider": "p"},
                "agents": [
                    {
                        "id": "d",
                        "description": "x",
                        "system_prompt": "y",
                        "allowed_tools": [],
                    }
                ],
                "director_agent_id": "d",
                "rag": {"kb_root": str(kbdir)},
            }
        ),
        encoding="utf-8",
    )
    result = runner.invoke(
        app,
        [
            "kb",
            "write",
            "--namespace",
            "penpot",
            "--source",
            "manual",
            "--docs-json",
            '["z"]',
            "--config-path",
            str(cfg),
        ],
    )
    assert result.exit_code == 0
    assert any(kbdir.glob("*.json"))


def test_kb_ingest_url_stub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "config.json"
    kbdir = tmp_path / "kb"
    kbdir.mkdir()
    cfg.write_text(
        json.dumps(
            {
                "host_profile": "cursor",
                "models": {"text_model": "t", "image_model": "i", "provider": "p"},
                "agents": [
                    {
                        "id": "d",
                        "description": "x",
                        "system_prompt": "y",
                        "allowed_tools": [],
                    }
                ],
                "director_agent_id": "d",
                    "rag": {"kb_root": str(kbdir), "chunk_size": 200, "chunk_overlap": 20},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "orchestra_cli.kb_commands.fetch_url_text",
        lambda url, timeout=30.0: "word " * 30,
    )
    result = runner.invoke(
        app,
        [
            "kb",
            "ingest-url",
            "http://stub",
            "--namespace",
            "penpot",
            "--source",
            "url",
            "--config-path",
            str(cfg),
        ],
    )
    assert result.exit_code == 0
    assert "Merged" in result.output


def test_kb_build_index_stub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "config.json"
    kbdir = tmp_path / "kb"
    kbdir.mkdir()
    cfg.write_text(
        json.dumps(
            {
                "host_profile": "cursor",
                "models": {"text_model": "t", "image_model": "i", "provider": "p"},
                "agents": [
                    {
                        "id": "d",
                        "description": "x",
                        "system_prompt": "y",
                        "allowed_tools": [],
                    }
                ],
                "director_agent_id": "d",
                "rag": {"kb_root": str(kbdir)},
            }
        ),
        encoding="utf-8",
    )

    def fake_rebuild(*a: object, **k: object) -> int:
        return 3

    monkeypatch.setattr(
        "orchestra_cli.kb_commands.rebuild_dense_index_from_store",
        fake_rebuild,
    )
    result = runner.invoke(
        app,
        [
            "kb",
            "build-index",
            "--namespace",
            "penpot",
            "--config-path",
            str(cfg),
        ],
    )
    assert result.exit_code == 0
    assert "3" in result.output


def test_kb_caption_images_skip(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = tmp_path / "config.json"
    kbdir = tmp_path / "kb"
    kbdir.mkdir()
    cfg.write_text(
        json.dumps(
            {
                "host_profile": "cursor",
                "models": {"text_model": "t", "image_model": "i", "provider": "p"},
                "agents": [
                    {
                        "id": "d",
                        "description": "x",
                        "system_prompt": "y",
                        "allowed_tools": [],
                    }
                ],
                "director_agent_id": "d",
                "rag": {"kb_root": str(kbdir)},
            }
        ),
        encoding="utf-8",
    )
    img = tmp_path / "i.png"
    img.write_bytes(b"x")
    monkeypatch.setattr(
        "orchestra_cli.kb_commands.caption_image_openai",
        lambda *a, **k: "",
    )
    result = runner.invoke(
        app,
        [
            "kb",
            "caption-images",
            str(img),
            "--config-path",
            str(cfg),
        ],
    )
    assert result.exit_code == 1


def test_hybrid_retriever_limit_zero() -> None:
    store = InMemoryVectorStore()
    r = HybridRetriever(store=store)
    assert r.search("penpot", "x", limit=0) == []


def test_index_dir_path(tmp_path: Path) -> None:
    assert index_dir(tmp_path) == tmp_path / ".index"


def test_ingest_chunk_records_empty_text() -> None:
    rows = [{"text": "", "metadata": {}}]
    chunks = ingest_chunk_records("n", "s", rows)
    assert chunks[0].id.startswith("n:s:")


def test_load_dense_namespace_missing(tmp_path: Path) -> None:
    assert load_dense_namespace(tmp_path, "none") is None
