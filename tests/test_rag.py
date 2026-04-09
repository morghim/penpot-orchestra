from __future__ import annotations

from orchestra_rag import AutoLearningManager, FeedbackStore, HybridRetriever, InMemoryVectorStore
from orchestra_rag.ingest import ingest_documents
from orchestra_rag.types import DocumentChunk


def test_ingest_documents_builds_stable_ids() -> None:
    chunks = ingest_documents(namespace="penpot", source="docs", docs=["One", "Two"])
    assert chunks[0].id == "penpot:docs:1"
    assert chunks[1].id == "penpot:docs:2"


def test_store_upsert_replace_and_count() -> None:
    store = InMemoryVectorStore()
    c1 = DocumentChunk(id="a", namespace="penpot", text="draw shapes", source="s")
    c2 = DocumentChunk(id="a", namespace="penpot", text="draw vector shapes", source="s")
    store.upsert(c1)
    store.upsert(c2)
    assert store.count("penpot") == 1


def test_store_search_limit_and_empty_limit() -> None:
    store = InMemoryVectorStore()
    store.upsert(DocumentChunk(id="a", namespace="penpot", text="penpot path tool", source="s"))
    store.upsert(DocumentChunk(id="b", namespace="penpot", text="penpot typography", source="s"))
    assert store.search("penpot", "penpot", limit=1)[0].chunk_id in {"a", "b"}
    assert store.search("penpot", "penpot", limit=0) == []


def test_hybrid_retriever_format() -> None:
    store = InMemoryVectorStore()
    store.upsert(
        DocumentChunk(
            id="a",
            namespace="styles",
            text="brutalist palette",
            source="catalog",
        )
    )
    retriever = HybridRetriever(store=store)
    results = retriever.search("styles", "brutalist", limit=5)
    assert results[0]["id"] == "a"
    assert results[0]["source"] == "catalog"


def test_auto_learning_incremental_and_feedback() -> None:
    store = InMemoryVectorStore()
    feedback = FeedbackStore()
    manager = AutoLearningManager(store=store, feedback=feedback)
    inserted_first = manager.ingest_incremental(
        namespace="penpot",
        source="docs",
        docs=["path tool", "bezier nodes"],
        version="v1",
    )
    inserted_second = manager.ingest_incremental(
        namespace="penpot",
        source="docs",
        docs=["will be ignored"],
        version="v1",
    )
    manager.capture_feedback(chunk_id="penpot:docs:1", accepted=True)
    manager.capture_feedback(chunk_id="penpot:docs:2", accepted=False)
    assert inserted_first == 2
    assert inserted_second == 0
    assert feedback.accepted == ["penpot:docs:1"]
    assert feedback.rejected == ["penpot:docs:2"]
