"""Ingestion and in-memory index used for deterministic tests."""

from __future__ import annotations

import hashlib
from collections import defaultdict

from .types import DocumentChunk, SearchHit


def _tokenize(text: str) -> set[str]:
    return {token for token in text.lower().split() if token}


def _tokenize_list(text: str) -> list[str]:
    return [token for token in text.lower().split() if token]


def stable_chunk_id(
    namespace: str,
    source: str,
    *,
    explicit_id: str | None,
    text: str,
    index: int,
) -> str:
    """Stable id: explicit JSON id, else hash of source + text, else positional."""
    if explicit_id and explicit_id.strip():
        return f"{namespace}:{explicit_id.strip()}"
    if text.strip():
        digest = hashlib.sha256(f"{source}:{text}".encode()).hexdigest()[:16]
        return f"{namespace}:{source}:{digest}"
    return f"{namespace}:{source}:{index}"


class InMemoryVectorStore:
    """Simple lexical score store to keep the implementation dependency-light."""

    def __init__(self) -> None:
        self._chunks: dict[str, list[DocumentChunk]] = defaultdict(list)

    def upsert(self, chunk: DocumentChunk) -> None:
        """Insert or replace chunk by id within namespace."""
        namespace_chunks = self._chunks[chunk.namespace]
        for idx, existing in enumerate(namespace_chunks):
            if existing.id == chunk.id:
                namespace_chunks[idx] = chunk
                return
        namespace_chunks.append(chunk)

    def count(self, namespace: str) -> int:
        return len(self._chunks.get(namespace, []))

    def search(self, namespace: str, query: str, limit: int = 5) -> list[SearchHit]:
        """Rank chunks by token overlap and return top N."""
        if limit <= 0:
            return []
        query_tokens = _tokenize(query)
        hits: list[SearchHit] = []
        for chunk in self._chunks.get(namespace, []):
            chunk_tokens = _tokenize(chunk.retrieval_text())
            overlap = len(query_tokens & chunk_tokens)
            if overlap > 0:
                hits.append(
                    SearchHit(
                        chunk_id=chunk.id,
                        score=float(overlap) / max(len(query_tokens), 1),
                        text=chunk.text,
                        source=chunk.source,
                    )
                )
        return sorted(hits, key=lambda item: item.score, reverse=True)[:limit]

    def chunks_in_namespace(self, namespace: str) -> list[DocumentChunk]:
        """Return a copy of chunks for the namespace (order preserved)."""
        return list(self._chunks.get(namespace, []))

    def chunk_by_id(self, namespace: str, chunk_id: str) -> DocumentChunk | None:
        """Return a chunk by id within namespace."""
        for chunk in self._chunks.get(namespace, []):
            if chunk.id == chunk_id:
                return chunk
        return None

    def namespaces(self) -> list[str]:
        """Sorted list of namespaces that contain at least one chunk."""
        return sorted(self._chunks.keys())


def ingest_documents(namespace: str, source: str, docs: list[str]) -> list[DocumentChunk]:
    """Convert raw texts into normalized chunks with stable positional IDs."""
    chunks: list[DocumentChunk] = []
    for index, doc in enumerate(docs, start=1):
        text = doc.strip()
        chunk = DocumentChunk(
            id=f"{namespace}:{source}:{index}",
            namespace=namespace,
            text=text,
            source=source,
        )
        chunks.append(chunk)
    return chunks


def ingest_chunk_records(
    namespace: str,
    source: str,
    records: list[dict[str, object]],
) -> list[DocumentChunk]:
    """Build DocumentChunk list from KB JSON `chunks` objects."""
    chunks: list[DocumentChunk] = []
    for index, raw in enumerate(records, start=1):
        text = str(raw.get("text", "")).strip()
        meta_raw = raw.get("metadata")
        metadata: dict[str, str] = {}
        if isinstance(meta_raw, dict):
            metadata = {str(k): str(v) for k, v in meta_raw.items()}
        tags_raw = raw.get("tags")
        tags: tuple[str, ...] = ()
        if isinstance(tags_raw, list):
            tags = tuple(str(t) for t in tags_raw)
        explicit = raw.get("id")
        explicit_id = str(explicit).strip() if explicit is not None else None
        cid = stable_chunk_id(
            namespace,
            source,
            explicit_id=explicit_id,
            text=text,
            index=index,
        )
        chunks.append(
            DocumentChunk(
                id=cid,
                namespace=namespace,
                text=text,
                source=source,
                tags=tags,
                metadata=metadata,
            )
        )
    return chunks


def tokenize_for_bm25(text: str) -> list[str]:
    """Whitespace tokenizer aligned with lexical overlap."""
    return _tokenize_list(text)
