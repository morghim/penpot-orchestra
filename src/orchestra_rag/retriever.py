"""Hybrid retriever facade for MCP and CLI consumers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from orchestra_config import RagConfig, RagRetrievalMode

from .bm25_search import bm25_available, bm25_ranked_chunk_ids
from .dense_index import (
    cosine_top_ids,
    embed_query_fastembed,
    load_dense_namespace,
    numpy_available,
)
from .fusion import reciprocal_rank_fusion
from .ingest import InMemoryVectorStore
from .persistence import load_store_from_kb
from .types import DocumentChunk


def hit_to_dict(chunk: DocumentChunk, score: float) -> dict[str, str]:
    """Serialize a chunk for tool consumers (values are strings only)."""
    out: dict[str, str] = {
        "id": chunk.id,
        "score": f"{score:.3f}",
        "source": chunk.source,
        "text": chunk.text,
    }
    if chunk.metadata:
        out["metadata"] = json.dumps(chunk.metadata, sort_keys=True)
    if chunk.tags:
        out["tags"] = ",".join(chunk.tags)
    return out


@dataclass(slots=True)
class HybridRetriever:
    """Lexical, BM25, dense, or RRF-hybrid search over the in-memory KB store."""

    store: InMemoryVectorStore
    rag: RagConfig = field(default_factory=RagConfig)
    kb_root: Path = field(default_factory=lambda: Path("kb"))

    def reload_from_disk(self) -> None:
        """Replace the in-memory store from kb_root JSON snapshots."""
        self.store = load_store_from_kb(self.kb_root)

    def search(self, namespace: str, query: str, limit: int = 5) -> list[dict[str, str]]:
        if limit <= 0:
            return []
        mode = self.rag.retrieval
        if mode == RagRetrievalMode.lexical_only:
            return self._from_lexical(namespace, query, limit)

        chunks = self.store.chunks_in_namespace(namespace)
        pool = max(limit, 20)

        if mode == RagRetrievalMode.bm25:
            if bm25_available():
                ids = bm25_ranked_chunk_ids(chunks, query, limit=pool)
                if ids:
                    return self._ordered_hits(namespace, ids[:limit])
            return self._from_lexical(namespace, query, limit)

        if mode == RagRetrievalMode.dense:
            dense_ids = self._dense_ranked_ids(namespace, query, pool)
            if dense_ids:
                return self._ordered_hits(namespace, dense_ids[:limit])
            return self._from_lexical(namespace, query, limit)

        # hybrid
        lexical_ids = [h.chunk_id for h in self.store.search(namespace, query, limit=pool)]
        bm25_ids: list[str] = []
        if bm25_available():
            bm25_ids = bm25_ranked_chunk_ids(chunks, query, limit=pool)
        dense_ids = self._dense_ranked_ids(namespace, query, pool)
        ranked_lists = [lst for lst in (lexical_ids, bm25_ids, dense_ids) if lst]
        if not ranked_lists:
            return self._from_lexical(namespace, query, limit)
        fused = reciprocal_rank_fusion(ranked_lists, k=self.rag.rrf_k, limit=limit)
        return self._rrf_hits(namespace, fused)

    def _from_lexical(self, namespace: str, query: str, limit: int) -> list[dict[str, str]]:
        hits = self.store.search(namespace=namespace, query=query, limit=limit)
        out: list[dict[str, str]] = []
        for hit in hits:
            chunk = self.store.chunk_by_id(namespace, hit.chunk_id)
            if chunk is None:
                out.append(
                    {
                        "id": hit.chunk_id,
                        "score": f"{hit.score:.3f}",
                        "source": hit.source,
                        "text": hit.text,
                    }
                )
            else:
                out.append(hit_to_dict(chunk, hit.score))
        return out

    def _ordered_hits(self, namespace: str, ids: list[str]) -> list[dict[str, str]]:
        results: list[dict[str, str]] = []
        for rank, cid in enumerate(ids, start=1):
            chunk = self.store.chunk_by_id(namespace, cid)
            if chunk is not None:
                results.append(hit_to_dict(chunk, 1.0 / rank))
        return results

    def _rrf_hits(
        self,
        namespace: str,
        fused: list[tuple[str, float]],
    ) -> list[dict[str, str]]:
        results: list[dict[str, str]] = []
        for cid, score in fused:
            chunk = self.store.chunk_by_id(namespace, cid)
            if chunk is not None:
                results.append(hit_to_dict(chunk, score))
        return results

    def _dense_ranked_ids(self, namespace: str, query: str, limit: int) -> list[str]:
        if not numpy_available() or limit <= 0:
            return []
        loaded = load_dense_namespace(self.kb_root, namespace)
        if loaded is None:
            return []
        embeddings, chunk_ids, model_name = loaded
        model = model_name.strip() or self.rag.embedding_model
        try:
            qv = embed_query_fastembed(model, query)
        except Exception:
            return []
        return cosine_top_ids(qv, embeddings, chunk_ids, limit=limit)
