"""Optional BM25 retrieval over DocumentChunk retrieval_text."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .ingest import tokenize_for_bm25
from .types import DocumentChunk

if TYPE_CHECKING:
    pass

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None  # type: ignore[misc, assignment]


def bm25_available() -> bool:
    return BM25Okapi is not None


def bm25_ranked_chunk_ids(
    chunks: list[DocumentChunk],
    query: str,
    *,
    limit: int,
) -> list[str]:
    """Return top chunk ids by BM25 over retrieval_text; empty if unavailable or no chunks."""
    if BM25Okapi is None or not chunks or limit <= 0:
        return []
    corpus = [tokenize_for_bm25(c.retrieval_text()) for c in chunks]
    bm25 = BM25Okapi(corpus)
    q_tokens = tokenize_for_bm25(query)
    scores = bm25.get_scores(q_tokens)
    ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [chunks[i].id for i in ranked_idx[:limit]]
