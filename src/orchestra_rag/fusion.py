"""Rank fusion for hybrid retrieval."""

from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def reciprocal_rank_fusion(
    ranked_lists: list[list[T]],
    *,
    k: int = 60,
    limit: int = 5,
) -> list[tuple[T, float]]:
    """RRF merge: score(item) = sum 1/(k + rank) across lists (rank 1-based)."""
    if k < 1:
        k = 1
    scores: dict[T, float] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ordered[:limit]
