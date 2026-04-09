"""Text splitting for ingestion pipelines."""

from __future__ import annotations


def split_text_recursive(
    text: str,
    *,
    chunk_size: int,
    overlap: int,
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " ", ""),
) -> list[str]:
    """Split long text into overlapping chunks (recursive by separator priority)."""
    if chunk_size <= 0:
        return [text.strip()] if text.strip() else []
    if overlap >= chunk_size:
        overlap = max(0, chunk_size // 4)
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= chunk_size:
        return [stripped]

    chunks: list[str] = []
    remaining = stripped
    while remaining:
        if len(remaining) <= chunk_size:
            piece = remaining.strip()
            if piece:
                chunks.append(piece)
            break
        window = remaining[:chunk_size]
        split_at = -1
        for sep in separators:
            if not sep:
                split_at = chunk_size
                break
            idx = window.rfind(sep)
            if idx >= chunk_size // 2:
                split_at = idx + len(sep)
                break
        if split_at <= 0:
            split_at = chunk_size
        piece = remaining[:split_at].strip()
        if piece:
            chunks.append(piece)
        step = max(1, split_at - overlap)
        remaining = remaining[step:].lstrip()

    return chunks
