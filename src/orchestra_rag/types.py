"""Shared types for knowledge chunks and search hits."""

from __future__ import annotations

from dataclasses import dataclass, field

_RETRIEVAL_META_KEYS = (
    "title",
    "visual_summary",
    "keywords",
    "source_url",
    "source_path",
    "page",
    "image_ref",
)


@dataclass(slots=True)
class DocumentChunk:
    """A normalized chunk stored in the knowledge base."""

    id: str
    namespace: str
    text: str
    source: str
    tags: tuple[str, ...] = ()
    metadata: dict[str, str] = field(default_factory=dict)

    def retrieval_text(self) -> str:
        """Text used for lexical / dense retrieval (metadata prefix + body)."""
        parts: list[str] = []
        for key in _RETRIEVAL_META_KEYS:
            val = self.metadata.get(key)
            if val:
                parts.append(str(val).strip())
        prefix = " ".join(parts)
        body = self.text.strip()
        if prefix:
            return f"{prefix}\n\n{body}" if body else prefix
        return body


@dataclass(slots=True)
class SearchHit:
    """A ranked retrieval hit."""

    chunk_id: str
    score: float
    text: str
    source: str
