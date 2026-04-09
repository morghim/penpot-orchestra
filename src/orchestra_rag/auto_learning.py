"""Auto-learning helpers for incremental corpus updates."""

from __future__ import annotations

from dataclasses import dataclass, field

from .ingest import InMemoryVectorStore, ingest_documents


@dataclass(slots=True)
class FeedbackStore:
    """Store accepted/rejected retrieval feedback."""

    accepted: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)

    def record(self, chunk_id: str, accepted: bool) -> None:
        if accepted:
            self.accepted.append(chunk_id)
        else:
            self.rejected.append(chunk_id)


@dataclass(slots=True)
class AutoLearningManager:
    """Coordinates incremental ingestion and feedback capture."""

    store: InMemoryVectorStore
    feedback: FeedbackStore
    corpus_versions: list[str] = field(default_factory=list)

    def ingest_incremental(self, namespace: str, source: str, docs: list[str], version: str) -> int:
        """Ingest docs and mark version if it has not been processed."""
        if version in self.corpus_versions:
            return 0
        chunks = ingest_documents(namespace=namespace, source=source, docs=docs)
        for chunk in chunks:
            self.store.upsert(chunk)
        self.corpus_versions.append(version)
        return len(chunks)

    def capture_feedback(self, chunk_id: str, accepted: bool) -> None:
        self.feedback.record(chunk_id=chunk_id, accepted=accepted)
