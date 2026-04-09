"""RAG ingestion, retrieval, and auto-learning primitives."""

from .auto_learning import AutoLearningManager, FeedbackStore
from .chunking import split_text_recursive
from .dense_index import rebuild_dense_index_from_store
from .ingest import (
    InMemoryVectorStore,
    ingest_chunk_records,
    ingest_documents,
    stable_chunk_id,
    tokenize_for_bm25,
)
from .kb_write import KbAppendResult, append_chunks_to_kb_file, kb_snapshot_path
from .persistence import (
    load_store_from_kb,
    merge_kb_file,
    read_kb_file,
    save_docs_snapshot,
    save_kb_snapshot,
    write_kb_payload,
)
from .retriever import HybridRetriever, hit_to_dict
from .types import DocumentChunk, SearchHit

__all__ = [
    "AutoLearningManager",
    "KbAppendResult",
    "DocumentChunk",
    "FeedbackStore",
    "HybridRetriever",
    "append_chunks_to_kb_file",
    "InMemoryVectorStore",
    "SearchHit",
    "hit_to_dict",
    "kb_snapshot_path",
    "ingest_chunk_records",
    "ingest_documents",
    "load_store_from_kb",
    "merge_kb_file",
    "read_kb_file",
    "rebuild_dense_index_from_store",
    "save_docs_snapshot",
    "save_kb_snapshot",
    "split_text_recursive",
    "stable_chunk_id",
    "tokenize_for_bm25",
    "write_kb_payload",
]
