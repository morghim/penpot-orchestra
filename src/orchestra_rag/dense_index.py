"""Dense embedding index (numpy + optional fastembed)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

from .ingest import InMemoryVectorStore

if TYPE_CHECKING:
    import numpy as np
else:
    try:
        import numpy as np
    except ImportError:
        np = None  # type: ignore[misc, assignment]


def index_dir(kb_root: Path) -> Path:
    return kb_root / ".index"


def numpy_available() -> bool:
    return np is not None


def save_dense_namespace(
    kb_root: Path,
    namespace: str,
    *,
    chunk_ids: list[str],
    embeddings: np.ndarray,
    model_name: str,
) -> Path:
    """Persist embeddings and metadata for one namespace."""
    root = index_dir(kb_root)
    root.mkdir(parents=True, exist_ok=True)
    meta = {"model": model_name, "chunk_ids": chunk_ids, "namespace": namespace}
    meta_path = root / f"{namespace}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    npz_path = root / f"{namespace}.npz"
    np.savez_compressed(npz_path, embeddings=embeddings)
    return npz_path


def load_dense_namespace(
    kb_root: Path,
    namespace: str,
) -> tuple[np.ndarray, list[str], str] | None:
    """Load (embeddings, chunk_ids, model_name) or None if missing."""
    if np is None:
        return None
    root = index_dir(kb_root)
    meta_path = root / f"{namespace}.meta.json"
    npz_path = root / f"{namespace}.npz"
    if not meta_path.is_file() or not npz_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    chunk_ids = [str(x) for x in meta.get("chunk_ids", [])]
    model_name = str(meta.get("model", ""))
    data = np.load(npz_path)
    emb = data["embeddings"]
    return emb, chunk_ids, model_name


def cosine_top_ids(
    query_embedding: np.ndarray,
    embeddings: np.ndarray,
    chunk_ids: list[str],
    *,
    limit: int,
) -> list[str]:
    """Return top chunk_ids by cosine similarity."""
    if np is None or limit <= 0 or len(chunk_ids) == 0:
        return []
    if embeddings.shape[0] != len(chunk_ids):
        return []
    q = query_embedding.astype(np.float64).ravel()
    norm_q = np.linalg.norm(q)
    if norm_q < 1e-12:
        return []
    q = q / norm_q
    m = embeddings.astype(np.float64)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1e-12, norms)
    m = m / norms
    sims = m @ q
    k = min(limit, len(chunk_ids))
    idx = np.argpartition(-sims, k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return [chunk_ids[int(i)] for i in idx]


def embed_texts_fastembed(model_name: str, texts: list[str]) -> np.ndarray:
    """Embed texts with fastembed (optional dependency)."""
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name=model_name)
    vectors = list(model.embed(texts))
    if np is None:
        raise RuntimeError("numpy required for dense index")
    return cast(np.ndarray, np.array(vectors, dtype=np.float32))


def embed_query_fastembed(model_name: str, text: str) -> np.ndarray:
    """Single-query embedding."""
    matrix = embed_texts_fastembed(model_name, [text])
    return cast(np.ndarray, matrix[0])


def build_embeddings_for_chunks(
    texts: list[str],
    *,
    model_name: str,
    embed_fn: Callable[[str, list[str]], np.ndarray] | None = None,
) -> np.ndarray:
    """Build embedding matrix; uses fastembed when embed_fn is None."""
    if embed_fn is not None:
        return embed_fn(model_name, texts)
    return embed_texts_fastembed(model_name, texts)


def rebuild_dense_index_namespace(
    kb_root: Path,
    namespace: str,
    *,
    chunk_ids: list[str],
    texts: list[str],
    model_name: str,
    embed_fn: Callable[[str, list[str]], np.ndarray] | None = None,
) -> int:
    """Embed chunk texts and persist a dense index for one namespace."""
    if not chunk_ids or not texts or len(chunk_ids) != len(texts):
        return 0
    emb = build_embeddings_for_chunks(texts, model_name=model_name, embed_fn=embed_fn)
    save_dense_namespace(
        kb_root,
        namespace,
        chunk_ids=chunk_ids,
        embeddings=emb,
        model_name=model_name,
    )
    return len(chunk_ids)


def rebuild_dense_index_from_store(
    kb_root: Path,
    namespace: str,
    store: InMemoryVectorStore,
    model_name: str,
    embed_fn: Callable[[str, list[str]], np.ndarray] | None = None,
) -> int:
    """Embed all chunks in a namespace from the in-memory store."""
    chunks = store.chunks_in_namespace(namespace)
    chunk_ids = [c.id for c in chunks]
    texts = [c.retrieval_text() for c in chunks]
    if not chunk_ids:
        return 0
    return rebuild_dense_index_namespace(
        kb_root,
        namespace,
        chunk_ids=chunk_ids,
        texts=texts,
        model_name=model_name,
        embed_fn=embed_fn,
    )
