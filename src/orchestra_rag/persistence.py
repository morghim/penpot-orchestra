"""Persistence helpers for runtime knowledge snapshots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from .ingest import InMemoryVectorStore, ingest_chunk_records, ingest_documents


def load_store_from_kb(kb_root: Path) -> InMemoryVectorStore:
    """Load JSON knowledge snapshots from disk into in-memory store."""
    store = InMemoryVectorStore()
    if not kb_root.exists():
        return store
    for path in sorted(kb_root.glob("*.json")):
        if path.name.startswith("."):
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        namespace = str(raw.get("namespace", "penpot"))
        source = str(raw.get("source", path.stem))
        docs = [str(item) for item in raw.get("docs", [])]
        for chunk in ingest_documents(
            namespace=namespace,
            source=source,
            docs=docs,
        ):
            store.upsert(chunk)
        chunks_raw = raw.get("chunks")
        if isinstance(chunks_raw, list):
            dict_rows = [item for item in chunks_raw if isinstance(item, dict)]
            for chunk in ingest_chunk_records(
                namespace=namespace,
                source=source,
                records=dict_rows,
            ):
                store.upsert(chunk)
    return store


def save_docs_snapshot(
    kb_root: Path,
    namespace: str,
    source: str,
    docs: list[str],
) -> Path:
    """Persist docs snapshot as JSON for future runtime loading."""
    kb_root.mkdir(parents=True, exist_ok=True)
    path = kb_root / f"{namespace}-{source}.json"
    payload = {"namespace": namespace, "source": source, "docs": docs}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def save_kb_snapshot(
    kb_root: Path,
    namespace: str,
    source: str,
    *,
    docs: list[str] | None = None,
    chunks: list[dict[str, Any]] | None = None,
) -> Path:
    """Write a KB JSON file with optional docs and/or structured chunks."""
    kb_root.mkdir(parents=True, exist_ok=True)
    path = kb_root / f"{namespace}-{source}.json"
    payload: dict[str, Any] = {"namespace": namespace, "source": source}
    if docs is not None:
        payload["docs"] = docs
    if chunks is not None:
        payload["chunks"] = chunks
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def read_kb_file(path: Path) -> dict[str, Any]:
    """Load a single KB JSON file as a dict."""
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def merge_kb_file(
    path: Path,
    *,
    namespace: str,
    source: str,
    append_docs: list[str] | None = None,
    append_chunks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Merge new docs/chunks into an existing KB file dict and return payload."""
    if path.exists():
        raw = read_kb_file(path)
        namespace = str(raw.get("namespace", namespace))
        source = str(raw.get("source", source))
    else:
        raw = {}
    docs = [str(x) for x in raw.get("docs", [])]
    if append_docs:
        docs.extend(append_docs)
    chunks_existing = raw.get("chunks")
    chunks: list[dict[str, Any]] = []
    if isinstance(chunks_existing, list):
        chunks.extend(item for item in chunks_existing if isinstance(item, dict))
    if append_chunks:
        chunks.extend(append_chunks)
    out: dict[str, Any] = {"namespace": namespace, "source": source, "docs": docs}
    if chunks:
        out["chunks"] = chunks
    return out


def write_kb_payload(path: Path, payload: dict[str, Any]) -> None:
    """Write a KB JSON payload to an explicit path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
