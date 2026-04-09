"""Validated append of structured chunks into KB JSON snapshots."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from orchestra_config import RagConfig

from .persistence import merge_kb_file, write_kb_payload


@dataclass(slots=True)
class KbAppendResult:
    """Outcome of append_chunks_to_kb_file."""

    ok: bool
    path: Path | None = None
    chunks_written: int = 0
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


def kb_snapshot_path(kb_root: Path, namespace: str, source: str) -> Path:
    """Path for namespace-source KB JSON under kb_root."""
    return kb_root / f"{namespace}-{source}.json"


def _normalize_chunk_dict(raw: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Return (normalized_chunk, error_message)."""
    text = raw.get("text")
    if text is None:
        return None, "chunk missing text"
    body = str(text).strip()
    if not body:
        return None, "chunk text is empty"
    out: dict[str, Any] = {"text": body}
    meta = raw.get("metadata")
    if meta is not None:
        if not isinstance(meta, dict):
            return None, "metadata must be an object"
        out["metadata"] = {str(k): str(v) for k, v in meta.items()}
    tags_raw = raw.get("tags")
    if tags_raw is not None:
        if not isinstance(tags_raw, list):
            return None, "tags must be an array"
        out["tags"] = [str(t) for t in tags_raw]
    if "id" in raw and raw["id"] is not None:
        sid = str(raw["id"]).strip()
        if sid:
            out["id"] = sid
    return out, None


def append_chunks_to_kb_file(
    kb_root: Path,
    namespace: str,
    source: str,
    records: list[dict[str, Any]],
    rag: RagConfig,
    *,
    enforce_namespace_allowlist: bool = True,
) -> KbAppendResult:
    """Merge validated chunk records into kb JSON; optionally enforce rag.kb_write_namespaces."""
    ns = namespace.strip()
    src = source.strip()
    if not ns or not src:
        return KbAppendResult(ok=False, error="namespace and source must be non-empty")
    if enforce_namespace_allowlist and ns not in set(rag.kb_write_namespaces):
        return KbAppendResult(
            ok=False,
            error=f"namespace {ns!r} is not in rag.kb_write_namespaces",
        )
    if len(records) > rag.kb_write_max_chunks_per_call:
        return KbAppendResult(
            ok=False,
            error=(
                f"too many chunks ({len(records)}); "
                f"max is {rag.kb_write_max_chunks_per_call}"
            ),
        )
    normalized: list[dict[str, Any]] = []
    total_chars = 0
    for i, raw in enumerate(records):
        if not isinstance(raw, dict):
            return KbAppendResult(ok=False, error=f"chunk {i} is not an object")
        chunk, err = _normalize_chunk_dict(raw)
        if err or chunk is None:
            return KbAppendResult(ok=False, error=f"chunk {i}: {err}")
        tlen = len(chunk["text"])
        if tlen > rag.kb_write_max_chars_per_chunk:
            return KbAppendResult(
                ok=False,
                error=(
                    f"chunk {i} exceeds kb_write_max_chars_per_chunk "
                    f"({tlen} > {rag.kb_write_max_chars_per_chunk})"
                ),
            )
        total_chars += tlen
        normalized.append(chunk)
    if total_chars > rag.kb_write_max_total_chars:
        return KbAppendResult(
            ok=False,
            error=(
                f"total chunk text length {total_chars} exceeds "
                f"kb_write_max_total_chars ({rag.kb_write_max_total_chars})"
            ),
        )
    out_path = kb_snapshot_path(kb_root, ns, src)
    payload = merge_kb_file(
        out_path,
        namespace=ns,
        source=src,
        append_chunks=normalized,
    )
    write_kb_payload(out_path, payload)
    return KbAppendResult(
        ok=True,
        path=out_path,
        chunks_written=len(normalized),
    )
