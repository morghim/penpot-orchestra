"""Typer subcommands for KB ingestion, indexing, and vision captions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console

from orchestra_config import load_config_from_dict
from orchestra_rag.chunking import split_text_recursive
from orchestra_rag.dense_index import rebuild_dense_index_from_store
from orchestra_rag.ingest_sources import (
    extract_pdf_pages,
    fetch_url_text,
    iter_text_files,
    read_text_file,
)
from orchestra_rag.persistence import (
    load_store_from_kb,
    merge_kb_file,
    write_kb_payload,
)
from orchestra_rag.vision_caption import caption_image_openai

console = Console()
kb_app = typer.Typer(help="Knowledge base ingestion, merge, dense index, and image captions")


def _load_kb_root_and_rag(config_path: Path) -> tuple[Path, Any]:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = load_config_from_dict(raw)
    return Path(cfg.rag.kb_root), cfg.rag


def _out_path(kb_root: Path, namespace: str, source: str) -> Path:
    return kb_root / f"{namespace}-{source}.json"


@kb_app.command("ingest-url")
def kb_ingest_url(
    url: Annotated[str, typer.Argument(help="Page URL to fetch")],
    namespace: Annotated[str, typer.Option(help="KB namespace")] = "penpot",
    source: Annotated[str, typer.Option(help="Source label / file stem")] = "web",
    config_path: Annotated[Path, typer.Option(help="Orchestra config")] = Path("config.json"),
) -> None:
    """Fetch a URL, extract text, chunk, and merge into kb JSON."""
    kb_root, rag = _load_kb_root_and_rag(config_path)
    text = fetch_url_text(url)
    parts = split_text_recursive(
        text,
        chunk_size=rag.chunk_size,
        overlap=rag.chunk_overlap,
    )
    chunks: list[dict[str, Any]] = [
        {"text": p, "metadata": {"source_url": url, "title": url}}
        for p in parts
        if p.strip()
    ]
    out = _out_path(kb_root, namespace, source)
    payload = merge_kb_file(
        out,
        namespace=namespace,
        source=source,
        append_chunks=chunks,
    )
    write_kb_payload(out, payload)
    console.print(f"Merged {len(chunks)} chunk(s) into {out}")


@kb_app.command("ingest-pdf")
def kb_ingest_pdf(
    pdf_path: Annotated[Path, typer.Argument(help="Path to PDF file", exists=True)],
    namespace: Annotated[str, typer.Option(help="KB namespace")] = "penpot",
    source: Annotated[str, typer.Option(help="Source label")] = "pdf",
    config_path: Annotated[Path, typer.Option(help="Orchestra config")] = Path("config.json"),
) -> None:
    """Extract text per PDF page, chunk, and merge into kb JSON."""
    kb_root, rag = _load_kb_root_and_rag(config_path)
    pages = extract_pdf_pages(pdf_path)
    chunks: list[dict[str, Any]] = []
    resolved = str(pdf_path.resolve())
    for page_num, page_text in pages:
        parts = split_text_recursive(
            page_text,
            chunk_size=rag.chunk_size,
            overlap=rag.chunk_overlap,
        )
        for p in parts:
            if not p.strip():
                continue
            chunks.append(
                {
                    "text": p,
                    "metadata": {
                        "source_path": resolved,
                        "page": str(page_num),
                    },
                }
            )
    out = _out_path(kb_root, namespace, source)
    payload = merge_kb_file(
        out,
        namespace=namespace,
        source=source,
        append_chunks=chunks,
    )
    write_kb_payload(out, payload)
    console.print(f"Merged {len(chunks)} chunk(s) from PDF into {out}")


@kb_app.command("ingest-path")
def kb_ingest_path(
    root: Annotated[Path, typer.Argument(help="Directory to scan for .md/.txt")],
    namespace: Annotated[str, typer.Option(help="KB namespace")] = "project-context",
    source: Annotated[str, typer.Option(help="Source label")] = "docs",
    config_path: Annotated[Path, typer.Option(help="Orchestra config")] = Path("config.json"),
) -> None:
    """Ingest markdown/text files under a directory."""
    kb_root, rag = _load_kb_root_and_rag(config_path)
    files = iter_text_files(root)
    chunks: list[dict[str, Any]] = []
    for file_path in files:
        body = read_text_file(file_path)
        parts = split_text_recursive(
            body,
            chunk_size=rag.chunk_size,
            overlap=rag.chunk_overlap,
        )
        resolved = str(file_path.resolve())
        for p in parts:
            if not p.strip():
                continue
            chunks.append(
                {
                    "text": p,
                    "metadata": {
                        "source_path": resolved,
                        "title": file_path.name,
                    },
                }
            )
    out = _out_path(kb_root, namespace, source)
    payload = merge_kb_file(
        out,
        namespace=namespace,
        source=source,
        append_chunks=chunks,
    )
    write_kb_payload(out, payload)
    console.print(f"Merged {len(chunks)} chunk(s) from {len(files)} file(s) into {out}")


@kb_app.command("merge")
def kb_merge(
    target: Annotated[Path, typer.Argument(help="KB JSON file to create or update")],
    namespace: Annotated[str, typer.Option(help="Namespace when creating a new file")] = "penpot",
    source: Annotated[str, typer.Option(help="Source when creating a new file")] = "merged",
    docs_json: Annotated[
        str | None,
        typer.Option(help='JSON array of strings to append to "docs"'),
    ] = None,
    chunks_json: Annotated[
        str | None,
        typer.Option(help='JSON array of chunk objects to append to "chunks"'),
    ] = None,
) -> None:
    """Merge docs/chunks from JSON strings into a KB file."""
    append_docs: list[str] | None = None
    append_chunks: list[dict[str, Any]] | None = None
    if docs_json:
        parsed = json.loads(docs_json)
        if not isinstance(parsed, list):
            raise typer.BadParameter("docs-json must be a JSON array")
        append_docs = [str(x) for x in parsed]
    if chunks_json:
        parsed = json.loads(chunks_json)
        if not isinstance(parsed, list):
            raise typer.BadParameter("chunks-json must be a JSON array")
        append_chunks = [x for x in parsed if isinstance(x, dict)]
    if not append_docs and not append_chunks:
        raise typer.BadParameter("Provide --docs-json and/or --chunks-json")
    payload = merge_kb_file(
        target,
        namespace=namespace,
        source=source,
        append_docs=append_docs,
        append_chunks=append_chunks,
    )
    write_kb_payload(target, payload)
    console.print(f"Wrote {target}")


@kb_app.command("build-index")
def kb_build_index(
    namespace: Annotated[
        str | None,
        typer.Option(help="Single namespace to index; omit with --all"),
    ] = None,
    all_namespaces: Annotated[
        bool,
        typer.Option("--all", help="Index every namespace present in the KB store"),
    ] = False,
    config_path: Annotated[Path, typer.Option(help="Orchestra config")] = Path("config.json"),
) -> None:
    """Build dense embedding indices under kb/.index/ (requires rag-embed extras)."""
    kb_root, rag = _load_kb_root_and_rag(config_path)
    store = load_store_from_kb(kb_root)
    if all_namespaces:
        namespaces = store.namespaces()
    else:
        if not namespace:
            raise typer.BadParameter("Pass --namespace or --all")
        namespaces = [namespace]
    total = 0
    for ns in namespaces:
        n = rebuild_dense_index_from_store(
            kb_root,
            ns,
            store,
            rag.embedding_model,
        )
        console.print(f"Namespace {ns!r}: embedded {n} chunk(s)")
        total += n
    console.print(f"Done. Total chunks indexed: {total}")


@kb_app.command("caption-images")
def kb_caption_images(
    images: Annotated[list[Path], typer.Argument(help="Image files")],
    namespace: Annotated[str, typer.Option(help="KB namespace")] = "design-styles",
    source: Annotated[str, typer.Option(help="Source label")] = "vision",
    config_path: Annotated[Path, typer.Option(help="Orchestra config")] = Path("config.json"),
    model: Annotated[str, typer.Option(help="OpenAI vision-capable model")] = "gpt-4o-mini",
) -> None:
    """Caption images via OpenAI (OPENAI_API_KEY) and append structured chunks."""
    kb_root, rag = _load_kb_root_and_rag(config_path)
    chunks: list[dict[str, Any]] = []
    for img in images:
        caption = caption_image_openai(
            img,
            prompt=rag.vision_caption_prompt,
            model=model,
        )
        if not caption:
            console.print(f"[yellow]Skip (no caption)[/] {img}")
            continue
        resolved = str(img.resolve())
        chunks.append(
            {
                "text": caption,
                "metadata": {
                    "image_ref": resolved,
                    "visual_summary": caption[:500],
                    "title": img.name,
                },
            }
        )
    if not chunks:
        console.print("No captions produced; set OPENAI_API_KEY or check image paths.")
        raise typer.Exit(code=1)
    out = _out_path(kb_root, namespace, source)
    payload = merge_kb_file(
        out,
        namespace=namespace,
        source=source,
        append_chunks=chunks,
    )
    write_kb_payload(out, payload)
    console.print(f"Appended {len(chunks)} vision chunk(s) to {out}")


@kb_app.command("write")
def kb_write(
    namespace: Annotated[str, typer.Option(help="KB namespace")] = "penpot",
    source: Annotated[str, typer.Option(help="Source label")] = "manual",
    docs_json: Annotated[
        str | None,
        typer.Option(help='JSON array for "docs" (replaces when used with empty chunks)'),
    ] = None,
    chunks_json: Annotated[str | None, typer.Option(help='JSON array for "chunks"')] = None,
    config_path: Annotated[Path, typer.Option(help="Orchestra config")] = Path("config.json"),
) -> None:
    """Overwrite or create a namespace-source JSON snapshot from JSON arrays."""
    kb_root, _rag = _load_kb_root_and_rag(config_path)
    docs: list[str] = []
    if docs_json:
        parsed = json.loads(docs_json)
        if not isinstance(parsed, list):
            raise typer.BadParameter("docs-json must be a JSON array")
        docs = [str(x) for x in parsed]
    chunks: list[dict[str, Any]] | None = None
    if chunks_json:
        parsed = json.loads(chunks_json)
        if not isinstance(parsed, list):
            raise typer.BadParameter("chunks-json must be a JSON array")
        chunks = [x for x in parsed if isinstance(x, dict)]
    out = _out_path(kb_root, namespace, source)
    payload: dict[str, Any] = {"namespace": namespace, "source": source}
    if docs:
        payload["docs"] = docs
    if chunks is not None:
        payload["chunks"] = chunks
    write_kb_payload(out, payload)
    console.print(f"Wrote {out}")
