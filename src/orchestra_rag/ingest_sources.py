"""Fetch and extract text from URLs, PDFs, and local files (optional dependencies)."""

from __future__ import annotations

import base64
import mimetypes
import re
from pathlib import Path


def _strip_html_fallback(html: str) -> str:
    t = re.sub(r"(?is)<script.*?>.*?</script>", "", html)
    t = re.sub(r"(?is)<style.*?>.*?</style>", "", t)
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def fetch_url_text(url: str, *, timeout: float = 30.0) -> str:
    """Download URL and extract main text (httpx + trafilatura)."""
    import httpx
    import trafilatura

    response = httpx.get(url, timeout=timeout, follow_redirects=True)
    response.raise_for_status()
    html = response.text
    extracted = trafilatura.extract(html)
    if extracted and extracted.strip():
        return extracted.strip()
    bare = trafilatura.extract(html, include_tables=True)
    if bare and bare.strip():
        return bare.strip()
    return _strip_html_fallback(html)[:200_000]


def extract_pdf_pages(path: Path) -> list[tuple[int, str]]:
    """Return (1-based page number, text) per page using PyMuPDF."""
    import fitz

    doc = fitz.open(path)
    pages: list[tuple[int, str]] = []
    try:
        for i in range(len(doc)):
            page = doc.load_page(i)
            text = page.get_text() or ""
            pages.append((i + 1, text.strip()))
    finally:
        doc.close()
    return pages


def iter_text_files(root: Path, *, suffixes: frozenset[str] | None = None) -> list[Path]:
    """List readable text/markdown files under root."""
    allowed = suffixes or frozenset({".md", ".txt", ".markdown"})
    if not root.is_dir():
        return []
    out: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in allowed:
            out.append(path)
    return out


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def image_to_data_url(path: Path) -> tuple[str, str]:
    """Return (mime, data_url) for a small image file."""
    mime, _ = mimetypes.guess_type(path.name)
    if not mime:
        mime = "application/octet-stream"
    raw = path.read_bytes()
    b64 = base64.standard_b64encode(raw).decode("ascii")
    return mime, f"data:{mime};base64,{b64}"
