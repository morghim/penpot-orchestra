"""Optional vision captioning via OpenAI-compatible chat API (httpx only)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .ingest_sources import image_to_data_url


def caption_image_openai(
    image_path: Path,
    *,
    prompt: str,
    model: str = "gpt-4o-mini",
    api_key: str | None = None,
    base_url: str = "https://api.openai.com/v1",
    timeout: float = 120.0,
) -> str:
    """Return a text caption; empty string if no API key or on HTTP error."""
    key = api_key or os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        return ""
    try:
        import httpx
    except ImportError:
        return ""
    mime, data_url = image_to_data_url(image_path)
    if mime.startswith("text/") or len(data_url) > 8_000_000:
        return ""

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        "max_tokens": 1024,
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    url = f"{base_url.rstrip('/')}/chat/completions"
    try:
        response = httpx.post(url, json=payload, headers=headers, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return ""
        msg = choices[0].get("message", {})
        content = msg.get("content", "")
        return str(content).strip()
    except Exception:
        return ""
