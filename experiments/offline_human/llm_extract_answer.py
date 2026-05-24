"""Shims used by the offline-human curation pipeline."""
from __future__ import annotations

import re
from typing import Optional

from src.clients import OpenRouterClient
from src.clients.openrouter_client import resolve_model


def html_to_visible_text(html: str, max_chars: int = 24000) -> str:
    """Strip scripts/styles and collapse whitespace; truncate to ``max_chars``."""
    if not html:
        return ""
    try:
        from bs4 import BeautifulSoup
    except ImportError as e:
        raise RuntimeError("html_to_visible_text requires beautifulsoup4") from e
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "iframe"]):
        tag.decompose()
    text = soup.get_text(separator=" ")
    text = re.sub(r"\s+", " ", text).strip()
    if max_chars and len(text) > max_chars:
        text = text[:max_chars] + " ... [truncated]"
    return text


def make_client(model: str = "openai/gpt-4o-mini",
                api_key: Optional[str] = None,
                max_tokens: int = 400) -> OpenRouterClient:
    """Construct an OpenRouter client matching the offline-human pipeline defaults."""
    return OpenRouterClient(model=resolve_model(model), api_key=api_key,
                            temperature=0.0, max_tokens=max_tokens)
