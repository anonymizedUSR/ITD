"""Minimal OpenRouter client built on the OpenAI SDK.

OpenRouter exposes an OpenAI-compatible API, so the standard ``openai`` package
talks to it directly when pointed at https://openrouter.ai/api/v1.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Union

from openai import OpenAI


_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


_ALIASES = {
    "qwen72b": "qwen/qwen-2.5-72b-instruct",
    "qwen7b": "qwen/qwen-2.5-7b-instruct",
    "gpt4o-2024-05-13": "openai/gpt-4o-2024-05-13",
    "gpt4o-mini": "openai/gpt-4o-mini",
}


def resolve_model(name: str) -> str:
    return _ALIASES.get(name, name)


@dataclass
class ChatResponse:
    content: str


class OpenRouterClient:
    """Thin wrapper around openai.OpenAI for chat completions via OpenRouter."""

    def __init__(self, model: str, api_key: Optional[str] = None,
                 temperature: float = 0.1, max_tokens: int = 2048):
        api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY not set")
        self.model = resolve_model(model)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = OpenAI(api_key=api_key, base_url=_OPENROUTER_BASE_URL)

    @staticmethod
    def _normalize(messages) -> List[dict]:
        """Accept either plain dicts or LangChain-style message objects."""
        out = []
        for m in messages:
            if isinstance(m, dict):
                out.append(m)
                continue
            mtype = getattr(m, "type", None) or getattr(m, "role", None)
            role = {"system": "system", "human": "user", "user": "user",
                    "ai": "assistant", "assistant": "assistant"}.get(mtype, "user")
            out.append({"role": role, "content": getattr(m, "content", str(m))})
        return out

    def chat(self, messages) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=self._normalize(messages),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return resp.choices[0].message.content or ""

    def invoke(self, messages) -> ChatResponse:
        return ChatResponse(content=self.chat(messages))
