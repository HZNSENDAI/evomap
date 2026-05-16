"""
LLM provider abstraction layer.

Three concrete providers:
  AnthropicProvider     — Claude models via Anthropic SDK
  OpenAICompatProvider  — Anything with an OpenAI-compatible API:
                            Ollama  (local: Gemma, Qwen, Mistral, …)
                            DeepSeek (cloud, large context window)

All providers expose a single async `complete(messages, max_tokens, temperature) -> str`
method so extraction, synthesis, and insight modules are provider-agnostic.
"""

from __future__ import annotations

import logging
from typing import Protocol

logger = logging.getLogger(__name__)


class LLMProvider(Protocol):
    """Minimal async completion interface. All providers must satisfy this."""

    model_name: str

    async def complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str: ...


class AnthropicProvider:
    """Claude models — best for reasoning-heavy insight generation."""

    def __init__(self, model: str, api_key: str | None = None) -> None:
        from anthropic import AsyncAnthropic
        self._client = AsyncAnthropic(api_key=api_key)
        self.model_name = model

    async def complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        response = await self._client.messages.create(
            model=self.model_name,
            max_tokens=max_tokens,
            messages=messages,
        )
        return response.content[0].text.strip()


class OpenAICompatProvider:
    """
    OpenAI-API-compatible endpoint.

    Covers two backends:
      Ollama  — local models (Gemma, Qwen2.5, Mistral, …)
                base_url="http://localhost:11434/v1", api_key="ollama"
      DeepSeek — large-context cloud model
                base_url="https://api.deepseek.com/v1", api_key=DEEPSEEK_API_KEY
    """

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "placeholder",
        json_mode: bool = False,
    ) -> None:
        from openai import AsyncOpenAI
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        self.model_name = model
        self._json_mode = json_mode  # forces {"type":"json_object"} response format

    async def complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        kwargs: dict = dict(
            model=self.model_name,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        if self._json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = await self._client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content
        return (content or "").strip()
