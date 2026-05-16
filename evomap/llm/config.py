"""
LLM layer configuration — maps processing layers to providers via env vars.

Layer → default backend → rationale
─────────────────────────────────────────────────────────────────────────────
extraction  ollama / gemma3:27b    Low-level NER + relation extraction.
                                   Runs locally, zero API cost, fast.
                                   A 27B local model is more than capable for
                                   structured JSON extraction from short text.

synthesis   deepseek / deepseek-chat   WikiPage + long-form knowledge synthesis.
                                       DeepSeek-V3 has 64K context at low cost,
                                       ideal for pulling together many entities
                                       into a coherent narrative.

insight     anthropic / claude-sonnet-4-6  Hypothesis generation + validation.
                                           Requires strong reasoning; Claude Sonnet
                                           outperforms on structured multi-step tasks.

Override any layer via environment variables:

    EXTRACTION_LLM_BACKEND=anthropic  EXTRACTION_LLM_MODEL=claude-haiku-4-5-20251001
    SYNTHESIS_LLM_BACKEND=anthropic   SYNTHESIS_LLM_MODEL=claude-opus-4-7
    INSIGHT_LLM_BACKEND=deepseek      INSIGHT_LLM_MODEL=deepseek-reasoner
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .providers import LLMProvider, AnthropicProvider, OpenAICompatProvider


@dataclass(frozen=True)
class LLMLayerConfig:
    extraction: LLMProvider  # entity/relation extraction   — low-level, prefer local
    synthesis: LLMProvider   # WikiPage / long synthesis     — large context needed
    insight: LLMProvider     # hypothesis + validation       — strong reasoning needed


def _build_provider(
    backend_env: str,
    model_env: str,
    default_backend: str,
    default_model: str,
    json_mode: bool = False,  # enable for extraction layer — local models need this
) -> LLMProvider:
    backend = os.getenv(backend_env, default_backend)
    model = os.getenv(model_env, default_model)

    if backend == "ollama":
        return OpenAICompatProvider(
            model=model,
            base_url=os.getenv("OLLAMA_URL", "http://localhost:11434/v1"),
            api_key="ollama",
            json_mode=json_mode,
        )
    if backend == "deepseek":
        return OpenAICompatProvider(
            model=model,
            base_url="https://api.deepseek.com/v1",
            api_key=os.environ["DEEPSEEK_API_KEY"],
            json_mode=json_mode,
        )
    if backend == "anthropic":
        return AnthropicProvider(model=model)

    raise ValueError(
        f"Unknown LLM backend '{backend}' (from {backend_env}). "
        "Valid options: ollama, deepseek, anthropic"
    )


def from_env() -> LLMLayerConfig:
    """Build LLMLayerConfig by reading environment variables."""
    return LLMLayerConfig(
        extraction=_build_provider(
            "EXTRACTION_LLM_BACKEND", "EXTRACTION_LLM_MODEL",
            default_backend="ollama",
            default_model="gemma3:27b",
            json_mode=True,  # entity/relation extraction always outputs JSON
        ),
        synthesis=_build_provider(
            "SYNTHESIS_LLM_BACKEND", "SYNTHESIS_LLM_MODEL",
            default_backend="deepseek",
            default_model="deepseek-chat",
        ),
        insight=_build_provider(
            "INSIGHT_LLM_BACKEND", "INSIGHT_LLM_MODEL",
            default_backend="anthropic",
            default_model="claude-sonnet-4-6",
        ),
    )
