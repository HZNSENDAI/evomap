"""
Cross-encoder reranker — second-stage ranking over RRF-fused candidates.

Uses sentence-transformers cross-encoder to score (query, passage) pairs.
Runs synchronously in a thread pool to avoid blocking the async event loop.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from sentence_transformers import CrossEncoder

from .hybrid import RankedResult

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# Above model: 22M params, ~15ms/pair on CPU, strong on technical text


@dataclass
class RerankedResult:
    result: RankedResult
    rerank_score: float
    original_rank: int


class CrossEncoderReranker:
    """
    Wraps a cross-encoder model. Call `rerank()` after RRF fusion.
    The cross-encoder sees the full (query, entity_description) pair,
    so it captures semantic nuance that embedding-based retrieval misses.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self._model = CrossEncoder(model_name)
        logger.info("Loaded cross-encoder: %s", model_name)

    async def rerank(
        self,
        query: str,
        candidates: list[RankedResult],
        top_k: int | None = None,
    ) -> list[RerankedResult]:
        """
        Score each candidate against the query, return sorted by rerank_score.
        Runs the cross-encoder in a thread pool (CPU-bound).
        """
        if not candidates:
            return []

        pairs = [(query, f"{r.name}. {r.description}") for r in candidates]

        scores: list[float] = await asyncio.to_thread(
            self._model.predict, pairs
        )

        reranked = [
            RerankedResult(
                result=candidate,
                rerank_score=float(score),
                original_rank=i,
            )
            for i, (candidate, score) in enumerate(zip(candidates, scores))
        ]
        reranked.sort(key=lambda r: r.rerank_score, reverse=True)

        if top_k is not None:
            reranked = reranked[:top_k]

        return reranked

    def rerank_sync(
        self,
        query: str,
        candidates: list[RankedResult],
        top_k: int | None = None,
    ) -> list[RerankedResult]:
        """Synchronous version for use in Airflow tasks."""
        pairs = [(query, f"{r.name}. {r.description}") for r in candidates]
        scores: list[float] = self._model.predict(pairs)

        reranked = [
            RerankedResult(result=c, rerank_score=float(s), original_rank=i)
            for i, (c, s) in enumerate(zip(candidates, scores))
        ]
        reranked.sort(key=lambda r: r.rerank_score, reverse=True)
        return reranked[:top_k] if top_k else reranked
