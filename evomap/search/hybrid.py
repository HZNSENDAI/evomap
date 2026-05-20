"""
Hybrid search: BM25 sparse retrieval + dense vector retrieval, fused via RRF.
Post-fusion: K-hop graph expansion to surface structurally related entities.

RRF formula: score(d) = Σ 1 / (k + rank_i(d))  where k=60 is standard.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, ScoredPoint

from ..core.graph import GraphEngine
from ..core.schema import SearchResult, Entity, EntityType

logger = logging.getLogger(__name__)

RRF_K = 60
COLLECTION_NAME = "evomap_entities"


@dataclass
class SearchConfig:
    top_k: int = 10
    rrf_k: int = RRF_K
    dense_weight: float = 0.6
    sparse_weight: float = 0.4
    graph_hops: int = 1
    min_graph_confidence: float = 0.6
    entity_type_filter: EntityType | None = None
    include_inferred: bool = True


@dataclass
class RankedResult:
    entity_id: str
    name: str
    description: str
    entity_type: str
    importance: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    graph_hop: int = 0
    rrf_score: float = 0.0
    source_scores: dict[str, float] = field(default_factory=dict)


class HybridSearchEngine:
    """
    Three-phase retrieval:
    1. Dense: Qdrant HNSW cosine search with query embedding
    2. Sparse: BM25 via Neo4j full-text index (avoid separate Elasticsearch dep)
    3. Graph: K-hop expansion from top fused hits
    Final output: RRF-fused + reranked top_k results
    """

    def __init__(
        self,
        qdrant: AsyncQdrantClient,
        graph: GraphEngine,
        embed_fn: Any,  # callable: str -> list[float]
    ) -> None:
        self._qdrant = qdrant
        self._graph = graph
        self._embed = embed_fn

    async def search(
        self,
        query: str,
        config: SearchConfig | None = None,
    ) -> list[RankedResult]:
        cfg = config or SearchConfig()

        # Phase 1 & 2 run concurrently
        query_emb = await asyncio.to_thread(self._embed, query)
        dense_task = asyncio.create_task(self._dense_search(query_emb, cfg))
        sparse_task = asyncio.create_task(self._sparse_search(query, cfg))

        dense_hits, sparse_hits = await asyncio.gather(dense_task, sparse_task)

        # Phase 3: RRF fusion
        fused = self._rrf_fuse(dense_hits, sparse_hits, cfg)

        # Phase 4: Graph expansion on top hits
        if cfg.graph_hops > 0 and fused:
            seed_ids = [r.entity_id for r in fused[:5]]
            graph_neighbors = await self._graph.k_hop_neighbors(
                seed_ids, k=cfg.graph_hops, min_confidence=cfg.min_graph_confidence
            )
            fused = self._merge_graph_results(fused, graph_neighbors)

        return sorted(fused, key=lambda r: r.rrf_score, reverse=True)[: cfg.top_k]

    async def _dense_search(
        self, query_emb: list[float], cfg: SearchConfig
    ) -> list[ScoredPoint]:
        filters = None
        if cfg.entity_type_filter:
            filters = Filter(
                must=[FieldCondition(key="entity_type", match=MatchValue(value=cfg.entity_type_filter.value))]
            )
        # qdrant-client ≥1.10 uses query_points(); older versions use search()
        try:
            qr = await self._qdrant.query_points(
                collection_name=COLLECTION_NAME,
                query=query_emb,
                limit=cfg.top_k * 2,
                query_filter=filters,
                with_payload=True,
            )
            results = qr.points
        except AttributeError:
            results = await self._qdrant.search(
                collection_name=COLLECTION_NAME,
                query_vector=query_emb,
                limit=cfg.top_k * 2,
                query_filter=filters,
                with_payload=True,
            )
        return results

    async def _sparse_search(self, query: str, cfg: SearchConfig) -> list[dict]:
        """BM25 via Neo4j full-text index — returns dicts with id, name, score."""
        limit = cfg.top_k * 2
        results = await self._graph.find_by_name(query, limit=limit)
        return results

    def _rrf_fuse(
        self,
        dense: list[ScoredPoint],
        sparse: list[dict],
        cfg: SearchConfig,
    ) -> list[RankedResult]:
        """Reciprocal rank fusion over dense + sparse result lists."""
        scores: dict[str, RankedResult] = {}

        for rank, hit in enumerate(dense, start=1):
            eid = hit.payload.get("entity_id", str(hit.id))
            rrf = cfg.dense_weight / (cfg.rrf_k + rank)
            if eid not in scores:
                scores[eid] = RankedResult(
                    entity_id=eid,
                    name=hit.payload.get("name", ""),
                    description=hit.payload.get("description", ""),
                    entity_type=hit.payload.get("entity_type", ""),
                    importance=hit.payload.get("importance", 0.5),
                )
            scores[eid].dense_rank = rank
            scores[eid].rrf_score += rrf
            scores[eid].source_scores["dense"] = float(hit.score)

        for rank, hit in enumerate(sparse, start=1):
            eid = hit["id"]
            rrf = cfg.sparse_weight / (cfg.rrf_k + rank)
            if eid not in scores:
                scores[eid] = RankedResult(
                    entity_id=eid,
                    name=hit["name"],
                    description=hit.get("description", ""),
                    entity_type=hit.get("entity_type", ""),
                    importance=hit.get("importance", 0.5),
                )
            scores[eid].sparse_rank = rank
            scores[eid].rrf_score += rrf
            scores[eid].source_scores["sparse"] = float(hit.get("score", 0))

        return list(scores.values())

    def _merge_graph_results(
        self, fused: list[RankedResult], graph_neighbors: list[dict]
    ) -> list[RankedResult]:
        """Append graph-expanded neighbors with penalty for hop distance."""
        existing_ids = {r.entity_id for r in fused}
        for neighbor in graph_neighbors:
            eid = neighbor["id"]
            if eid in existing_ids:
                continue
            hop = neighbor.get("hop", 1)
            penalty = 0.5 ** hop  # exponential decay per hop
            fused.append(
                RankedResult(
                    entity_id=eid,
                    name=neighbor["name"],
                    description=neighbor.get("description", ""),
                    entity_type=neighbor.get("entity_type", ""),
                    importance=neighbor.get("importance", 0.5),
                    graph_hop=hop,
                    rrf_score=penalty * 0.1,  # lower than direct hits
                )
            )
        return fused
