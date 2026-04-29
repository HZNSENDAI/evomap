"""
Integration tests for HybridSearchEngine — requires Neo4j + Qdrant.
"""

import os
import pytest
from unittest.mock import AsyncMock, MagicMock

from evomap.core.graph import GraphEngine
from evomap.core.schema import Entity, EntityType
from evomap.search.hybrid import HybridSearchEngine, SearchConfig


@pytest.fixture(scope="module")
async def graph():
    g = GraphEngine(
        uri=os.environ["NEO4J_URI"],
        user=os.environ["NEO4J_USER"],
        password=os.environ["NEO4J_PASSWORD"],
    )
    await g.init_schema()
    yield g
    await g.close()


@pytest.fixture
def mock_embed_fn():
    """Return a deterministic 128-dim embedding for any input."""
    import numpy as np
    rng = np.random.default_rng(42)

    def _embed(text: str) -> list[float]:
        v = rng.random(128).astype(float)
        v /= np.linalg.norm(v)
        return v.tolist()

    return _embed


@pytest.fixture
def mock_qdrant():
    """Mock Qdrant that returns empty results — tests the sparse/graph path."""
    qdrant = AsyncMock()
    qdrant.search.return_value = []
    return qdrant


@pytest.mark.asyncio
async def test_search_returns_list(graph, mock_qdrant, mock_embed_fn):
    engine = HybridSearchEngine(qdrant=mock_qdrant, graph=graph, embed_fn=mock_embed_fn)
    results = await engine.search("knowledge graph retrieval", SearchConfig(top_k=5, graph_hops=0))
    assert isinstance(results, list)
    assert len(results) <= 5


@pytest.mark.asyncio
async def test_rrf_fusion_combines_results(mock_embed_fn):
    """Test RRF fusion logic directly without DB."""
    from evomap.search.hybrid import HybridSearchEngine, SearchConfig, RankedResult
    from unittest.mock import AsyncMock

    qdrant = AsyncMock()
    qdrant.search.return_value = []
    graph = AsyncMock()
    graph.find_by_name.return_value = [
        {"id": "abc", "name": "GraphRAG", "entity_type": "METHOD",
         "description": "Graph-based RAG", "importance": 0.8, "score": 1.5}
    ]
    graph.k_hop_neighbors.return_value = []

    engine = HybridSearchEngine(qdrant=qdrant, graph=graph, embed_fn=mock_embed_fn)
    results = await engine.search("GraphRAG", SearchConfig(top_k=5, graph_hops=0))
    assert any(r.name == "GraphRAG" for r in results)
