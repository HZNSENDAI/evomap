"""
Shared pytest fixtures for evomap test suite.

Unit tests use mocks — no infrastructure required.
Integration tests require NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, QDRANT_URL env vars.
"""

import os
import pytest
import numpy as np
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from evomap.core.schema import Entity, EntityType, Relationship, RelationType


# ── Helpers ─────────────────────────────────────────────────────────────────

def make_entity(
    name: str,
    entity_type: EntityType = EntityType.CONCEPT,
    confidence: float = 0.8,
    importance: float = 0.5,
) -> Entity:
    return Entity(
        name=name,
        canonical_name=name.lower().replace(" ", "_"),
        entity_type=entity_type,
        confidence=confidence,
        importance=importance,
        source_ids=["test_source"],
    )


def make_relation(src: Entity, tgt: Entity, rel_type: RelationType = RelationType.RELATED_TO) -> Relationship:
    return Relationship(
        source_id=src.id,
        target_id=tgt.id,
        relation_type=rel_type,
        confidence=0.75,
        evidence="test evidence",
    )


# ── Mock fixtures ────────────────────────────────────────────────────────────

@pytest.fixture
def mock_graph():
    """Mock GraphEngine — returns empty results, no Neo4j needed."""
    graph = AsyncMock()
    graph.upsert_entity.return_value = "mock_node_id"
    graph.upsert_relation.return_value = None
    graph.find_by_name.return_value = []
    graph.k_hop_neighbors.return_value = []
    graph.graph_stats.return_value = {"active_entities": 0, "total_relations": 0}
    graph.reinforce_entity.return_value = None
    return graph


@pytest.fixture
def mock_qdrant():
    """Mock AsyncQdrantClient — returns empty search results."""
    qdrant = AsyncMock()
    qdrant.search.return_value = []
    qdrant.upsert.return_value = None
    return qdrant


@pytest.fixture
def mock_llm():
    """Mock AsyncAnthropic — returns empty JSON arrays for extraction."""
    llm = AsyncMock()
    response = AsyncMock()
    response.content = [AsyncMock(text="[]")]
    llm.messages.create.return_value = response
    return llm


@pytest.fixture
def deterministic_embed_fn():
    """Reproducible 128-dim unit-norm embedding — seeded by text hash."""
    def _embed(text: str) -> list[float]:
        rng = np.random.default_rng(hash(text) % (2**32))
        v = rng.random(128).astype(float)
        v /= np.linalg.norm(v)
        return v.tolist()
    return _embed


# ── Sample data fixtures ─────────────────────────────────────────────────────

@pytest.fixture
def sample_entities() -> list[Entity]:
    return [
        make_entity("GraphRAG", EntityType.METHOD, confidence=0.95),
        make_entity("Knowledge Graph", EntityType.CONCEPT, confidence=0.90),
        make_entity("BERT", EntityType.METHOD, confidence=0.88),
        make_entity("Qdrant", EntityType.TOOL, confidence=0.85),
        make_entity("ArXiv", EntityType.DATASET, confidence=0.80),
    ]


@pytest.fixture
def sample_text() -> str:
    return (
        "GraphRAG extends standard RAG by incorporating a knowledge graph. "
        "Unlike BERT, which operates on token sequences, GraphRAG uses graph "
        "traversal to find multi-hop connections between entities. "
        "The method was evaluated on several datasets including ArXiv abstracts."
    )


# ── Integration markers ───────────────────────────────────────────────────────

def pytest_configure(config):
    config.addinivalue_line(
        "markers", "integration: mark test as requiring live Neo4j + Qdrant"
    )


def pytest_collection_modifyitems(config, items):
    """Skip integration tests unless infrastructure env vars are set."""
    if not os.environ.get("NEO4J_URI"):
        skip_integration = pytest.mark.skip(reason="NEO4J_URI not set — skipping integration tests")
        for item in items:
            if "integration" in str(item.fspath):
                item.add_marker(skip_integration)
