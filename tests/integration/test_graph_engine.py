"""
Integration tests for GraphEngine — requires a running Neo4j instance.
Uses environment variables: NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD.
"""

import os
import pytest
from uuid import uuid4

from evomap.core.graph import GraphEngine
from evomap.core.schema import Entity, EntityType, Relationship, RelationType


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


@pytest.mark.asyncio
async def test_upsert_and_find_entity(graph):
    entity = Entity(
        name="GraphRAG",
        canonical_name=f"graphrag_test_{uuid4().hex[:6]}",
        entity_type=EntityType.METHOD,
        description="Graph-based retrieval augmented generation",
        confidence=0.9,
        importance=0.7,
        source_ids=["test_source"],
    )
    node_id = await graph.upsert_entity(entity)
    assert node_id is not None

    results = await graph.find_by_name("GraphRAG", limit=5)
    names = [r["name"] for r in results]
    assert any("GraphRAG" in n for n in names)


@pytest.mark.asyncio
async def test_upsert_idempotent(graph):
    """Upserting the same entity twice should not raise and should merge."""
    canonical = f"idempotent_test_{uuid4().hex[:6]}"
    entity = Entity(
        name="IdempotentTest",
        canonical_name=canonical,
        entity_type=EntityType.CONCEPT,
        source_ids=["src_a"],
    )
    await graph.upsert_entity(entity)

    entity2 = entity.model_copy(update={"source_ids": ["src_b"]})
    await graph.upsert_entity(entity2)

    results = await graph.find_by_name("IdempotentTest", limit=5)
    assert len(results) >= 1


@pytest.mark.asyncio
async def test_k_hop_neighbors_returns_results(graph):
    """Create two connected entities and verify K-hop traversal finds the neighbor."""
    e1 = Entity(
        name="HopSrc",
        canonical_name=f"hop_src_{uuid4().hex[:6]}",
        entity_type=EntityType.CONCEPT,
        source_ids=["test"],
    )
    e2 = Entity(
        name="HopTgt",
        canonical_name=f"hop_tgt_{uuid4().hex[:6]}",
        entity_type=EntityType.CONCEPT,
        source_ids=["test"],
    )
    await graph.upsert_entity(e1)
    await graph.upsert_entity(e2)

    rel = Relationship(
        source_id=e1.id,
        target_id=e2.id,
        relation_type=RelationType.RELATED_TO,
        confidence=0.8,
    )
    await graph.upsert_relation(rel)

    neighbors = await graph.k_hop_neighbors([str(e1.id)], k=1)
    neighbor_ids = [n["id"] for n in neighbors]
    assert str(e2.id) in neighbor_ids


@pytest.mark.asyncio
async def test_graph_stats_returns_counts(graph):
    stats = await graph.graph_stats()
    assert "active_entities" in stats
    assert "total_relations" in stats
    assert stats["active_entities"] >= 0
