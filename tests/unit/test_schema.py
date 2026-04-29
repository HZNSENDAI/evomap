"""Unit tests for core schema validation."""

import pytest
from evomap.core.schema import Entity, EntityType, Relationship, RelationType
from uuid import uuid4


def test_entity_canonical_name_required():
    e = Entity(
        name="GraphRAG",
        canonical_name="graphrag",
        entity_type=EntityType.METHOD,
    )
    assert e.canonical_name == "graphrag"
    assert e.confidence == 1.0
    assert e.valid_to is None


def test_entity_confidence_bounds():
    with pytest.raises(Exception):
        Entity(
            name="test",
            canonical_name="test",
            entity_type=EntityType.CONCEPT,
            confidence=1.5,
        )


def test_relationship_defaults():
    src, tgt = uuid4(), uuid4()
    r = Relationship(
        source_id=src,
        target_id=tgt,
        relation_type=RelationType.USES,
    )
    assert r.confidence == 1.0
    assert r.valid_to is None
    assert r.evidence == ""


def test_entity_type_inferred():
    e = Entity(
        name="Inferred link: GraphRAG → RAPTOR",
        canonical_name="inferred_graphrag_raptor",
        entity_type=EntityType.INFERRED,
        confidence=0.72,
    )
    assert e.entity_type == EntityType.INFERRED
    assert e.importance == 0.5
