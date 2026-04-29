"""Unit tests for relationship extraction (co-occurrence pass only)."""

import pytest
from uuid import uuid4

from evomap.core.schema import Entity, EntityType, RelationType
from evomap.extraction.relations import RelationExtractor, _deduplicate_relations
from evomap.core.schema import Relationship
from unittest.mock import AsyncMock


def make_entity(name: str, canonical: str) -> Entity:
    return Entity(
        name=name,
        canonical_name=canonical,
        entity_type=EntityType.METHOD,
        source_ids=["src"],
    )


@pytest.fixture
def extractor():
    mock_llm = AsyncMock()
    # Make LLM return empty list (testing co-occurrence pass only)
    mock_llm.messages.create.return_value = AsyncMock(
        content=[AsyncMock(text="[]")]
    )
    return RelationExtractor(llm=mock_llm)


def test_cooccurrence_finds_entities_in_same_sentence(extractor):
    e1 = make_entity("BERT", "bert")
    e2 = make_entity("Transformers", "transformers")
    text = "BERT uses Transformers architecture for language understanding."

    relations = extractor._cooccurrence_relations(text, [e1, e2], source_id="test")
    assert len(relations) >= 1
    types = {r.relation_type for r in relations}
    assert RelationType.RELATED_TO in types


def test_no_relations_single_entity(extractor):
    e1 = make_entity("BERT", "bert")
    text = "BERT is a language model."
    relations = extractor._cooccurrence_relations(text, [e1], source_id="test")
    assert relations == []


def test_deduplicate_keeps_highest_confidence():
    e1_id, e2_id = uuid4(), uuid4()
    r1 = Relationship(source_id=e1_id, target_id=e2_id,
                      relation_type=RelationType.USES, confidence=0.6)
    r2 = Relationship(source_id=e1_id, target_id=e2_id,
                      relation_type=RelationType.USES, confidence=0.9)
    result = _deduplicate_relations([r1, r2])
    assert len(result) == 1
    assert result[0].confidence == 0.9
