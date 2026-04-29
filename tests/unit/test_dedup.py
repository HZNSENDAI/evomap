"""Unit tests for entity deduplication logic."""

import pytest
from uuid import uuid4

from evomap.extraction.dedup import EntityDeduplicator, _normalized_edit_sim, _cosine_sim
from evomap.core.schema import Entity, EntityType


def make_entity(name: str, canonical: str, confidence: float = 0.8) -> Entity:
    return Entity(
        name=name,
        canonical_name=canonical,
        entity_type=EntityType.METHOD,
        confidence=confidence,
        source_ids=["src_test"],
    )


def test_no_duplicates_unchanged():
    dedup = EntityDeduplicator()
    entities = [
        make_entity("BERT", "bert"),
        make_entity("GPT-4", "gpt_4"),
        make_entity("LLaMA", "llama"),
    ]
    result = dedup.deduplicate(entities)
    assert len(result) == 3


def test_exact_duplicate_merged():
    dedup = EntityDeduplicator()
    e1 = make_entity("GraphRAG", "graphrag", confidence=0.9)
    e2 = make_entity("GraphRAG", "graphrag", confidence=0.7)
    result = dedup.deduplicate([e1, e2])
    assert len(result) == 1
    # Winner should be e1 (higher confidence)
    assert result[0].confidence == 0.9


def test_different_entity_types_not_merged():
    dedup = EntityDeduplicator()
    e1 = Entity(name="BERT", canonical_name="bert", entity_type=EntityType.METHOD, source_ids=["s"])
    e2 = Entity(name="BERT", canonical_name="bert", entity_type=EntityType.TOOL, source_ids=["s"])
    result = dedup.deduplicate([e1, e2])
    assert len(result) == 2


def test_source_ids_merged_on_dedup():
    dedup = EntityDeduplicator()
    e1 = make_entity("RAG", "rag")
    e1 = e1.model_copy(update={"source_ids": ["paper_a"], "canonical_name": "rag"})
    e2 = make_entity("RAG", "rag")
    e2 = e2.model_copy(update={"source_ids": ["paper_b"], "canonical_name": "rag"})
    result = dedup.deduplicate([e1, e2])
    assert len(result) == 1
    assert set(result[0].source_ids) == {"paper_a", "paper_b"}


def test_edit_similarity():
    assert _normalized_edit_sim("graphrag", "graphrag") == 1.0
    assert _normalized_edit_sim("graphrag", "graph_rag") > 0.8
    assert _normalized_edit_sim("bert", "gpt4") < 0.5


def test_cosine_sim_identical():
    v = [1.0, 0.0, 0.0]
    assert abs(_cosine_sim(v, v) - 1.0) < 1e-6


def test_cosine_sim_orthogonal():
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert abs(_cosine_sim(a, b)) < 1e-6
