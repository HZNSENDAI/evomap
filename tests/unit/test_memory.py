"""Unit tests for working memory and consolidation logic."""

import pytest
from uuid import uuid4

from evomap.memory.consolidation import WorkingMemory, WORKING_MEMORY_CAPACITY
from evomap.core.schema import Entity, EntityType


def make_entity(name: str) -> Entity:
    return Entity(
        name=name,
        canonical_name=name.lower().replace(" ", "_"),
        entity_type=EntityType.CONCEPT,
        source_ids=["test"],
    )


def test_working_memory_capacity():
    wm = WorkingMemory(capacity=5)
    for i in range(10):
        wm.add(make_entity(f"Entity {i}"))
    assert len(wm) == 5  # bounded by maxlen


def test_hot_entities_require_multiple_accesses():
    wm = WorkingMemory()
    e1 = make_entity("Frequent")
    e2 = make_entity("Rare")
    wm.add(e1)
    wm.add(e1)  # accessed twice
    wm.add(e2)  # accessed once

    hot = wm.get_hot(min_accesses=2)
    hot_names = [e.name for e in hot]
    assert "Frequent" in hot_names
    assert "Rare" not in hot_names


def test_working_memory_contains():
    wm = WorkingMemory()
    e = make_entity("Test")
    wm.add(e)
    assert e.id in wm


def test_working_memory_clear():
    wm = WorkingMemory()
    wm.add(make_entity("A"))
    wm.add(make_entity("B"))
    wm.clear()
    assert len(wm) == 0
    assert wm.get_hot() == []
