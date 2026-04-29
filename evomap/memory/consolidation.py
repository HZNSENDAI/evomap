"""
Memory consolidation engine.

Implements a three-tier hierarchy:
  Working memory  → recent entities accessed in the current agent session (in-context)
  Semantic memory → the evomap knowledge graph (Neo4j + Qdrant)
  Episodic memory → raw conversation/document store (PostgreSQL chunks)

Consolidation moves important working-memory items into semantic memory,
and runs importance-weighted pruning of low-value semantic nodes.
"""

from __future__ import annotations

import logging
from collections import deque
from datetime import datetime, timedelta
from uuid import UUID

from ..core.graph import GraphEngine
from ..core.schema import Entity

logger = logging.getLogger(__name__)

WORKING_MEMORY_CAPACITY = 20    # max entities held in working memory
CONSOLIDATION_THRESHOLD = 0.6   # importance score above which to push to semantic memory
PRUNE_IMPORTANCE_FLOOR = 0.08   # semantic nodes below this are candidates for archival


class WorkingMemory:
    """
    Sliding window of recently accessed entities for an agent session.
    Acts as a fast in-process cache — no DB calls needed for hot entities.
    """

    def __init__(self, capacity: int = WORKING_MEMORY_CAPACITY) -> None:
        self._capacity = capacity
        self._window: deque[Entity] = deque(maxlen=capacity)
        self._access_counts: dict[str, int] = {}

    def add(self, entity: Entity) -> None:
        self._window.append(entity)
        key = str(entity.id)
        self._access_counts[key] = self._access_counts.get(key, 0) + 1

    def get_all(self) -> list[Entity]:
        return list(self._window)

    def get_hot(self, min_accesses: int = 2) -> list[Entity]:
        """Return entities accessed more than once — likely important for current task."""
        seen_ids: set[str] = set()
        result = []
        for e in self._window:
            eid = str(e.id)
            if self._access_counts.get(eid, 0) >= min_accesses and eid not in seen_ids:
                result.append(e)
                seen_ids.add(eid)
        return result

    def clear(self) -> None:
        self._window.clear()
        self._access_counts.clear()

    def __len__(self) -> int:
        return len(self._window)

    def __contains__(self, entity_id: UUID) -> bool:
        return any(str(e.id) == str(entity_id) for e in self._window)


class MemoryConsolidator:
    """
    Runs at session end (or on a schedule) to:
    1. Push high-importance working-memory entities to semantic memory (graph)
    2. Reinforce frequently accessed entities (bump importance score)
    3. Flag low-importance semantic nodes for archival
    """

    def __init__(self, graph: GraphEngine) -> None:
        self._graph = graph

    async def consolidate_session(
        self, working_memory: WorkingMemory, session_id: str
    ) -> dict:
        """
        Consolidate a completed session's working memory into the graph.
        Returns a summary of what was consolidated.
        """
        hot_entities = working_memory.get_hot(min_accesses=2)
        pushed = 0
        reinforced = 0

        for entity in hot_entities:
            # Reinforce importance in graph for frequently accessed entities
            if entity.importance >= CONSOLIDATION_THRESHOLD:
                await self._graph.reinforce_entity(entity.id, boost=0.08)
                reinforced += 1

            # Re-upsert with updated importance from this session
            new_importance = min(1.0, entity.importance + 0.05)
            updated = entity.model_copy(update={"importance": new_importance})
            await self._graph.upsert_entity(updated)
            pushed += 1

        logger.info(
            "Session %s consolidated: %d entities pushed, %d reinforced",
            session_id, pushed, reinforced,
        )
        return {
            "session_id": session_id,
            "working_memory_size": len(working_memory),
            "entities_pushed": pushed,
            "entities_reinforced": reinforced,
        }

    async def prune_candidates(self, limit: int = 100) -> list[str]:
        """
        Return entity IDs that are candidates for archival (very low importance,
        not accessed recently). Does NOT delete — caller decides.
        """
        async with self._graph.session() as s:
            result = await s.run(
                """
                MATCH (e:Entity)
                WHERE e.valid_to IS NULL
                  AND e.importance < $floor
                  AND (e.last_accessed IS NULL
                       OR datetime(e.last_accessed) < datetime() - duration('P30D'))
                RETURN e.id AS id, e.name AS name, e.importance AS importance
                ORDER BY e.importance ASC
                LIMIT $limit
                """,
                floor=PRUNE_IMPORTANCE_FLOOR,
                limit=limit,
            )
            candidates = [dict(r) async for r in result]

        logger.info("Found %d prune candidates", len(candidates))
        return [c["id"] for c in candidates]
