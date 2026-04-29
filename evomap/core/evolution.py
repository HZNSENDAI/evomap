"""
Temporal evolution tracking for knowledge graph entities.

Tracks how entity importance and relationship confidence change over time:
- Importance decay: entities not referenced recently lose importance
- Relationship strengthening: co-occurrence re-inforces confidence
- Drift detection: flags entities whose description has shifted significantly
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta
from uuid import UUID

from .graph import GraphEngine
from .schema import Entity

logger = logging.getLogger(__name__)

HALF_LIFE_DAYS = 30       # importance halves every 30 days without reference
MIN_IMPORTANCE = 0.05     # floor to avoid complete disappearance
DRIFT_THRESHOLD = 0.3     # cosine distance above which to flag drift


class EvolutionTracker:
    """
    Scheduled job (run weekly) that applies importance decay and detects drift.
    Does NOT delete; only adjusts importance scores and sets drift_flagged=True.
    """

    def __init__(self, graph: GraphEngine) -> None:
        self._graph = graph

    async def apply_decay(self, reference_date: datetime | None = None) -> int:
        """
        Decay importance of all active entities that haven't been referenced recently.
        Returns count of updated entities.
        """
        now = reference_date or datetime.utcnow()
        decay_lambda = math.log(2) / HALF_LIFE_DAYS

        async with self._graph.session() as s:
            result = await s.run(
                """
                MATCH (e:Entity)
                WHERE e.valid_to IS NULL
                WITH e,
                     duration.inDays(
                         datetime(e.valid_from), datetime($now)
                     ).days AS age_days
                WHERE age_days > 7
                SET e.importance = max(
                    $min_importance,
                    e.importance * exp(-$decay_lambda * age_days)
                )
                RETURN count(e) AS updated
                """,
                now=now.isoformat(),
                min_importance=MIN_IMPORTANCE,
                decay_lambda=decay_lambda,
            )
            record = await result.single()
            count = record["updated"] if record else 0
            logger.info("Applied importance decay to %d entities", count)
            return count

    async def reinforce_entity(self, entity_id: UUID, boost: float = 0.1) -> None:
        """
        Called when an entity is retrieved or cited — reinforces its importance.
        Prevents active entities from decaying into irrelevance.
        """
        async with self._graph.session() as s:
            await s.run(
                """
                MATCH (e:Entity {id: $id})
                SET e.importance = min(1.0, e.importance + $boost),
                    e.last_accessed = $now
                """,
                id=str(entity_id),
                boost=boost,
                now=datetime.utcnow().isoformat(),
            )

    async def detect_drift(self, embedder) -> list[str]:
        """
        Compare current entity description embedding against stored embedding.
        Returns list of entity IDs flagged for human/agent review.
        """
        flagged = []
        async with self._graph.session() as s:
            result = await s.run(
                """
                MATCH (e:Entity)
                WHERE e.valid_to IS NULL AND e.embedding IS NOT NULL
                RETURN e.id AS id, e.description AS description, e.embedding AS embedding
                LIMIT 1000
                """
            )
            async for record in result:
                stored_emb = record["embedding"]
                current_emb = await embedder(record["description"])
                dist = _cosine_distance(stored_emb, current_emb)
                if dist > DRIFT_THRESHOLD:
                    flagged.append(record["id"])

        if flagged:
            async with self._graph.session() as s:
                await s.run(
                    "MATCH (e:Entity) WHERE e.id IN $ids SET e.drift_flagged = true",
                    ids=flagged,
                )
            logger.warning("Flagged %d entities for drift review", len(flagged))

        return flagged


def _cosine_distance(a: list[float], b: list[float]) -> float:
    import math
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x ** 2 for x in a))
    norm_b = math.sqrt(sum(x ** 2 for x in b))
    if norm_a == 0 or norm_b == 0:
        return 1.0
    return 1.0 - dot / (norm_a * norm_b)
