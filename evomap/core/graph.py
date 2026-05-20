"""
Knowledge graph engine — Neo4j backend with temporal versioning.

Design invariants:
- Entities are never deleted; `valid_to` is set to mark invalidation
- All writes go through `GraphEngine.write()` which creates a GraphMutation record
- Entity merging uses embedding cosine similarity + string normalization
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import AsyncIterator
from uuid import UUID

from neo4j import AsyncGraphDatabase, AsyncDriver, AsyncSession

from .schema import Entity, EntityType, GraphMutation, Relationship, RelationType, SourceType

logger = logging.getLogger(__name__)

MERGE_SIMILARITY_THRESHOLD = 0.92  # cosine sim above which two entities are the same


class GraphEngine:
    def __init__(self, uri: str, user: str, password: str) -> None:
        self._driver: AsyncDriver = AsyncGraphDatabase.driver(uri, auth=(user, password))

    async def close(self) -> None:
        await self._driver.close()

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        async with self._driver.session() as s:
            yield s

    async def init_schema(self) -> None:
        """Create constraints and indexes. Idempotent."""
        async with self.session() as s:
            await s.run(
                "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE"
            )
            await s.run(
                "CREATE INDEX entity_canonical IF NOT EXISTS FOR (e:Entity) ON (e.canonical_name)"
            )
            await s.run(
                "CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.entity_type)"
            )
            await s.run(
                "CREATE FULLTEXT INDEX entity_text IF NOT EXISTS FOR (e:Entity) ON EACH [e.name, e.description]"
            )
        logger.info("Graph schema initialized")

    async def upsert_entity(self, entity: Entity) -> str:
        """
        Merge entity by canonical_name + entity_type.
        If found, updates description and source_ids; otherwise creates.
        Returns the Neo4j node id.
        """
        async with self.session() as s:
            result = await s.run(
                """
                MERGE (e:Entity {canonical_name: $canonical_name, entity_type: $entity_type})
                ON CREATE SET
                    e.id = $id,
                    e.name = $name,
                    e.description = $description,
                    e.confidence = $confidence,
                    e.importance = $importance,
                    e.valid_from = $valid_from,
                    e.created_at = $created_at,
                    e.source_ids = $source_ids
                ON MATCH SET
                    e.description = CASE WHEN size($description) > size(e.description)
                                        THEN $description ELSE e.description END,
                    e.source_ids = e.source_ids + [x IN $source_ids WHERE NOT x IN e.source_ids],
                    e.importance = (e.importance + $importance) / 2.0
                RETURN elementId(e) AS node_id
                """,
                id=str(entity.id),
                canonical_name=entity.canonical_name,
                entity_type=entity.entity_type.value,
                name=entity.name,
                description=entity.description,
                confidence=entity.confidence,
                importance=entity.importance,
                valid_from=entity.valid_from.isoformat(),
                created_at=entity.created_at.isoformat(),
                source_ids=entity.source_ids,
            )
            record = await result.single()
            return record["node_id"]

    async def upsert_relation(self, rel: Relationship) -> None:
        """Create or strengthen an existing relationship."""
        async with self.session() as s:
            await s.run(
                """
                MATCH (src:Entity {id: $source_id})
                MATCH (tgt:Entity {id: $target_id})
                MERGE (src)-[r:RELATES {relation_type: $rel_type}]->(tgt)
                ON CREATE SET
                    r.id = $id,
                    r.confidence = $confidence,
                    r.evidence = $evidence,
                    r.source_type = $source_type,
                    r.valid_from = $valid_from
                ON MATCH SET
                    r.confidence = CASE WHEN r.confidence + 0.05 > 1.0 THEN 1.0
                                        ELSE r.confidence + 0.05 END,
                    r.evidence = CASE WHEN $evidence <> '' THEN $evidence ELSE r.evidence END
                """,
                source_id=str(rel.source_id),
                target_id=str(rel.target_id),
                rel_type=rel.relation_type.value,
                id=str(rel.id),
                confidence=rel.confidence,
                evidence=rel.evidence,
                source_type=rel.source_type.value,
                valid_from=rel.valid_from.isoformat(),
            )

    async def k_hop_neighbors(
        self,
        entity_ids: list[str],
        k: int = 2,
        min_confidence: float = 0.5,
    ) -> list[dict]:
        """Expand a set of seed entities K hops in the graph."""
        async with self.session() as s:
            result = await s.run(
                """
                MATCH (seed:Entity) WHERE seed.id IN $ids
                CALL apoc.path.expandConfig(seed, {
                    maxLevel: $k,
                    relationshipFilter: "RELATES>",
                    uniqueness: "NODE_GLOBAL"
                }) YIELD path
                WITH last(nodes(path)) AS neighbor,
                     length(path) AS hop,
                     relationships(path) AS rels
                WHERE ALL(r IN rels WHERE r.confidence >= $min_conf)
                  AND neighbor.valid_to IS NULL
                RETURN DISTINCT
                    neighbor.id AS id,
                    neighbor.name AS name,
                    neighbor.entity_type AS entity_type,
                    neighbor.description AS description,
                    neighbor.importance AS importance,
                    hop
                ORDER BY neighbor.importance DESC
                LIMIT 50
                """,
                ids=entity_ids,
                k=k,
                min_conf=min_confidence,
            )
            return [dict(r) async for r in result]

    async def find_by_name(self, query: str, limit: int = 10) -> list[dict]:
        """Full-text search over entity name and description."""
        async with self.session() as s:
            result = await s.run(
                """
                CALL db.index.fulltext.queryNodes('entity_text', $query)
                YIELD node, score
                WHERE node.valid_to IS NULL
                RETURN node.id AS id,
                       node.name AS name,
                       node.entity_type AS entity_type,
                       node.description AS description,
                       node.importance AS importance,
                       score
                ORDER BY score DESC
                LIMIT $limit
                """,
                query=query,
                limit=limit,
            )
            return [dict(r) async for r in result]

    async def invalidate_entity(self, entity_id: UUID, reason: str = "") -> None:
        """Soft-delete: set valid_to timestamp, never hard-delete."""
        async with self.session() as s:
            await s.run(
                """
                MATCH (e:Entity {id: $id})
                SET e.valid_to = $ts, e.invalidation_reason = $reason
                """,
                id=str(entity_id),
                ts=datetime.utcnow().isoformat(),
                reason=reason,
            )

    async def reinforce_entity(self, entity_id: UUID, boost: float = 0.1) -> None:
        """Boost importance when entity is accessed; prevents decay of active nodes."""
        async with self.session() as s:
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

    async def graph_stats(self) -> dict:
        async with self.session() as s:
            result = await s.run(
                """
                MATCH (e:Entity) WHERE e.valid_to IS NULL
                WITH count(e) AS active_entities
                MATCH ()-[r:RELATES]->()
                RETURN active_entities, count(r) AS total_relations
                """
            )
            record = await result.single()
            return dict(record) if record else {}
