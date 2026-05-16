"""
Relationship extraction between entities found in a document chunk.

Two passes:
  1. Co-occurrence heuristic — entities in the same sentence get a weak RELATED_TO edge
  2. LLM structured extraction — for chunks with high entity density

Accepts any LLMProvider: local Ollama for cost efficiency, or cloud model for quality.
"""

from __future__ import annotations

import json
import logging
import re

from ..core.schema import Entity, Relationship, RelationType, SourceType
from ..llm.providers import LLMProvider

logger = logging.getLogger(__name__)

RELATION_PROMPT = """\
Given the following text and a list of entities, extract meaningful relationships.

Text:
<text>
{text}
</text>

Entities present: {entities}

For each relationship found, return a JSON object with:
- "source": entity name (must be in the entities list)
- "target": entity name (must be in the entities list)
- "relation": one of CITES, DEFINES, USES, EXTENDS, CONTRADICTS, RELATED_TO, PART_OF
- "evidence": exact quote from the text supporting this (max 100 chars)
- "confidence": 0.0-1.0

Return a JSON array. Only include relationships with confidence >= 0.6. No markdown."""


class RelationExtractor:
    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    async def extract(
        self,
        text: str,
        entities: list[Entity],
        source_id: str,
    ) -> list[Relationship]:
        if len(entities) < 2:
            return []

        relations: list[Relationship] = []
        relations.extend(self._cooccurrence_relations(text, entities, source_id))

        if len(entities) >= 3 and len(text) > 200:
            relations.extend(await self._llm_relations(text, entities, source_id))

        return _deduplicate_relations(relations)

    def _cooccurrence_relations(
        self, text: str, entities: list[Entity], source_id: str
    ) -> list[Relationship]:
        """Entities co-occurring in the same sentence get a weak RELATED_TO edge."""
        sentences = re.split(r"(?<=[.!?])\s+", text)
        relations = []

        for sentence in sentences:
            sent_lower = sentence.lower()
            present = [
                e for e in entities
                if e.canonical_name in sent_lower or e.name.lower() in sent_lower
            ]
            if len(present) < 2:
                continue
            for i in range(len(present)):
                for j in range(i + 1, len(present)):
                    a, b = present[i], present[j]
                    relations.append(
                        Relationship(
                            source_id=a.id,
                            target_id=b.id,
                            relation_type=RelationType.RELATED_TO,
                            confidence=0.55,
                            source_type=SourceType.PAPER,
                            evidence=sentence[:100],
                        )
                    )

        return relations

    async def _llm_relations(
        self, text: str, entities: list[Entity], source_id: str
    ) -> list[Relationship]:
        entity_names = [e.name for e in entities]
        entity_map = {e.name.lower(): e for e in entities}

        try:
            raw = await self._llm.complete(
                messages=[{
                    "role": "user",
                    "content": RELATION_PROMPT.format(
                        text=text[:2000],
                        entities=", ".join(entity_names),
                    ),
                }],
                max_tokens=1024,
            )
            data: list[dict] = json.loads(raw)
        except Exception as e:
            logger.warning(
                "LLM relation extraction failed (model=%s): %s",
                self._llm.model_name, e,
            )
            return []

        relations = []
        for item in data:
            src = entity_map.get(item.get("source", "").lower())
            tgt = entity_map.get(item.get("target", "").lower())
            if not src or not tgt or src.id == tgt.id:
                continue
            try:
                rel_type = RelationType(item.get("relation", "RELATED_TO"))
            except ValueError:
                rel_type = RelationType.RELATED_TO

            relations.append(
                Relationship(
                    source_id=src.id,
                    target_id=tgt.id,
                    relation_type=rel_type,
                    confidence=float(item.get("confidence", 0.7)),
                    source_type=SourceType.PAPER,
                    evidence=item.get("evidence", "")[:100],
                )
            )

        return relations


def _deduplicate_relations(relations: list[Relationship]) -> list[Relationship]:
    """Keep highest-confidence relation for each (source, target, type) triple."""
    best: dict[tuple, Relationship] = {}
    for r in relations:
        key = (str(r.source_id), str(r.target_id), r.relation_type)
        if key not in best or r.confidence > best[key].confidence:
            best[key] = r
    return list(best.values())
