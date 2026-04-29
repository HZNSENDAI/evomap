"""
Two-pass entity extraction:
  Pass 1 — spaCy NER (fast, no API cost) → catches named entities, orgs, persons
  Pass 2 — LLM structured extraction (Anthropic) → catches concepts, methods, datasets

Results are deduplicated and normalized before graph insertion.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import spacy
from anthropic import AsyncAnthropic

from ..core.schema import Entity, EntityType, SourceType

logger = logging.getLogger(__name__)

SPACY_TYPE_MAP = {
    "PERSON": EntityType.PERSON,
    "ORG": EntityType.ORGANIZATION,
    "GPE": EntityType.ORGANIZATION,
    "PRODUCT": EntityType.TOOL,
    "WORK_OF_ART": EntityType.PAPER,
}

LLM_EXTRACTION_PROMPT = """\
Extract structured entities from this text. Return a JSON array of objects.

Each object must have:
- "name": exact name as it appears
- "type": one of CONCEPT, METHOD, DATASET, TOOL, PAPER, PERSON, ORGANIZATION
- "description": 1-2 sentence description based on context
- "confidence": 0.0-1.0

Text:
<text>
{text}
</text>

Return ONLY valid JSON. No markdown, no explanation."""


class EntityExtractor:
    def __init__(
        self,
        anthropic_client: AsyncAnthropic,
        spacy_model: str = "en_core_web_sm",
        llm_model: str = "claude-haiku-4-5-20251001",  # cheapest for extraction
    ) -> None:
        self._llm = anthropic_client
        self._nlp = spacy.load(spacy_model)
        self._llm_model = llm_model

    async def extract(
        self, text: str, source_id: str, use_llm: bool = True
    ) -> list[Entity]:
        """Extract entities using both passes, deduplicate, return merged list."""
        entities: dict[str, Entity] = {}

        # Pass 1: spaCy (synchronous, fast)
        for ent in self._spacy_extract(text, source_id):
            key = ent.canonical_name
            if key not in entities:
                entities[key] = ent

        # Pass 2: LLM (async, higher quality for domain concepts)
        if use_llm and len(text) > 100:
            for ent in await self._llm_extract(text, source_id):
                key = ent.canonical_name
                if key not in entities:
                    entities[key] = ent
                else:
                    # LLM description wins if longer/richer
                    existing = entities[key]
                    if len(ent.description) > len(existing.description):
                        entities[key] = ent.model_copy(
                            update={"id": existing.id, "source_ids": existing.source_ids}
                        )

        return list(entities.values())

    def _spacy_extract(self, text: str, source_id: str) -> list[Entity]:
        doc = self._nlp(text)
        results = []
        for ent in doc.ents:
            entity_type = SPACY_TYPE_MAP.get(ent.label_)
            if entity_type is None:
                continue
            results.append(
                Entity(
                    name=ent.text,
                    canonical_name=_canonicalize(ent.text),
                    entity_type=entity_type,
                    source_ids=[source_id],
                    confidence=0.8,
                )
            )
        return results

    async def _llm_extract(self, text: str, source_id: str) -> list[Entity]:
        # Truncate to avoid token limits; keep first 3000 chars
        truncated = text[:3000] if len(text) > 3000 else text
        try:
            response = await self._llm.messages.create(
                model=self._llm_model,
                max_tokens=2048,
                messages=[{
                    "role": "user",
                    "content": LLM_EXTRACTION_PROMPT.format(text=truncated),
                }],
            )
            raw = response.content[0].text.strip()
            data: list[dict[str, Any]] = json.loads(raw)
        except (json.JSONDecodeError, IndexError, Exception) as e:
            logger.warning("LLM extraction failed for source %s: %s", source_id, e)
            return []

        results = []
        for item in data:
            try:
                entity_type = EntityType(item.get("type", "CONCEPT"))
            except ValueError:
                entity_type = EntityType.CONCEPT

            results.append(
                Entity(
                    name=item["name"],
                    canonical_name=_canonicalize(item["name"]),
                    entity_type=entity_type,
                    description=item.get("description", ""),
                    source_ids=[source_id],
                    confidence=float(item.get("confidence", 0.85)),
                )
            )
        return results


def _canonicalize(name: str) -> str:
    """Normalize entity name for deduplication: lowercase, strip punctuation, collapse whitespace."""
    name = name.lower().strip()
    name = re.sub(r"[^\w\s-]", "", name)
    name = re.sub(r"\s+", "_", name)
    return name
