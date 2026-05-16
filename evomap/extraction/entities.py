"""
Two-pass entity extraction:
  Pass 1 — spaCy NER (fast, no API cost) → named entities, orgs, persons
  Pass 2 — LLM structured extraction     → concepts, methods, datasets

The LLM pass accepts any LLMProvider: local Ollama (Gemma/Qwen) for low cost,
or Anthropic/DeepSeek when higher quality is needed.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import spacy

from ..core.schema import Entity, EntityType
from ..llm.providers import LLMProvider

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

Return ONLY valid JSON array. No markdown, no explanation, no trailing text."""


class EntityExtractor:
    def __init__(
        self,
        llm: LLMProvider,
        spacy_model: str = "en_core_web_sm",
    ) -> None:
        self._llm = llm
        self._nlp = spacy.load(spacy_model)

    async def extract(
        self, text: str, source_id: str, use_llm: bool = True
    ) -> list[Entity]:
        """Two-pass extraction with deduplication. Returns merged entity list."""
        entities: dict[str, Entity] = {}

        for ent in self._spacy_extract(text, source_id):
            entities.setdefault(ent.canonical_name, ent)

        if use_llm and len(text) > 100:
            for ent in await self._llm_extract(text, source_id):
                key = ent.canonical_name
                if key not in entities:
                    entities[key] = ent
                else:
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
        truncated = text[:3000] if len(text) > 3000 else text
        try:
            raw = await self._llm.complete(
                messages=[{
                    "role": "user",
                    "content": LLM_EXTRACTION_PROMPT.format(text=truncated),
                }],
                max_tokens=2048,
            )
            data: list[dict[str, Any]] = json.loads(raw)
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(
                "LLM extraction failed (model=%s, source=%s): %s",
                self._llm.model_name, source_id, e,
            )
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
    """Normalize entity name: lowercase, strip punctuation, collapse whitespace."""
    name = name.lower().strip()
    name = re.sub(r"[^\w\s-]", "", name)
    name = re.sub(r"\s+", "_", name)
    return name
