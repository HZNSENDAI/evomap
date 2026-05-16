"""
Multi-agent insight generation pipeline.

Orchestrator spawns three specialist agents in sequence:
  1. HypothesisAgent  — proposes missing relationships between graph clusters
  2. ValidationAgent  — retrieves evidence and scores each hypothesis (concurrent)
  3. SynthesisAgent   — writes accepted inferences back to graph with provenance

All agent-generated nodes have entity_type=INFERRED and source_type=AGENT.

Uses the high-level LLM provider (typically Claude Sonnet or DeepSeek-Reasoner)
configured in LLMLayerConfig.insight — reasoning quality matters here.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from uuid import uuid4

from ..core.graph import GraphEngine
from ..core.schema import Entity, EntityType, Relationship, RelationType, SourceType
from ..llm.providers import LLMProvider
from ..search.hybrid import HybridSearchEngine, SearchConfig

logger = logging.getLogger(__name__)


@dataclass
class Hypothesis:
    id: str
    source_entity: str
    target_entity: str
    proposed_relation: str
    rationale: str
    confidence: float = 0.0
    evidence: list[str] = field(default_factory=list)
    accepted: bool = False


HYPOTHESIS_PROMPT = """\
You are analyzing a knowledge graph. Given two entity clusters, propose 3 potentially
missing relationships between them that would be meaningful for an ML researcher.

Cluster A entities: {cluster_a}
Cluster B entities: {cluster_b}

For each hypothesis, provide:
- source_entity: name from cluster A
- target_entity: name from cluster B
- relation: one of USES, EXTENDS, CONTRADICTS, RELATED_TO, DEFINES
- rationale: 1 sentence explaining the connection

Respond as a JSON array. No markdown."""

VALIDATION_PROMPT = """\
Evaluate this hypothesis about a knowledge relationship:

Hypothesis: "{source}" {relation} "{target}"
Rationale: {rationale}

Retrieved evidence:
{evidence}

Score the confidence (0.0-1.0) that this relationship is valid based on the evidence.
Respond as JSON: {{"confidence": 0.0, "explanation": "..."}}"""


class InsightOrchestrator:
    def __init__(
        self,
        graph: GraphEngine,
        search: HybridSearchEngine,
        llm: LLMProvider,
    ) -> None:
        self._graph = graph
        self._search = search
        self._llm = llm

    async def run_insight_cycle(
        self,
        cluster_a_query: str,
        cluster_b_query: str,
        top_k: int = 5,
    ) -> list[Hypothesis]:
        """Full hypothesis → validate → synthesize cycle."""
        cfg = SearchConfig(top_k=top_k, graph_hops=0)
        cluster_a = await self._search.search(cluster_a_query, cfg)
        cluster_b = await self._search.search(cluster_b_query, cfg)

        hypotheses = await self._generate_hypotheses(
            [r.name for r in cluster_a],
            [r.name for r in cluster_b],
        )
        logger.info("Generated %d hypotheses (model=%s)", len(hypotheses), self._llm.model_name)

        validated = await asyncio.gather(*[
            self._validate_hypothesis(h) for h in hypotheses
        ])

        accepted = [h for h in validated if h.accepted]
        for h in accepted:
            await self._write_insight_to_graph(h)

        logger.info(
            "Accepted %d/%d hypotheses, wrote to graph",
            len(accepted), len(hypotheses),
        )
        return list(validated)

    async def _generate_hypotheses(
        self, cluster_a: list[str], cluster_b: list[str]
    ) -> list[Hypothesis]:
        raw = await self._llm.complete(
            messages=[{
                "role": "user",
                "content": HYPOTHESIS_PROMPT.format(
                    cluster_a=", ".join(cluster_a),
                    cluster_b=", ".join(cluster_b),
                ),
            }],
            max_tokens=1024,
        )
        try:
            data = json.loads(raw)
        except Exception:
            logger.warning("Hypothesis generation returned invalid JSON")
            return []

        return [
            Hypothesis(
                id=str(uuid4()),
                source_entity=item["source_entity"],
                target_entity=item["target_entity"],
                proposed_relation=item.get("relation", "RELATED_TO"),
                rationale=item.get("rationale", ""),
            )
            for item in data
        ]

    async def _validate_hypothesis(self, h: Hypothesis) -> Hypothesis:
        evidence_results = await self._search.search(
            f"{h.source_entity} {h.target_entity}",
            SearchConfig(top_k=3, graph_hops=1),
        )
        evidence_text = "\n".join(
            f"- {r.name}: {r.description}" for r in evidence_results
        )

        raw = await self._llm.complete(
            messages=[{
                "role": "user",
                "content": VALIDATION_PROMPT.format(
                    source=h.source_entity,
                    relation=h.proposed_relation,
                    target=h.target_entity,
                    rationale=h.rationale,
                    evidence=evidence_text or "No direct evidence found.",
                ),
            }],
            max_tokens=256,
        )
        try:
            result = json.loads(raw)
            h.confidence = float(result.get("confidence", 0.0))
            h.evidence = [evidence_text]
            h.accepted = h.confidence >= 0.65
        except Exception:
            h.confidence = 0.0
            h.accepted = False

        return h

    async def _write_insight_to_graph(self, h: Hypothesis) -> None:
        """Persist accepted hypothesis as INFERRED entity."""
        insight_entity = Entity(
            name=f"Insight: {h.source_entity} → {h.target_entity}",
            canonical_name=(
                f"insight_{h.source_entity}_{h.target_entity}"
                .lower().replace(" ", "_")
            ),
            entity_type=EntityType.INFERRED,
            description=h.rationale,
            confidence=h.confidence,
            source_ids=[h.id],
            importance=h.confidence * 0.7,
        )
        await self._graph.upsert_entity(insight_entity)
        logger.debug("Wrote insight node: %s", insight_entity.canonical_name)
