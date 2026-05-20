"""
Adapter that runs the multi-agent InsightOrchestrator against the nashsu wiki.

The existing InsightOrchestrator (evomap/agents/insight.py) operates on
Neo4j entities via GraphEngine + HybridSearchEngine. This adapter bridges
it to nashsu's wiki without requiring Neo4j to be running.

Architecture:
  WikiInsightRunner
    ├── reads wiki pages via WikiClient
    ├── builds an in-memory entity-like view (WikiEntityView)
    ├── runs InsightOrchestrator with a WikiSearchAdapter
    └── writes accepted insights back as wiki/insights/*.md files

The multi-LLM routing is preserved:
  synthesis (DeepSeek) → hypothesis generation + validation
  insight   (Claude)   → final synthesis and wiki page writing

Written insight pages follow nashsu wiki format so they appear in the graph.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..llm.providers import LLMProvider
from .wiki_client import WikiClient, SearchResult
from .wiki_parser import WikiPage, parse as parse_page

logger = logging.getLogger(__name__)

# ─── Prompts ──────────────────────────────────────────────────────────────────

HYPOTHESIS_WIKI_PROMPT = """\
You are analyzing a wiki knowledge base. Given two groups of related pages,
propose 3 potentially missing relationships between them that would be
valuable for a researcher.

Group A pages: {group_a}
Group B pages: {group_b}

For each hypothesis provide:
- source: title from Group A
- target: title from Group B
- relation: one of [EXTENDS, USES, CONTRADICTS, SYNTHESIZES, COMPLEMENTS]
- rationale: one sentence

Respond as JSON array. No markdown."""

VALIDATION_WIKI_PROMPT = """\
Evaluate this hypothesis about a connection between two knowledge base topics:

"{source}" {relation} "{target}"
Rationale: {rationale}

Evidence from related wiki pages:
{evidence}

Rate confidence 0.0–1.0. Respond as JSON:
{{"confidence": 0.0, "explanation": "..."}}"""

SYNTHESIS_WIKI_PROMPT = """\
Write a wiki insight page that captures this newly discovered relationship:

Relationship: "{source}" {relation} "{target}"
Confidence: {confidence:.0%}
Evidence: {evidence}
Rationale: {rationale}

Write a concise wiki page (300-500 words) with:
1. A clear title
2. A summary of the connection
3. Key implications
4. Open questions

Format as markdown. Start with a level-1 heading."""


@dataclass
class WikiHypothesis:
    source: str
    target: str
    relation: str
    rationale: str
    confidence: float = 0.0
    evidence: str = ""
    accepted: bool = False
    insight_page: str = ""    # generated markdown content


class WikiInsightRunner:
    """
    Orchestrates multi-agent insight generation over nashsu wiki content.

    Agents:
      1. HypothesisAgent  — proposes missing cross-topic connections
      2. ValidationAgent  — retrieves evidence and scores each hypothesis
      3. SynthesisAgent   — writes accepted insights as new wiki pages
    """

    def __init__(
        self,
        wiki_client: WikiClient,
        synthesis_llm: LLMProvider,    # DeepSeek: hypothesis + validation
        insight_llm: LLMProvider,      # Claude: final page synthesis
        wiki_dir: Path | None = None,  # write insights here
        confidence_threshold: float = 0.65,
    ) -> None:
        self._client = wiki_client
        self._synth = synthesis_llm
        self._insight = insight_llm
        self._wiki_dir = wiki_dir
        self._threshold = confidence_threshold

    async def run_cycle(
        self,
        topic_a: str,
        topic_b: str,
        top_k: int = 8,
    ) -> list[WikiHypothesis]:
        """
        Full insight cycle: search → hypothesize → validate → synthesize → write.
        Returns all hypotheses (accepted and rejected).
        """
        logger.info("Insight cycle: '%s' × '%s'", topic_a, topic_b)

        group_a = await self._client.search(topic_a, top_k=top_k)
        group_b = await self._client.search(topic_b, top_k=top_k)

        if not group_a or not group_b:
            logger.warning("Insight cycle: insufficient search results, aborting")
            return []

        hypotheses = await self._generate_hypotheses(group_a, group_b)
        logger.info("Generated %d hypotheses", len(hypotheses))

        import asyncio
        validated = await asyncio.gather(*[
            self._validate(h, top_k=4) for h in hypotheses
        ])

        accepted = [h for h in validated if h.accepted]
        logger.info("Accepted %d/%d hypotheses", len(accepted), len(validated))

        for h in accepted:
            h.insight_page = await self._synthesize_page(h)
            if self._wiki_dir and h.insight_page:
                await self._write_page(h)

        return list(validated)

    async def _generate_hypotheses(
        self,
        group_a: list[SearchResult],
        group_b: list[SearchResult],
    ) -> list[WikiHypothesis]:
        titles_a = [r.title or r.path for r in group_a]
        titles_b = [r.title or r.path for r in group_b]

        raw = await self._synth.complete(
            messages=[{
                "role": "user",
                "content": HYPOTHESIS_WIKI_PROMPT.format(
                    group_a=", ".join(titles_a),
                    group_b=", ".join(titles_b),
                ),
            }],
            max_tokens=1024,
        )

        try:
            items = json.loads(raw)
        except Exception:
            logger.warning("Hypothesis generation: invalid JSON")
            return []

        return [
            WikiHypothesis(
                source=item.get("source", ""),
                target=item.get("target", ""),
                relation=item.get("relation", "COMPLEMENTS"),
                rationale=item.get("rationale", ""),
            )
            for item in items
            if item.get("source") and item.get("target")
        ]

    async def _validate(
        self, h: WikiHypothesis, top_k: int = 4
    ) -> WikiHypothesis:
        evidence_results = await self._client.search(
            f"{h.source} {h.target}", top_k=top_k, include_content=False
        )
        evidence = "\n".join(
            f"- {r.title}: {r.snippet}" for r in evidence_results
        ) or "No direct evidence found."

        raw = await self._synth.complete(
            messages=[{
                "role": "user",
                "content": VALIDATION_WIKI_PROMPT.format(
                    source=h.source,
                    relation=h.relation,
                    target=h.target,
                    rationale=h.rationale,
                    evidence=evidence,
                ),
            }],
            max_tokens=256,
        )

        try:
            result = json.loads(raw)
            h.confidence = float(result.get("confidence", 0.0))
            h.evidence = evidence
            h.accepted = h.confidence >= self._threshold
        except Exception:
            h.confidence = 0.0
            h.accepted = False

        return h

    async def _synthesize_page(self, h: WikiHypothesis) -> str:
        return await self._insight.complete(
            messages=[{
                "role": "user",
                "content": SYNTHESIS_WIKI_PROMPT.format(
                    source=h.source,
                    target=h.target,
                    relation=h.relation,
                    confidence=h.confidence,
                    evidence=h.evidence[:1000],
                    rationale=h.rationale,
                ),
            }],
            max_tokens=1024,
        )

    async def _write_page(self, h: WikiHypothesis) -> None:
        """Write the insight as a wiki markdown file in nashsu's wiki directory."""
        assert self._wiki_dir is not None
        insights_dir = self._wiki_dir / "insights"
        insights_dir.mkdir(parents=True, exist_ok=True)

        slug = (
            f"{h.source}_{h.relation}_{h.target}"
            .lower()
            .replace(" ", "_")
            .replace("/", "_")[:60]
        )
        date_str = datetime.utcnow().strftime("%Y-%m-%d")
        filename = f"insight_{date_str}_{slug}.md"
        filepath = insights_dir / filename

        frontmatter = (
            "---\n"
            f"type: insight\n"
            f"source: {h.source}\n"
            f"target: {h.target}\n"
            f"relation: {h.relation}\n"
            f"confidence: {h.confidence:.2f}\n"
            f"created: {datetime.utcnow().isoformat()}\n"
            f"tags: [insight, auto-generated]\n"
            "---\n\n"
        )
        filepath.write_text(frontmatter + h.insight_page)
        logger.info("Wrote insight page: %s", filepath)
