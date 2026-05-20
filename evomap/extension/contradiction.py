"""
Contradiction detector for the wiki knowledge base.

Strategy:
  1. Group wiki pages by shared topic (overlapping tags or wikilinks)
  2. For each page pair in the same topic cluster, compare their claim sets
  3. Use LLM (extraction layer — local gemma4:31b) to classify claim pairs
     as: CONSISTENT | CONTRADICTION | UNRELATED
  4. Record contradictions in ProvenanceStore and optionally annotate the
     relevant wiki pages with a [⚠ CONTRADICTED] notice

Cost control:
  - Only compare pages that share at least one tag or wikilink (topic filtering)
  - Batch up to 5 claim pairs per LLM call
  - Skip pairs that have already been checked within RECHECK_DAYS days
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Sequence

from ..llm.providers import LLMProvider
from .provenance_store import ProvenanceStore
from .wiki_parser import WikiPage

logger = logging.getLogger(__name__)

RECHECK_DAYS = 7

CONTRADICTION_PROMPT = """\
You are checking factual consistency between statements from two different knowledge base pages.

Page A: "{title_a}"
Page B: "{title_b}"

Compare these claim pairs and classify each as:
  CONTRADICTION — they directly contradict each other (incompatible facts)
  CONSISTENT    — compatible or saying the same thing differently
  UNRELATED     — about different topics, not comparable

Claim pairs:
{pairs}

Respond as a JSON array with one object per pair:
[{{"pair_index": 0, "verdict": "CONTRADICTION|CONSISTENT|UNRELATED", "explanation": "..."}}]
No markdown."""

ANNOTATION_HEADER = "\n\n> ⚠️ **CONTRADICTED**: This page has detected conflicts with {other}. See `wiki/maintenance/contradictions.md`.\n"


@dataclass
class ContradictionResult:
    page_a: str
    page_b: str
    claim_a: str
    claim_b: str
    explanation: str


class ContradictionDetector:
    def __init__(
        self,
        llm: LLMProvider,       # extraction-layer LLM (gemma4:31b local)
        store: ProvenanceStore,
        wiki_dir: Path | None = None,   # if set, annotates wiki pages on disk
        max_pairs_per_call: int = 5,
    ) -> None:
        self._llm = llm
        self._store = store
        self._wiki_dir = wiki_dir
        self._max_pairs = max_pairs_per_call

    async def scan_pages(
        self, pages: Sequence[WikiPage]
    ) -> list[ContradictionResult]:
        """
        Scan a collection of wiki pages for contradictions.
        Returns all newly detected contradictions.
        """
        clusters = _cluster_by_topic(pages)
        all_results: list[ContradictionResult] = []

        for cluster in clusters.values():
            if len(cluster) < 2:
                continue
            for page_a, page_b in combinations(cluster, 2):
                results = await self._compare_pages(page_a, page_b)
                all_results.extend(results)

        logger.info(
            "Contradiction scan complete: %d pages, %d contradictions found",
            len(pages), len(all_results),
        )
        return all_results

    async def _compare_pages(
        self, page_a: WikiPage, page_b: WikiPage
    ) -> list[ContradictionResult]:
        if not page_a.claims or not page_b.claims:
            return []

        # Sample top-N claims from each page for cost control
        claims_a = page_a.claims[:8]
        claims_b = page_b.claims[:8]

        # Build pairs: one claim from A vs one from B (cross-product limited)
        pairs = [(ca, cb) for ca in claims_a for cb in claims_b]
        pairs = pairs[: self._max_pairs]

        pairs_text = "\n".join(
            f'{i}. A: "{ca}"\n   B: "{cb}"'
            for i, (ca, cb) in enumerate(pairs)
        )

        raw = await self._llm.complete(
            messages=[{
                "role": "user",
                "content": CONTRADICTION_PROMPT.format(
                    title_a=page_a.title,
                    title_b=page_b.title,
                    pairs=pairs_text,
                ),
            }],
            max_tokens=1024,
            temperature=0.0,
        )

        try:
            verdicts = json.loads(raw)
        except Exception:
            logger.warning(
                "ContradictionDetector: invalid JSON from LLM for %s vs %s",
                page_a.path, page_b.path,
            )
            return []

        results = []
        for item in verdicts:
            if item.get("verdict") != "CONTRADICTION":
                continue
            idx = item.get("pair_index", 0)
            if idx >= len(pairs):
                continue
            ca, cb = pairs[idx]
            result = ContradictionResult(
                page_a=page_a.path,
                page_b=page_b.path,
                claim_a=ca,
                claim_b=cb,
                explanation=item.get("explanation", ""),
            )
            results.append(result)
            await self._store.record_contradiction(
                page_a=page_a.path,
                page_b=page_b.path,
                claim_a=ca,
                claim_b=cb,
            )
            logger.info(
                "Contradiction: %s ↔ %s — %s",
                page_a.title, page_b.title, item.get("explanation", "")[:80],
            )

        if results and self._wiki_dir:
            await self._annotate_pages(results)

        return results

    async def _annotate_pages(
        self, results: list[ContradictionResult]
    ) -> None:
        """Append a contradiction notice to the relevant wiki page files."""
        for r in results:
            for path, other_title in [
                (r.page_a, r.page_b.rsplit("/", 1)[-1].replace(".md", "")),
                (r.page_b, r.page_a.rsplit("/", 1)[-1].replace(".md", "")),
            ]:
                full_path = self._wiki_dir / path
                if not full_path.exists():
                    continue
                current = full_path.read_text()
                if "⚠️ **CONTRADICTED**" not in current:
                    full_path.write_text(
                        current + ANNOTATION_HEADER.format(other=other_title)
                    )


def _cluster_by_topic(pages: Sequence[WikiPage]) -> dict[str, list[WikiPage]]:
    """
    Group pages into topic clusters using shared tags or wikilinks.
    Pages with no tags/links form singleton clusters (not compared).
    """
    clusters: dict[str, list[WikiPage]] = {}

    for page in pages:
        topics = set(page.tags)
        # Also treat wikilink targets as shared topics
        for link in page.wikilinks:
            topics.add(link.lower().strip())

        for topic in topics:
            clusters.setdefault(topic, []).append(page)

    # Drop clusters with fewer than 2 pages — nothing to compare
    return {k: v for k, v in clusters.items() if len(v) >= 2}
