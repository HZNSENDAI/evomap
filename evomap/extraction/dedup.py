"""
Entity deduplication via two-stage blocking + similarity scoring.

Stage 1 — Blocking: group candidates by first token of canonical_name to avoid O(n²).
Stage 2 — Scoring: hybrid of embedding cosine similarity + normalized edit distance.
Pairs above MERGE_THRESHOLD are merged: the higher-confidence entity absorbs the other.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from rapidfuzz.distance import Levenshtein

from ..core.schema import Entity

logger = logging.getLogger(__name__)

MERGE_THRESHOLD = 0.88      # combined score above which two entities are the same
EDIT_WEIGHT = 0.35          # weight for edit distance component
EMBED_WEIGHT = 0.65         # weight for embedding cosine component


@dataclass
class MergeCandidate:
    entity_a: Entity
    entity_b: Entity
    score: float
    edit_sim: float
    embed_sim: float


class EntityDeduplicator:
    """
    Offline deduplication over a batch of extracted entities.
    Call `deduplicate()` before upserting to the graph.
    """

    def deduplicate(self, entities: list[Entity]) -> list[Entity]:
        """
        Return a deduplicated list. Merged entities take the highest-confidence
        version's ID and combine source_ids.
        """
        if len(entities) <= 1:
            return entities

        candidates = self._find_merge_candidates(entities)
        return self._apply_merges(entities, candidates)

    def _find_merge_candidates(self, entities: list[Entity]) -> list[MergeCandidate]:
        """Block by first token, then score pairs within each block."""
        blocks: dict[str, list[Entity]] = defaultdict(list)
        for e in entities:
            block_key = e.canonical_name.split("_")[0] if "_" in e.canonical_name else e.canonical_name[:4]
            blocks[block_key].append(e)

        candidates = []
        for block in blocks.values():
            if len(block) < 2:
                continue
            for i in range(len(block)):
                for j in range(i + 1, len(block)):
                    a, b = block[i], block[j]
                    if a.entity_type != b.entity_type:
                        continue  # never merge across entity types
                    score, edit_sim, embed_sim = self._score_pair(a, b)
                    if score >= MERGE_THRESHOLD:
                        candidates.append(MergeCandidate(a, b, score, edit_sim, embed_sim))

        logger.debug("Found %d merge candidates across %d entities", len(candidates), len(entities))
        return candidates

    def _score_pair(self, a: Entity, b: Entity) -> tuple[float, float, float]:
        edit_sim = _normalized_edit_sim(a.canonical_name, b.canonical_name)

        if a.embedding and b.embedding:
            embed_sim = float(_cosine_sim(a.embedding, b.embedding))
        else:
            embed_sim = edit_sim  # fallback if embeddings unavailable

        combined = EMBED_WEIGHT * embed_sim + EDIT_WEIGHT * edit_sim
        return combined, edit_sim, embed_sim

    def _apply_merges(
        self, entities: list[Entity], candidates: list[MergeCandidate]
    ) -> list[Entity]:
        """Union-find merge: keep the higher-confidence entity, discard the other."""
        # Map entity id → canonical entity (the survivor)
        survivors: dict[str, Entity] = {str(e.id): e for e in entities}
        redirect: dict[str, str] = {}  # loser_id → winner_id

        def find(eid: str) -> str:
            while eid in redirect:
                eid = redirect[eid]
            return eid

        for cand in sorted(candidates, key=lambda c: c.score, reverse=True):
            aid = find(str(cand.entity_a.id))
            bid = find(str(cand.entity_b.id))
            if aid == bid:
                continue

            winner_id, loser_id = (
                (aid, bid) if survivors[aid].confidence >= survivors[bid].confidence else (bid, aid)
            )
            winner = survivors[winner_id]
            loser = survivors[loser_id]

            # Merge source_ids
            merged_sources = list(set(winner.source_ids + loser.source_ids))
            # Winner absorbs loser's description if loser's is richer
            merged_desc = (
                winner.description
                if len(winner.description) >= len(loser.description)
                else loser.description
            )
            survivors[winner_id] = winner.model_copy(
                update={"source_ids": merged_sources, "description": merged_desc}
            )
            del survivors[loser_id]
            redirect[loser_id] = winner_id
            logger.debug("Merged '%s' → '%s' (score=%.3f)", loser.canonical_name, winner.canonical_name, cand.score)

        return list(survivors.values())


def _normalized_edit_sim(a: str, b: str) -> float:
    dist = Levenshtein.distance(a, b)
    max_len = max(len(a), len(b), 1)
    return 1.0 - dist / max_len


def _cosine_sim(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(np.dot(va, vb) / denom) if denom > 0 else 0.0
