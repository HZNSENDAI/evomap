"""
Importance decay scheduler for wiki pages.

Implements exponential decay:
  importance(t) = importance(t0) * exp(-λ * Δdays)

where λ = ln(2) / HALF_LIFE_DAYS.

Pages that are frequently accessed receive an importance boost (access
reinforcement), counteracting decay. This mirrors the spacing-effect model
from cognitive science: knowledge that is regularly revisited stays relevant;
knowledge not accessed decays toward a floor.

Parameters:
  HALF_LIFE_DAYS     30  — importance halves every 30 days without access
  DECAY_FLOOR        0.05 — minimum importance (never fully forgotten)
  ACCESS_BOOST       0.1  — added per access event
  INSIGHT_BOOST      0.2  — added when page contributes to an accepted insight
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta

from .provenance_store import ProvenanceStore, ProvenanceStatus

logger = logging.getLogger(__name__)

HALF_LIFE_DAYS = 30.0
DECAY_FLOOR = 0.05
ACCESS_BOOST = 0.10
INSIGHT_BOOST = 0.20

_LAMBDA = math.log(2) / HALF_LIFE_DAYS


class DecayScheduler:
    """
    Applies time-based importance decay and access reinforcement to wiki pages.
    Designed to run once per day via Airflow or the maintenance orchestrator.
    """

    def __init__(self, store: ProvenanceStore) -> None:
        self._store = store

    async def run_decay_pass(self) -> dict:
        """
        Apply decay to all pages based on days since last access.
        Returns a summary of changes.
        """
        pages = await self._store._run(self._fetch_all_pages)
        now = datetime.utcnow()
        decayed = 0
        floored = 0

        for page in pages:
            last_accessed = page.get("last_accessed") or page.get("updated_at") or ""
            try:
                last_dt = datetime.fromisoformat(last_accessed)
            except (ValueError, TypeError):
                last_dt = now - timedelta(days=1)

            delta_days = (now - last_dt).total_seconds() / 86400.0
            current_importance = float(page.get("importance", 0.5))
            new_importance = current_importance * math.exp(-_LAMBDA * delta_days)

            if new_importance < DECAY_FLOOR:
                new_importance = DECAY_FLOOR
                floored += 1

            if abs(new_importance - current_importance) > 0.001:
                await self._store.update_importance(page["path"], new_importance)
                decayed += 1

                # Mark as STALE if importance dropped below 0.1 and page is FRESH
                if (
                    new_importance < 0.1
                    and page.get("status") == ProvenanceStatus.FRESH.value
                ):
                    await self._store.mark_status(
                        page["path"], ProvenanceStatus.STALE
                    )

        logger.info(
            "Decay pass: %d pages processed, %d decayed, %d floored",
            len(pages), decayed, floored,
        )
        return {"pages_processed": len(pages), "decayed": decayed, "floored": floored}

    async def boost_access(self, path: str) -> None:
        """Call when a page is accessed (read by user or search hit)."""
        page = await self._store.get_page(path)
        if not page:
            return
        current = float(page.get("importance", 0.5))
        new_importance = min(1.0, current + ACCESS_BOOST)
        await self._store.update_importance(path, new_importance)
        await self._store.record_access(path)
        logger.debug("Access boost: %s %.2f → %.2f", path, current, new_importance)

    async def boost_insight_contribution(self, path: str) -> None:
        """Call when a page contributed to an accepted insight."""
        page = await self._store.get_page(path)
        if not page:
            return
        current = float(page.get("importance", 0.5))
        new_importance = min(1.0, current + INSIGHT_BOOST)
        await self._store.update_importance(path, new_importance)
        logger.debug("Insight boost: %s %.2f → %.2f", path, current, new_importance)

    def _fetch_all_pages(self):
        conn = self._store._get_conn()
        return [
            dict(r)
            for r in conn.execute(
                "SELECT path, importance, last_accessed, updated_at, status FROM wiki_pages"
            ).fetchall()
        ]
