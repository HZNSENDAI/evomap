"""
MaintenanceOrchestrator — coordinates all autonomous maintenance tasks.

Runs a full maintenance cycle:
  1. WikiSync     — poll nashsu API, upsert changed pages into ProvenanceStore
  2. OrphanScan   — detect ORPHANED pages (no inbound links, no sources)
  3. DecayPass    — apply importance decay
  4. ContradictionScan — LLM-based contradiction detection on changed pages
  5. InsightCycle — generate new insights for configured topic pairs
  6. ReportWrite  — write wiki/maintenance/health_YYYY-MM-DD.md back to wiki

Designed to run daily via Airflow DAG or the FastAPI /maintenance/run endpoint.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Sequence

from ..llm.config import LLMLayerConfig
from .contradiction import ContradictionDetector
from .decay_scheduler import DecayScheduler
from .insight_adapter import WikiInsightRunner
from .provenance_store import ProvenanceStore, ProvenanceStatus
from .wiki_client import WikiClient
from .wiki_parser import parse as parse_page, WikiPage

logger = logging.getLogger(__name__)


class MaintenanceOrchestrator:
    def __init__(
        self,
        wiki_client: WikiClient,
        store: ProvenanceStore,
        llm_cfg: LLMLayerConfig,
        wiki_dir: Path | None = None,
        insight_topics: list[tuple[str, str]] | None = None,
    ) -> None:
        self._client = wiki_client
        self._store = store
        self._llm_cfg = llm_cfg
        self._wiki_dir = wiki_dir
        self._insight_topics = insight_topics or []

        self._decay = DecayScheduler(store)
        self._contradiction = ContradictionDetector(
            llm=llm_cfg.extraction,
            store=store,
            wiki_dir=wiki_dir,
        )
        self._insight_runner = WikiInsightRunner(
            wiki_client=wiki_client,
            synthesis_llm=llm_cfg.synthesis,
            insight_llm=llm_cfg.insight,
            wiki_dir=wiki_dir,
        )

    async def run_full_cycle(self, run_insights: bool = True) -> dict:
        """Execute all maintenance steps and return a summary report."""
        started_at = datetime.utcnow()
        report: dict = {"started_at": started_at.isoformat(), "steps": {}}

        # Step 1: Sync wiki pages from nashsu
        pages = await self._sync_wiki()
        report["steps"]["wiki_sync"] = {"pages_synced": len(pages)}
        logger.info("Step 1 (WikiSync): %d pages synced", len(pages))

        # Step 2: Orphan detection
        orphans = await self._store.list_orphaned()
        for orphan in orphans:
            await self._store.mark_status(orphan["path"], ProvenanceStatus.ORPHANED)
        report["steps"]["orphan_scan"] = {"orphans_found": len(orphans)}
        logger.info("Step 2 (OrphanScan): %d orphans", len(orphans))

        # Step 3: Importance decay
        decay_result = await self._decay.run_decay_pass()
        report["steps"]["decay_pass"] = decay_result
        logger.info("Step 3 (DecayPass): done")

        # Step 4: Contradiction scan (only entity/concept pages)
        content_pages = [
            p for p in pages if p.page_type in ("entity", "concept", "page")
        ]
        contradictions = await self._contradiction.scan_pages(content_pages)
        report["steps"]["contradiction_scan"] = {
            "pages_scanned": len(content_pages),
            "contradictions_found": len(contradictions),
        }
        logger.info("Step 4 (ContradictionScan): %d found", len(contradictions))

        # Step 5: Insight generation (optional, more expensive)
        insight_results = []
        if run_insights and self._insight_topics:
            for topic_a, topic_b in self._insight_topics:
                results = await self._insight_runner.run_cycle(topic_a, topic_b)
                accepted = [h for h in results if h.accepted]
                insight_results.extend(accepted)
                logger.info(
                    "Step 5 (Insight %s × %s): %d accepted",
                    topic_a, topic_b, len(accepted),
                )
            report["steps"]["insight_cycle"] = {
                "topic_pairs": len(self._insight_topics),
                "insights_accepted": len(insight_results),
            }

        # Step 6: Write health report
        health = await self._store.health_summary()
        contradictions_list = await self._store.list_contradictions(unresolved_only=True)
        report["health"] = health
        report["finished_at"] = datetime.utcnow().isoformat()

        if self._wiki_dir:
            await self._write_report(report, orphans, contradictions_list)

        return report

    async def _sync_wiki(self) -> list[WikiPage]:
        """Fetch all wiki files from nashsu and upsert into ProvenanceStore."""
        try:
            files = await self._client.list_files(root="wiki", recursive=True)
        except Exception as e:
            logger.error("WikiSync failed to list files: %s", e)
            return []

        pages: list[WikiPage] = []
        for f in files:
            if not f.path.endswith(".md"):
                continue
            try:
                content = await self._client.read_file(f.path)
                page = parse_page(f.path, content)
                await self._store.upsert_page(
                    path=page.path,
                    title=page.title,
                    page_type=page.page_type,
                    content=content,
                    sources=page.sources,
                    tags=page.tags,
                    wikilinks=page.wikilinks,
                )
                pages.append(page)
            except Exception as e:
                logger.warning("Failed to sync page %s: %s", f.path, e)

        return pages

    async def _write_report(
        self,
        report: dict,
        orphans: list[dict],
        contradictions: list[dict],
    ) -> None:
        """Write a maintenance health report as a wiki page."""
        maintenance_dir = self._wiki_dir / "maintenance"
        maintenance_dir.mkdir(parents=True, exist_ok=True)

        date_str = datetime.utcnow().strftime("%Y-%m-%d")
        filepath = maintenance_dir / f"health_{date_str}.md"

        health = report.get("health", {})
        steps = report.get("steps", {})

        lines = [
            "---",
            "type: maintenance",
            f"created: {report['started_at']}",
            "tags: [maintenance, auto-generated]",
            "---",
            "",
            f"# Knowledge Base Health Report — {date_str}",
            "",
            "## Summary",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Total pages | {health.get('total_pages', '?')} |",
            f"| Unresolved contradictions | {health.get('unresolved_contradictions', '?')} |",
        ]

        by_status = health.get("by_status", {})
        for status, count in by_status.items():
            lines.append(f"| {status} | {count} |")

        lines += ["", "## Step Results", ""]
        for step, result in steps.items():
            lines.append(f"**{step}**: {result}")

        if orphans:
            lines += ["", "## Orphaned Pages", ""]
            for o in orphans[:20]:
                lines.append(f"- `{o['path']}` — {o.get('title', '?')}")

        if contradictions:
            lines += ["", "## Unresolved Contradictions", ""]
            for c in contradictions[:20]:
                lines.append(
                    f"- `{c['page_a']}` ↔ `{c['page_b']}`: {c.get('claim_a', '')[:60]}…"
                )

        lines += [
            "",
            "---",
            f"*Generated by evomap extension at {report.get('finished_at', '')}*",
        ]

        filepath.write_text("\n".join(lines))
        logger.info("Wrote maintenance report: %s", filepath)
