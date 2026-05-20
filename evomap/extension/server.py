"""
evomap Extension API — FastAPI on port 19829.

Exposes the maintenance, insight, and provenance layers that nashsu/llm_wiki
does not have. Runs alongside nashsu (port 19828) on the same machine.

Endpoints:
  GET  /health                        — service status
  GET  /provenance/{path:path}        — page provenance status + history
  GET  /provenance/status/{status}    — list pages by status
  GET  /contradictions                — list unresolved contradictions
  POST /maintenance/run               — trigger full maintenance cycle
  GET  /maintenance/health            — current health summary
  POST /insights/run                  — trigger insight cycle for topic pair
  POST /decay/run                     — trigger decay pass only
  GET  /pages/orphaned                — list orphaned pages
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ..llm.config import from_env as llm_from_env
from .maintenance import MaintenanceOrchestrator
from .provenance_store import ProvenanceStatus, ProvenanceStore
from .wiki_client import WikiClient

logger = logging.getLogger(__name__)

app = FastAPI(
    title="evomap Extension API",
    description="Temporal versioning, contradiction detection, and insight generation for llm_wiki",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:19828", "http://127.0.0.1:19828", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Lazy singletons (initialised on first request) ───────────────────────────

_store: ProvenanceStore | None = None
_orchestrator: MaintenanceOrchestrator | None = None


def _get_store() -> ProvenanceStore:
    global _store
    if _store is None:
        _store = ProvenanceStore()
    return _store


def _get_orchestrator() -> MaintenanceOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        wiki_dir_env = os.getenv("LLMWIKI_DIR")
        wiki_dir = Path(wiki_dir_env) if wiki_dir_env else None
        topics_env = os.getenv("EVOMAP_INSIGHT_TOPICS", "")
        insight_topics: list[tuple[str, str]] = []
        for pair in topics_env.split(";"):
            parts = pair.strip().split(",", 1)
            if len(parts) == 2:
                insight_topics.append((parts[0].strip(), parts[1].strip()))

        _orchestrator = MaintenanceOrchestrator(
            wiki_client=WikiClient(
                base_url=os.getenv("LLMWIKI_API_URL", "http://127.0.0.1:19828/api/v1"),
                token=os.getenv("LLMWIKI_TOKEN"),
            ),
            store=_get_store(),
            llm_cfg=llm_from_env(),
            wiki_dir=wiki_dir,
            insight_topics=insight_topics,
        )
    return _orchestrator


# ─── Models ───────────────────────────────────────────────────────────────────

class InsightRequest(BaseModel):
    topic_a: str
    topic_b: str
    top_k: int = 8


class MaintenanceRequest(BaseModel):
    run_insights: bool = True


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    store = _get_store()
    summary = await store.health_summary()
    return {"ok": True, "service": "evomap-extension", "wiki_health": summary}


@app.get("/provenance/{path:path}")
async def get_provenance(path: str):
    store = _get_store()
    page = await store.get_page(path)
    if not page:
        raise HTTPException(404, f"Page not tracked: {path}")
    history = await store.get_version_history(path)
    return {"page": page, "version_history": history}


@app.get("/provenance/status/{status}")
async def list_by_status(status: str):
    try:
        s = ProvenanceStatus(status.upper())
    except ValueError:
        raise HTTPException(400, f"Unknown status: {status}. Use FRESH|STALE|ORPHANED|CONTRADICTED")
    store = _get_store()
    pages = await store.list_by_status(s)
    return {"status": status, "count": len(pages), "pages": pages}


@app.get("/contradictions")
async def list_contradictions():
    store = _get_store()
    items = await store.list_contradictions(unresolved_only=True)
    return {"count": len(items), "contradictions": items}


@app.get("/maintenance/health")
async def maintenance_health():
    store = _get_store()
    return await store.health_summary()


@app.post("/maintenance/run")
async def run_maintenance(req: MaintenanceRequest):
    orch = _get_orchestrator()
    try:
        report = await orch.run_full_cycle(run_insights=req.run_insights)
        return {"ok": True, "report": report}
    except Exception as e:
        logger.exception("Maintenance cycle failed")
        raise HTTPException(500, str(e))


@app.post("/insights/run")
async def run_insights(req: InsightRequest):
    orch = _get_orchestrator()
    try:
        hypotheses = await orch._insight_runner.run_cycle(
            topic_a=req.topic_a,
            topic_b=req.topic_b,
            top_k=req.top_k,
        )
        accepted = [
            {
                "source": h.source,
                "target": h.target,
                "relation": h.relation,
                "confidence": h.confidence,
                "rationale": h.rationale,
                "accepted": h.accepted,
            }
            for h in hypotheses
        ]
        return {"ok": True, "total": len(hypotheses), "accepted": sum(1 for h in hypotheses if h.accepted), "hypotheses": accepted}
    except Exception as e:
        logger.exception("Insight cycle failed")
        raise HTTPException(500, str(e))


@app.post("/decay/run")
async def run_decay():
    orch = _get_orchestrator()
    result = await orch._decay.run_decay_pass()
    return {"ok": True, **result}


@app.get("/pages/orphaned")
async def list_orphaned():
    store = _get_store()
    orphans = await store.list_orphaned()
    return {"count": len(orphans), "pages": orphans}


def start(host: str = "0.0.0.0", port: int = 19829) -> None:
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start()
