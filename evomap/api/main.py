"""
evomap FastAPI application.

Endpoints:
  POST /search           — hybrid search
  GET  /entity/{name}    — entity lookup + neighbors
  POST /ingest           — trigger document ingestion
  POST /insight          — run insight generation cycle
  GET  /stats            — graph statistics
  GET  /health           — liveness probe
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel
from starlette.responses import Response

from ..core.graph import GraphEngine
from ..core.schema import EntityType
from ..search.hybrid import HybridSearchEngine, SearchConfig

logger = structlog.get_logger()

# Prometheus metrics
SEARCH_LATENCY = Histogram(
    "evomap_search_latency_seconds",
    "Hybrid search end-to-end latency",
    buckets=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0],
)
SEARCH_REQUESTS = Counter("evomap_search_requests_total", "Total search requests")
INGEST_REQUESTS = Counter("evomap_ingest_requests_total", "Total ingest requests")

# Module-level singletons — initialized in lifespan
_graph: GraphEngine | None = None
_search: HybridSearchEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global _graph, _search

    from qdrant_client import AsyncQdrantClient
    from sentence_transformers import SentenceTransformer

    embed_model = SentenceTransformer(os.getenv("EMBED_MODEL", "BAAI/bge-m3"))

    def embed_fn(text: str) -> list[float]:
        return embed_model.encode(text, normalize_embeddings=True).tolist()

    _graph = GraphEngine(
        uri=os.environ["NEO4J_URI"],
        user=os.environ["NEO4J_USER"],
        password=os.environ["NEO4J_PASSWORD"],
    )
    await _graph.init_schema()

    qdrant = AsyncQdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    _search = HybridSearchEngine(qdrant=qdrant, graph=_graph, embed_fn=embed_fn)

    logger.info("evomap API started")
    yield

    await _graph.close()
    logger.info("evomap API shutdown")


app = FastAPI(
    title="evomap API",
    description="Evolutionary Knowledge Graph for LLM Agents",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request / Response Models ---

class SearchRequest(BaseModel):
    query: str
    top_k: int = 10
    graph_hops: int = 1
    entity_type: EntityType | None = None
    include_inferred: bool = True


class SearchResponse(BaseModel):
    query: str
    results: list[dict[str, Any]]
    latency_ms: float


class IngestRequest(BaseModel):
    source: str  # "arxiv:2401.00001" or "file:/path/to/doc.pdf"


class InsightRequest(BaseModel):
    cluster_a_query: str
    cluster_b_query: str
    top_k: int = 5


# --- Endpoints ---

@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "version": "0.1.0"}


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/stats")
async def stats() -> dict:
    assert _graph is not None
    return await _graph.graph_stats()


@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest) -> SearchResponse:
    assert _search is not None
    SEARCH_REQUESTS.inc()

    cfg = SearchConfig(
        top_k=req.top_k,
        graph_hops=req.graph_hops,
        entity_type_filter=req.entity_type,
        include_inferred=req.include_inferred,
    )

    t0 = time.perf_counter()
    with SEARCH_LATENCY.time():
        results = await _search.search(req.query, cfg)
    latency_ms = (time.perf_counter() - t0) * 1000

    logger.info("search", query=req.query, results=len(results), latency_ms=round(latency_ms, 1))

    return SearchResponse(
        query=req.query,
        results=[
            {
                "name": r.name,
                "entity_type": r.entity_type,
                "description": r.description,
                "score": round(r.rrf_score, 4),
                "hop": r.graph_hop,
                "source_scores": r.source_scores,
            }
            for r in results
        ],
        latency_ms=round(latency_ms, 1),
    )


@app.get("/entity/{name}")
async def get_entity(name: str, hops: int = 1) -> dict:
    assert _graph is not None
    hits = await _graph.find_by_name(name, limit=1)
    if not hits:
        raise HTTPException(status_code=404, detail=f"Entity '{name}' not found")

    entity = hits[0]
    neighbors = await _graph.k_hop_neighbors([entity["id"]], k=hops)
    return {"entity": entity, "neighbors": neighbors}


@app.post("/ingest")
async def ingest(req: IngestRequest) -> dict:
    """
    Async ingestion — triggers the pipeline and returns immediately.
    For production, this would enqueue an Airflow DAG run.
    """
    import asyncio
    from anthropic import AsyncAnthropic
    from ..ingestion.pdf import PDFIngestor
    from ..extraction.entities import EntityExtractor
    from ..extraction.relations import RelationExtractor
    from ..extraction.dedup import EntityDeduplicator

    assert _graph is not None
    INGEST_REQUESTS.inc()

    async def _ingest_background():
        ingestor = PDFIngestor()
        llm = AsyncAnthropic()
        extractor = EntityExtractor(anthropic_client=llm)
        rel_extractor = RelationExtractor(llm=llm)
        dedup = EntityDeduplicator()

        if req.source.startswith("arxiv:"):
            doc = await ingestor.ingest_arxiv(req.source[len("arxiv:"):])
        else:
            from pathlib import Path
            doc = ingestor.ingest_file(Path(req.source.removeprefix("file:")))

        full_text = " ".join(doc.chunks)
        entities = await extractor.extract(full_text, source_id=doc.doc_id)
        entities = dedup.deduplicate(entities)
        relations = await rel_extractor.extract(full_text, entities, source_id=doc.doc_id)

        for entity in entities:
            await _graph.upsert_entity(entity)
        for relation in relations:
            await _graph.upsert_relation(relation)

        logger.info("ingest_complete", source=req.source, entities=len(entities), relations=len(relations))

    asyncio.create_task(_ingest_background())
    return {"status": "queued", "source": req.source}


@app.post("/insight")
async def run_insight(req: InsightRequest) -> dict:
    """Run one hypothesis → validate → synthesize cycle."""
    import asyncio
    from anthropic import AsyncAnthropic
    from ..agents.insight import InsightOrchestrator

    assert _search is not None and _graph is not None
    llm = AsyncAnthropic()
    orchestrator = InsightOrchestrator(graph=_graph, search=_search, llm=llm)

    hypotheses = await orchestrator.run_insight_cycle(
        req.cluster_a_query,
        req.cluster_b_query,
        top_k=req.top_k,
    )

    return {
        "total": len(hypotheses),
        "accepted": sum(1 for h in hypotheses if h.accepted),
        "hypotheses": [
            {
                "source": h.source_entity,
                "target": h.target_entity,
                "relation": h.proposed_relation,
                "confidence": round(h.confidence, 3),
                "accepted": h.accepted,
                "rationale": h.rationale,
            }
            for h in hypotheses
        ],
    }
