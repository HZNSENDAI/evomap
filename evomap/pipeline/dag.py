"""
Airflow DAGs for evomap ingestion pipeline.

DAGs:
  evomap_arxiv_ingest   — daily, ingests new ArXiv papers on configured topics
  evomap_conv_ingest    — hourly, ingests new conversation files
  evomap_insight_cycle  — daily at night, runs multi-agent insight generation

LLM routing (via LLMLayerConfig.from_env()):
  Extraction  → EXTRACTION_LLM_BACKEND  (default: ollama / gemma3:27b)
  Synthesis   → SYNTHESIS_LLM_BACKEND   (default: deepseek / deepseek-chat)
  Insight     → INSIGHT_LLM_BACKEND     (default: anthropic / claude-sonnet-4-6)
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.decorators import dag, task
from airflow.models import Variable


DEFAULT_ARGS = {
    "owner": "evomap",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}

ARXIV_TOPICS = [
    "knowledge graph LLM retrieval",
    "graph neural network reasoning",
    "retrieval augmented generation",
    "multi-agent LLM system",
    "memory system language model",
]

# BAAI/bge-m3 produces 1024-dimensional vectors
EMBED_DIM = 1024


def _ensure_qdrant_collections(qdrant_url: str) -> None:
    """Create evomap_chunks and evomap_entities collections if they don't exist."""
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams

    client = QdrantClient(url=qdrant_url)
    existing = {c.name for c in client.get_collections().collections}

    for name in ("evomap_chunks", "evomap_entities"):
        if name not in existing:
            client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
            )


def _upsert_entities_to_qdrant(entities, embed_model, qdrant_client) -> int:
    """
    Embed entities (name + description) and upsert into evomap_entities.
    Returns count of points written.
    """
    from qdrant_client.models import PointStruct

    if not entities:
        return 0

    texts = [
        f"{e.name}. {e.description}" if e.description else e.name
        for e in entities
    ]
    embeddings = embed_model.encode(texts, normalize_embeddings=True)

    points = [
        PointStruct(
            id=str(e.id),   # entity UUID → stable Qdrant point ID, enables idempotent upsert
            vector=emb.tolist(),
            payload={
                "entity_id": str(e.id),
                "name": e.name,
                "description": e.description,
                "entity_type": e.entity_type.value,
                "importance": e.importance,
                "source_ids": e.source_ids,
            },
        )
        for e, emb in zip(entities, embeddings)
    ]
    qdrant_client.upsert(collection_name="evomap_entities", points=points)
    return len(points)


@dag(
    dag_id="evomap_arxiv_ingest",
    default_args=DEFAULT_ARGS,
    schedule="0 8 * * *",
    start_date=datetime(2026, 4, 1),
    catchup=False,
    tags=["evomap", "ingestion"],
)
def arxiv_ingest_dag():
    @task()
    def fetch_papers(topic: str) -> list[str]:
        import arxiv
        client = arxiv.Client()
        search = arxiv.Search(
            query=topic,
            max_results=10,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )
        return [r.entry_id.split("/")[-1] for r in client.results(search)]

    @task()
    def ingest_paper(arxiv_id: str) -> dict:
        """Chunk → embed chunks → extract entities → embed entities → upsert both."""
        import asyncio
        import os
        from qdrant_client import QdrantClient
        from qdrant_client.models import PointStruct
        from sentence_transformers import SentenceTransformer

        from evomap.ingestion.pdf import PDFIngestor
        from evomap.extraction.entities import EntityExtractor
        from evomap.core.graph import GraphEngine
        from evomap.llm.config import from_env as llm_from_env

        async def _run():
            qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
            _ensure_qdrant_collections(qdrant_url)

            ingestor = PDFIngestor()
            doc = await ingestor.ingest_arxiv(arxiv_id)

            embed_model = SentenceTransformer(os.getenv("EMBED_MODEL", "BAAI/bge-m3"))
            qdrant = QdrantClient(url=qdrant_url)
            graph = GraphEngine(
                uri=os.environ["NEO4J_URI"],
                user=os.environ["NEO4J_USER"],
                password=os.environ["NEO4J_PASSWORD"],
            )

            # --- Layer 1: embed and store raw chunks ---
            chunk_embeddings = embed_model.encode(doc.chunks, normalize_embeddings=True)
            chunk_points = [
                PointStruct(
                    id=i,
                    vector=emb.tolist(),
                    payload={
                        "doc_id": doc.doc_id,
                        "chunk_index": i,
                        "text": chunk,
                        "source": doc.source,
                    },
                )
                for i, (chunk, emb) in enumerate(zip(doc.chunks, chunk_embeddings))
            ]
            qdrant.upsert(collection_name="evomap_chunks", points=chunk_points)

            # --- Layer 3: extract entities, upsert to Neo4j ---
            llm_cfg = llm_from_env()
            extractor = EntityExtractor(llm=llm_cfg.extraction)

            full_text = " ".join(doc.chunks)
            entities = await extractor.extract(full_text, source_id=doc.doc_id)

            for entity in entities:
                await graph.upsert_entity(entity)

            # --- Layer 3 ↔ Layer 1: embed entities, upsert to evomap_entities ---
            entity_count = _upsert_entities_to_qdrant(entities, embed_model, qdrant)

            await graph.close()
            return {
                "doc_id": doc.doc_id,
                "chunks": len(doc.chunks),
                "entities_extracted": len(entities),
                "entities_in_qdrant": entity_count,
            }

        return asyncio.run(_run())

    for topic in ARXIV_TOPICS:
        paper_ids = fetch_papers(topic)
        ingest_paper.expand(arxiv_id=paper_ids)


@dag(
    dag_id="evomap_conv_ingest",
    default_args=DEFAULT_ARGS,
    schedule="0 * * * *",
    start_date=datetime(2026, 4, 1),
    catchup=False,
    tags=["evomap", "conversations"],
)
def conversation_ingest_dag():
    @task()
    def get_new_conversations() -> list[str]:
        import time
        from pathlib import Path

        conv_dir = Variable.get("CONVERSATION_DIR", "/home/server/conversations")
        cutoff = time.time() - 7200
        return [
            str(p) for p in Path(conv_dir).glob("*.md")
            if p.stat().st_mtime > cutoff
        ]

    @task()
    def ingest_conversation(path: str) -> dict:
        import asyncio
        import os
        from pathlib import Path
        from qdrant_client import QdrantClient
        from sentence_transformers import SentenceTransformer

        from evomap.ingestion.conversation import ConversationIngestor
        from evomap.extraction.entities import EntityExtractor
        from evomap.core.graph import GraphEngine
        from evomap.llm.config import from_env as llm_from_env

        async def _run():
            qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
            _ensure_qdrant_collections(qdrant_url)

            ingestor = ConversationIngestor()
            doc = ingestor.ingest_file(Path(path))

            embed_model = SentenceTransformer(os.getenv("EMBED_MODEL", "BAAI/bge-m3"))
            qdrant = QdrantClient(url=qdrant_url)
            graph = GraphEngine(
                uri=os.environ["NEO4J_URI"],
                user=os.environ["NEO4J_USER"],
                password=os.environ["NEO4J_PASSWORD"],
            )

            llm_cfg = llm_from_env()
            extractor = EntityExtractor(llm=llm_cfg.extraction)

            full_text = " ".join(doc.chunks)
            entities = await extractor.extract(full_text, source_id=doc.doc_id, use_llm=True)

            for entity in entities:
                await graph.upsert_entity(entity)

            entity_count = _upsert_entities_to_qdrant(entities, embed_model, qdrant)

            await graph.close()
            return {
                "doc_id": doc.doc_id,
                "entities_extracted": len(entities),
                "entities_in_qdrant": entity_count,
            }

        return asyncio.run(_run())

    conv_paths = get_new_conversations()
    ingest_conversation.expand(path=conv_paths)


@dag(
    dag_id="evomap_insight_cycle",
    default_args=DEFAULT_ARGS,
    schedule="0 2 * * *",   # 02:00 daily
    start_date=datetime(2026, 4, 1),
    catchup=False,
    tags=["evomap", "insights"],
)
def insight_cycle_dag():
    """
    Nightly insight generation: connect newly ingested entities to existing graph.
    Uses the high-level LLM provider (INSIGHT_LLM_BACKEND) for reasoning quality.
    """

    @task()
    def run_insight_cycle(cluster_a: str, cluster_b: str) -> dict:
        import asyncio
        import os
        from qdrant_client import AsyncQdrantClient
        from sentence_transformers import SentenceTransformer

        from evomap.core.graph import GraphEngine
        from evomap.search.hybrid import HybridSearchEngine
        from evomap.agents.insight import InsightOrchestrator
        from evomap.llm.config import from_env as llm_from_env

        async def _run():
            embed_model = SentenceTransformer(os.getenv("EMBED_MODEL", "BAAI/bge-m3"))
            embed_fn = lambda t: embed_model.encode(t, normalize_embeddings=True).tolist()  # noqa: E731

            graph = GraphEngine(
                uri=os.environ["NEO4J_URI"],
                user=os.environ["NEO4J_USER"],
                password=os.environ["NEO4J_PASSWORD"],
            )
            qdrant = AsyncQdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
            search = HybridSearchEngine(qdrant=qdrant, graph=graph, embed_fn=embed_fn)

            llm_cfg = llm_from_env()
            orchestrator = InsightOrchestrator(
                graph=graph, search=search, llm=llm_cfg.insight
            )

            results = await orchestrator.run_insight_cycle(cluster_a, cluster_b)
            await graph.close()
            return {
                "cluster_a": cluster_a,
                "cluster_b": cluster_b,
                "hypotheses": len(results),
                "accepted": sum(1 for h in results if h.accepted),
            }

        return asyncio.run(_run())

    # Default topic pairs — override via Airflow Variables if needed
    topic_pairs = [
        ("retrieval augmented generation", "knowledge graph"),
        ("transformer attention", "graph neural network"),
        ("multi-agent system", "memory consolidation"),
    ]
    for a, b in topic_pairs:
        run_insight_cycle(cluster_a=a, cluster_b=b)


arxiv_ingest_dag()
conversation_ingest_dag()
insight_cycle_dag()
