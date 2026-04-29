"""
Airflow DAGs for evomap ingestion pipeline.

DAGs:
  evomap_arxiv_ingest   — daily, ingests new ArXiv papers on configured topics
  evomap_conv_ingest    — hourly, ingests new conversation files from /home/server/conversations/
  evomap_insight_cycle  — daily at night, runs multi-agent insight generation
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


@dag(
    dag_id="evomap_arxiv_ingest",
    default_args=DEFAULT_ARGS,
    schedule="0 8 * * *",  # 08:00 daily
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
        """Ingest a single paper: chunk → embed → extract → upsert to graph."""
        import asyncio
        import os
        from evomap.ingestion.pdf import PDFIngestor
        from evomap.extraction.entities import EntityExtractor
        from evomap.core.graph import GraphEngine
        from qdrant_client import QdrantClient
        from qdrant_client.models import PointStruct
        from anthropic import AsyncAnthropic
        from sentence_transformers import SentenceTransformer

        async def _run():
            ingestor = PDFIngestor()
            doc = await ingestor.ingest_arxiv(arxiv_id)

            embed_model = SentenceTransformer(os.getenv("EMBED_MODEL", "BAAI/bge-m3"))
            qdrant = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
            graph = GraphEngine(
                uri=os.environ["NEO4J_URI"],
                user=os.environ["NEO4J_USER"],
                password=os.environ["NEO4J_PASSWORD"],
            )
            llm = AsyncAnthropic()
            extractor = EntityExtractor(anthropic_client=llm)

            # Embed and store chunks in Qdrant
            embeddings = embed_model.encode(doc.chunks, normalize_embeddings=True)
            points = [
                PointStruct(
                    id=i,
                    vector=emb.tolist(),
                    payload={"doc_id": doc.doc_id, "chunk_index": i, "text": chunk},
                )
                for i, (chunk, emb) in enumerate(zip(doc.chunks, embeddings))
            ]
            qdrant.upsert(collection_name="evomap_chunks", points=points)

            # Extract entities from full text and upsert to Neo4j
            full_text = " ".join(doc.chunks)
            entities = await extractor.extract(full_text, source_id=doc.doc_id)
            for entity in entities:
                await graph.upsert_entity(entity)

            await graph.close()
            return {"doc_id": doc.doc_id, "entities": len(entities), "chunks": len(doc.chunks)}

        return asyncio.run(_run())

    # Fan-out: fetch papers for each topic, then ingest each paper
    for topic in ARXIV_TOPICS:
        paper_ids = fetch_papers(topic)
        ingest_paper.expand(arxiv_id=paper_ids)


@dag(
    dag_id="evomap_conv_ingest",
    default_args=DEFAULT_ARGS,
    schedule="0 * * * *",  # hourly
    start_date=datetime(2026, 4, 1),
    catchup=False,
    tags=["evomap", "conversations"],
)
def conversation_ingest_dag():
    @task()
    def get_new_conversations() -> list[str]:
        """Find conversation files modified in the last 2 hours."""
        import os
        import time
        conv_dir = Variable.get("CONVERSATION_DIR", "/home/server/conversations")
        cutoff = time.time() - 7200
        return [
            str(p) for p in __import__("pathlib").Path(conv_dir).glob("*.md")
            if p.stat().st_mtime > cutoff
        ]

    @task()
    def ingest_conversation(path: str) -> dict:
        import asyncio
        import os
        from pathlib import Path
        from evomap.ingestion.conversation import ConversationIngestor
        from evomap.extraction.entities import EntityExtractor
        from evomap.core.graph import GraphEngine
        from anthropic import AsyncAnthropic

        async def _run():
            ingestor = ConversationIngestor()
            doc = ingestor.ingest_file(Path(path))

            graph = GraphEngine(
                uri=os.environ["NEO4J_URI"],
                user=os.environ["NEO4J_USER"],
                password=os.environ["NEO4J_PASSWORD"],
            )
            llm = AsyncAnthropic()
            extractor = EntityExtractor(anthropic_client=llm)

            full_text = " ".join(doc.chunks)
            entities = await extractor.extract(full_text, source_id=doc.doc_id, use_llm=True)
            for entity in entities:
                await graph.upsert_entity(entity)

            await graph.close()
            return {"doc_id": doc.doc_id, "entities": len(entities)}

        return asyncio.run(_run())

    conv_paths = get_new_conversations()
    ingest_conversation.expand(path=conv_paths)


arxiv_ingest_dag()
conversation_ingest_dag()
