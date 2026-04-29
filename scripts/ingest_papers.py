"""
Bulk ArXiv paper ingestion script.
Usage: python scripts/ingest_papers.py --query "knowledge graph RAG" --max 20
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

# Allow running from repo root without installing
sys.path.insert(0, str(Path(__file__).parent.parent))

import arxiv
from anthropic import AsyncAnthropic
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

from evomap.core.graph import GraphEngine
from evomap.extraction.dedup import EntityDeduplicator
from evomap.extraction.entities import EntityExtractor
from evomap.extraction.relations import RelationExtractor
from evomap.ingestion.pdf import PDFIngestor


EMBED_DIM = 1024  # bge-m3


async def ensure_qdrant_collection(qdrant: AsyncQdrantClient, name: str) -> None:
    existing = [c.name for c in (await qdrant.get_collections()).collections]
    if name not in existing:
        await qdrant.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
        )
        print(f"  Created Qdrant collection: {name}")


async def ingest_paper(
    arxiv_id: str,
    graph: GraphEngine,
    qdrant: AsyncQdrantClient,
    embed_model: SentenceTransformer,
    extractor: EntityExtractor,
    rel_extractor: RelationExtractor,
    dedup: EntityDeduplicator,
) -> dict:
    ingestor = PDFIngestor()
    print(f"  Fetching arXiv:{arxiv_id}...")

    try:
        doc = await ingestor.ingest_arxiv(arxiv_id)
    except Exception as e:
        print(f"  ERROR fetching {arxiv_id}: {e}")
        return {"arxiv_id": arxiv_id, "status": "error", "error": str(e)}

    # Embed chunks and upsert to Qdrant
    embeddings = embed_model.encode(doc.chunks, normalize_embeddings=True, show_progress_bar=False)
    points = [
        PointStruct(
            id=hash(f"{doc.doc_id}_{i}") % (2**63),
            vector=emb.tolist(),
            payload={"doc_id": doc.doc_id, "chunk_index": i, "text": chunk, "title": doc.title},
        )
        for i, (chunk, emb) in enumerate(zip(doc.chunks, embeddings))
    ]
    await qdrant.upsert(collection_name="evomap_chunks", points=points)

    # Extract entities
    full_text = " ".join(doc.chunks[:10])  # first 10 chunks to manage cost
    entities = await extractor.extract(full_text, source_id=doc.doc_id, use_llm=True)
    entities = dedup.deduplicate(entities)

    # Extract relations
    relations = await rel_extractor.extract(full_text, entities, source_id=doc.doc_id)

    # Write to graph
    for entity in entities:
        await graph.upsert_entity(entity)
    for relation in relations:
        await graph.upsert_relation(relation)

    result = {
        "arxiv_id": arxiv_id,
        "title": doc.title,
        "chunks": len(doc.chunks),
        "entities": len(entities),
        "relations": len(relations),
        "status": "ok",
    }
    print(f"  ✓ {doc.title[:60]} — {len(entities)} entities, {len(relations)} relations")
    return result


async def main(query: str, max_results: int, sort_by_date: bool) -> None:
    # Load models
    print("Loading embedding model (bge-m3)...")
    embed_model = SentenceTransformer(os.getenv("EMBED_MODEL", "BAAI/bge-m3"))

    # Connect to services
    graph = GraphEngine(
        uri=os.environ["NEO4J_URI"],
        user=os.environ["NEO4J_USER"],
        password=os.environ["NEO4J_PASSWORD"],
    )
    await graph.init_schema()

    qdrant = AsyncQdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    await ensure_qdrant_collection(qdrant, "evomap_chunks")
    await ensure_qdrant_collection(qdrant, "evomap_entities")

    llm = AsyncAnthropic()
    extractor = EntityExtractor(anthropic_client=llm)
    rel_extractor = RelationExtractor(llm=llm)
    dedup = EntityDeduplicator()

    # Search ArXiv
    print(f"\nSearching ArXiv: '{query}' (max {max_results} results)...")
    client = arxiv.Client()
    sort = arxiv.SortCriterion.SubmittedDate if sort_by_date else arxiv.SortCriterion.Relevance
    search = arxiv.Search(query=query, max_results=max_results, sort_by=sort)
    paper_ids = [r.entry_id.split("/")[-1] for r in client.results(search)]
    print(f"Found {len(paper_ids)} papers\n")

    results = []
    for arxiv_id in paper_ids:
        result = await ingest_paper(
            arxiv_id, graph, qdrant, embed_model, extractor, rel_extractor, dedup
        )
        results.append(result)

    await graph.close()

    # Summary
    ok = [r for r in results if r["status"] == "ok"]
    total_entities = sum(r.get("entities", 0) for r in ok)
    total_relations = sum(r.get("relations", 0) for r in ok)
    print(f"\n{'='*50}")
    print(f"Ingested {len(ok)}/{len(results)} papers")
    print(f"Total entities extracted: {total_entities}")
    print(f"Total relations extracted: {total_relations}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bulk ArXiv ingestion for evomap")
    parser.add_argument("--query", default="knowledge graph retrieval augmented generation", help="ArXiv search query")
    parser.add_argument("--max", type=int, default=10, dest="max_results", help="Max papers to ingest")
    parser.add_argument("--by-date", action="store_true", help="Sort by submission date instead of relevance")
    args = parser.parse_args()

    # Load .env if present
    from pathlib import Path
    env_file = Path(__file__).parent.parent / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip())

    asyncio.run(main(args.query, args.max_results, args.by_date))
