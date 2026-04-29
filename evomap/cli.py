"""evomap CLI — typer-based command line interface."""

from __future__ import annotations

import asyncio
import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(name="evomap", help="Evolutionary Knowledge Graph for LLM Agents")
console = Console()


@app.command()
def init(
    neo4j_uri: str = typer.Option("bolt://localhost:7687", envvar="NEO4J_URI"),
    neo4j_user: str = typer.Option("neo4j", envvar="NEO4J_USER"),
    neo4j_password: str = typer.Option(..., envvar="NEO4J_PASSWORD", prompt=True, hide_input=True),
):
    """Initialize the knowledge graph schema in Neo4j."""
    from .core.graph import GraphEngine

    async def _run():
        g = GraphEngine(neo4j_uri, neo4j_user, neo4j_password)
        await g.init_schema()
        await g.close()

    asyncio.run(_run())
    console.print("[green]Graph schema initialized.[/green]")


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query"),
    top_k: int = typer.Option(10, "--top-k", "-k"),
    hops: int = typer.Option(1, "--hops"),
):
    """Hybrid search over the knowledge graph."""
    import os
    from .core.graph import GraphEngine
    from .search.hybrid import HybridSearchEngine, SearchConfig
    from qdrant_client import AsyncQdrantClient
    from sentence_transformers import SentenceTransformer

    async def _run():
        model = SentenceTransformer(os.getenv("EMBED_MODEL", "BAAI/bge-m3"))
        embed_fn = lambda t: model.encode(t, normalize_embeddings=True).tolist()  # noqa: E731
        g = GraphEngine(
            os.environ["NEO4J_URI"], os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]
        )
        qdrant = AsyncQdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
        engine = HybridSearchEngine(qdrant=qdrant, graph=g, embed_fn=embed_fn)
        results = await engine.search(query, SearchConfig(top_k=top_k, graph_hops=hops))
        await g.close()
        return results

    results = asyncio.run(_run())

    table = Table(title=f"Results for: {query}")
    table.add_column("Rank", style="cyan", width=5)
    table.add_column("Entity", style="bold")
    table.add_column("Type")
    table.add_column("Score", justify="right")
    table.add_column("Description")

    for i, r in enumerate(results, 1):
        table.add_row(
            str(i),
            r.name,
            r.entity_type,
            f"{r.rrf_score:.4f}",
            r.description[:80] + "..." if len(r.description) > 80 else r.description,
        )

    console.print(table)


@app.command()
def ingest(
    source: str = typer.Option(..., "--source", "-s", help="arxiv:<id> or file:<path>"),
):
    """Ingest a document into the knowledge graph."""
    import os
    import asyncio
    from .ingestion.pdf import PDFIngestor
    from .extraction.entities import EntityExtractor
    from .core.graph import GraphEngine
    from anthropic import AsyncAnthropic

    async def _run():
        ingestor = PDFIngestor()
        llm = AsyncAnthropic()
        g = GraphEngine(
            os.environ["NEO4J_URI"], os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]
        )
        extractor = EntityExtractor(anthropic_client=llm)

        if source.startswith("arxiv:"):
            arxiv_id = source[len("arxiv:"):]
            console.print(f"Fetching arXiv:{arxiv_id}...")
            doc = await ingestor.ingest_arxiv(arxiv_id)
        else:
            from pathlib import Path
            doc = ingestor.ingest_file(Path(source.removeprefix("file:")))

        full_text = " ".join(doc.chunks)
        console.print(f"Extracting entities from {len(doc.chunks)} chunks...")
        entities = await extractor.extract(full_text, source_id=doc.doc_id)
        for entity in entities:
            await g.upsert_entity(entity)
        await g.close()
        return len(entities), len(doc.chunks)

    n_entities, n_chunks = asyncio.run(_run())
    console.print(f"[green]Done:[/green] {n_entities} entities from {n_chunks} chunks")


@app.command("mcp")
def mcp_serve():
    """Start the MCP server for Claude integration."""
    import asyncio
    from .mcp.server import main
    asyncio.run(main())


@app.command()
def stats():
    """Show knowledge graph statistics."""
    import os
    from .core.graph import GraphEngine

    async def _run():
        g = GraphEngine(
            os.environ["NEO4J_URI"], os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]
        )
        s = await g.graph_stats()
        await g.close()
        return s

    s = asyncio.run(_run())
    console.print(f"Active entities: [bold]{s.get('active_entities', 0)}[/bold]")
    console.print(f"Total relations: [bold]{s.get('total_relations', 0)}[/bold]")
