"""
MCP server — exposes evomap as Claude tools via the Model Context Protocol.

Tools:
  evomap_search       — hybrid search over the knowledge graph
  evomap_get_entity   — fetch entity details + neighbors
  evomap_traverse     — graph traversal from a seed entity
  evomap_add_insight  — write an LLM-generated insight back to the graph
  evomap_stats        — graph health summary
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from ..core.graph import GraphEngine
from ..search.hybrid import HybridSearchEngine, SearchConfig

_graph: GraphEngine | None = None
_search: HybridSearchEngine | None = None


@asynccontextmanager
async def lifespan(server: Server) -> AsyncIterator[None]:
    global _graph, _search

    from qdrant_client import AsyncQdrantClient
    from sentence_transformers import SentenceTransformer
    from anthropic import AsyncAnthropic

    model = SentenceTransformer(os.getenv("EMBED_MODEL", "BAAI/bge-m3"))
    embed_fn = lambda text: model.encode(text, normalize_embeddings=True).tolist()  # noqa: E731

    _graph = GraphEngine(
        uri=os.environ["NEO4J_URI"],
        user=os.environ["NEO4J_USER"],
        password=os.environ["NEO4J_PASSWORD"],
    )
    qdrant = AsyncQdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    _search = HybridSearchEngine(qdrant=qdrant, graph=_graph, embed_fn=embed_fn)

    yield

    await _graph.close()


app = Server("evomap", lifespan=lifespan)


@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="evomap_search",
            description=(
                "Hybrid semantic + keyword + graph search over the evomap knowledge graph. "
                "Returns ranked entities with descriptions and structural context."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural language search query"},
                    "top_k": {"type": "integer", "default": 10, "description": "Number of results"},
                    "graph_hops": {"type": "integer", "default": 1, "description": "Graph expansion depth"},
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="evomap_get_entity",
            description="Fetch detailed information about a specific entity and its direct neighbors.",
            inputSchema={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Entity name to look up"},
                },
                "required": ["name"],
            },
        ),
        Tool(
            name="evomap_traverse",
            description="Traverse the knowledge graph from a seed entity, following relationship edges.",
            inputSchema={
                "type": "object",
                "properties": {
                    "seed_entity": {"type": "string"},
                    "max_hops": {"type": "integer", "default": 2},
                    "min_confidence": {"type": "number", "default": 0.5},
                },
                "required": ["seed_entity"],
            },
        ),
        Tool(
            name="evomap_add_insight",
            description="Write an LLM-generated insight or connection back into the knowledge graph.",
            inputSchema={
                "type": "object",
                "properties": {
                    "source_entity": {"type": "string"},
                    "target_entity": {"type": "string"},
                    "insight_text": {"type": "string", "description": "The insight to record"},
                    "confidence": {"type": "number", "default": 0.8},
                },
                "required": ["source_entity", "target_entity", "insight_text"],
            },
        ),
        Tool(
            name="evomap_stats",
            description="Return current knowledge graph statistics: entity count, edge count, coverage.",
            inputSchema={"type": "object", "properties": {}},
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    assert _search is not None and _graph is not None

    if name == "evomap_search":
        cfg = SearchConfig(
            top_k=arguments.get("top_k", 10),
            graph_hops=arguments.get("graph_hops", 1),
        )
        results = await _search.search(arguments["query"], cfg)
        output = "\n".join(
            f"[{i+1}] {r.name} ({r.entity_type}) — {r.description[:120]}"
            f"\n     Score: {r.rrf_score:.4f}, Hop: {r.graph_hop}"
            for i, r in enumerate(results)
        )
        return [TextContent(type="text", text=output or "No results found.")]

    elif name == "evomap_get_entity":
        hits = await _graph.find_by_name(arguments["name"], limit=1)
        if not hits:
            return [TextContent(type="text", text=f"Entity '{arguments['name']}' not found.")]
        entity = hits[0]
        neighbors = await _graph.k_hop_neighbors([entity["id"]], k=1)
        neighbor_text = "\n".join(f"  - {n['name']} ({n['entity_type']})" for n in neighbors[:10])
        output = (
            f"**{entity['name']}** ({entity['entity_type']})\n"
            f"{entity.get('description', 'No description.')}\n\n"
            f"Neighbors:\n{neighbor_text}"
        )
        return [TextContent(type="text", text=output)]

    elif name == "evomap_traverse":
        hits = await _graph.find_by_name(arguments["seed_entity"], limit=1)
        if not hits:
            return [TextContent(type="text", text="Seed entity not found.")]
        neighbors = await _graph.k_hop_neighbors(
            [hits[0]["id"]],
            k=arguments.get("max_hops", 2),
            min_confidence=arguments.get("min_confidence", 0.5),
        )
        lines = [f"Traversal from '{arguments['seed_entity']}':"]
        for n in neighbors[:20]:
            lines.append(f"  hop={n['hop']} | {n['name']} ({n['entity_type']})")
        return [TextContent(type="text", text="\n".join(lines))]

    elif name == "evomap_stats":
        stats = await _graph.graph_stats()
        output = (
            f"Knowledge Graph Stats:\n"
            f"  Active entities: {stats.get('active_entities', 0)}\n"
            f"  Total relations: {stats.get('total_relations', 0)}\n"
        )
        return [TextContent(type="text", text=output)]

    return [TextContent(type="text", text=f"Unknown tool: {name}")]


async def main() -> None:
    async with stdio_server() as streams:
        await app.run(*streams, app.create_initialization_options())


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
