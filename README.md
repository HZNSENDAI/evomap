# evomap — Evolutionary Knowledge Graph for LLM Agents

> A production-grade system for building, evolving, and querying knowledge graphs — purpose-built as a memory and search backbone for large language model agents.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

---

## What is evomap?

evomap answers a specific problem: **LLM agents forget, contradict themselves, and cannot reason over time-evolving knowledge.**

Most RAG systems treat knowledge as static — retrieve and generate. evomap treats knowledge as a living graph:

- **Entities evolve** — a concept changes meaning as new papers, conversations, and events reference it
- **Relationships decay or strengthen** — temporal edges with confidence scores that update via agent interaction
- **Retrieval is graph-aware** — hybrid search (BM25 + dense vectors) fused with graph traversal gives agents *structural context*, not just textual similarity
- **Agents write back** — LLM-generated insights and inferences become first-class nodes with provenance tracking

This makes evomap the difference between an agent that *looks things up* and one that *knows things*.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    LLM Agent Layer                       │
│   Claude / GPT-4o via MCP tools or Python SDK           │
└───────────────────┬─────────────────────────────────────┘
                    │  search / write / traverse
┌───────────────────▼─────────────────────────────────────┐
│                 evomap Core API (FastAPI)                 │
│  /search  /entity  /traverse  /ingest  /insight         │
└──────┬──────────────────────┬──────────────────┬────────┘
       │                      │                  │
┌──────▼──────┐  ┌────────────▼───────┐  ┌──────▼──────┐
│  Graph DB   │  │   Vector Store     │  │  Doc Store  │
│  Neo4j      │  │   Qdrant (HNSW)    │  │  PostgreSQL │
│  (Cypher)   │  │   + BM25 (tantivy) │  │  (chunks)   │
└──────┬──────┘  └────────────┬───────┘  └──────┬──────┘
       └──────────────────────┴──────────────────┘
                    │ fused by RRF reranking
┌───────────────────▼─────────────────────────────────────┐
│               Ingestion & Evolution Pipeline             │
│  Airflow DAGs: PDF → chunk → embed → extract → merge    │
│  Temporal versioning: all mutations append, never delete │
└─────────────────────────────────────────────────────────┘
```

### Core Design Principles

| Principle | Implementation |
|-----------|---------------|
| **Temporal immutability** | Graph mutations are append-only with `valid_from`/`valid_to` timestamps |
| **Provenance-first** | Every node/edge carries `source_id`, `confidence`, `created_by` |
| **Agent-writable** | LLM inferences stored as `type=INFERRED` nodes, separable from ground truth |
| **Multi-hop search** | Graph traversal extends vector retrieval up to K hops without extra LLM calls |
| **Observable by default** | OpenTelemetry spans on every retrieval path; Prometheus metrics on graph health |

---

## Components

### 1. Knowledge Graph Engine (`evomap/core/`)
Neo4j-backed graph with Pydantic schemas. Supports entity merging (deduplication via embedding similarity + string normalization), temporal edge versioning, and community detection (Louvain) for topic clustering.

### 2. Ingestion Pipeline (`evomap/ingestion/`, `evomap/pipeline/`)
Airflow DAGs for:
- **ArXiv/PDF papers** — chunk → embed → NER → co-reference → merge into graph
- **Claude conversations** — extract entities and insights from saved sessions
- **Web crawl** — incremental crawl with change detection

### 3. Extraction Engine (`evomap/extraction/`)
Two-pass extraction:
1. **Fast pass**: spaCy NER + rule-based patterns (no LLM cost)
2. **Deep pass**: LLM-based relationship extraction for complex co-occurrences

Deduplication uses embedding cosine similarity + edit distance, with merge confidence scoring.

### 4. Hybrid Search (`evomap/search/`)
- Dense retrieval: Qdrant HNSW with `BAAI/bge-m3` embeddings
- Sparse retrieval: BM25 via tantivy bindings
- Fusion: Reciprocal Rank Fusion (RRF) with tunable α
- Graph extension: post-retrieval K-hop expansion via Neo4j
- Reranking: cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)

### 5. Memory System (`evomap/memory/`)
Episodic + semantic memory separation with importance-weighted consolidation. Implements a simplified spaced-repetition decay curve so high-importance nodes resist forgetting while stale nodes get marked for revalidation by agents.

### 6. Agent Insight Engine (`evomap/agents/`)
Multi-agent pipeline (orchestrator + specialist):
- **HypothesisAgent**: proposes missing relationships between clusters
- **ValidationAgent**: retrieves evidence and scores the hypothesis
- **SynthesisAgent**: writes accepted inferences back to graph with provenance

### 7. MCP Server (`evomap/mcp/`)
Claude Code / Claude Desktop integration. Exposes `search`, `get_entity`, `traverse`, `add_insight`, and `graph_stats` as MCP tools.

---

## Quickstart

```bash
# Clone and install
git clone https://github.com/YOUR_USERNAME/evomap
cd evomap
pip install -e ".[dev]"

# Start infrastructure
docker compose up -d  # Neo4j + Qdrant + PostgreSQL + Airflow

# Initialize the graph schema
evomap init

# Ingest ArXiv papers on a topic
evomap ingest arxiv --query "knowledge graph LLM" --max-results 50

# Run hybrid search
evomap search "how do knowledge graphs improve LLM reasoning?"

# Start MCP server for Claude integration
evomap mcp serve
```

---

## Project Milestones

| Milestone | Target | Status |
|-----------|--------|--------|
| M1: Core graph schema + Neo4j integration | Week 1 | 🔄 In Progress |
| M2: Ingestion pipeline (PDF + conversations) | Week 1-2 | ⏳ Planned |
| M3: Hybrid search layer (BM25 + dense + RRF) | Week 2 | ⏳ Planned |
| M4: LLM extraction pipeline | Week 2-3 | ⏳ Planned |
| M5: Agent insight generation loop | Week 3 | ⏳ Planned |
| M6: MCP server + Claude integration | Week 3 | ⏳ Planned |
| M7: Temporal evolution tracking | Week 4 | ⏳ Planned |
| M8: Production deployment (Docker + monitoring) | Week 4 | ⏳ Planned |

---

## Benchmarks

Performance targets on a mid-size knowledge graph (100K nodes, 500K edges):

| Operation | Target P50 | Target P99 |
|-----------|-----------|-----------|
| Hybrid search (top-10) | < 120ms | < 400ms |
| K-hop graph traversal (K=2) | < 50ms | < 200ms |
| Entity extraction (1 page) | < 800ms | < 2s |
| Full ingest (50-page PDF) | < 30s | < 90s |

---

## Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| Graph DB | Neo4j 5.x | Cypher expressiveness, APOC library, native graph algorithms |
| Vector store | Qdrant | Payload filtering, named vectors (multi-embedding), Rust perf |
| Sparse index | Tantivy / Elasticsearch | BM25 with custom analyzers for technical vocabulary |
| Doc store | PostgreSQL 16 + pgvector | ACID for provenance, pgvector for fallback similarity |
| Orchestration | Apache Airflow 2.9 | DAG lineage, retry semantics, sensor-based triggering |
| Serving | FastAPI + uvicorn | Async-first, OpenTelemetry middleware |
| Embeddings | BAAI/bge-m3 | Multilingual, 8192 token context, strong on technical text |
| Reranker | cross-encoder/ms-marco | Latency-quality tradeoff for production |
| Monitoring | Prometheus + Grafana | Standard ML platform stack |

---

## Relation to MemPalace

evomap is complementary to [MemPalace](https://github.com/mempalace/mempalace):

- **MemPalace** = personal episodic memory for AI conversations (Zettelkasten-inspired, ChromaDB)
- **evomap** = domain knowledge graph for structured reasoning (temporal, multi-source, multi-agent)

evomap can ingest MemPalace diary exports as a source, creating a bridge between personal memory and structured knowledge.

---

## Contributing

See [CONTRIBUTING.md](docs/CONTRIBUTING.md). PRs welcome — especially for new ingestor plugins and alternative vector backends.

---

## License

MIT
