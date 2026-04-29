# evomap — Project Context for Claude Code

## What this project is

**evomap** is an evolutionary knowledge graph system serving as the memory and search backbone for LLM agents. It was built as the central portfolio project for a 1-month ML Data Engineering intensive study plan (started 2026-04-29).

The user has a Master's-level mathematics background, strong theory and coding ability, and is preparing for an ML Data Engineering role. They prefer technically dense responses at research/engineering depth.

## Project location

```
/home/server/evomap/
```

## Current status (as of 2026-04-29)

Initial commit `67aaa28` on `main` — all core modules scaffolded and working as a coherent skeleton. **No infrastructure is running yet** — Neo4j, Qdrant, PostgreSQL, and Airflow all need to be started via Docker Compose before any end-to-end testing.

### What's built (49 files, 4052 lines)

| Module | File | Status |
|--------|------|--------|
| Graph engine | `evomap/core/graph.py` | Scaffolded — needs real Neo4j to test |
| Schema | `evomap/core/schema.py` | Complete |
| Temporal evolution | `evomap/core/evolution.py` | Scaffolded |
| Entity extraction | `evomap/extraction/entities.py` | Two-pass: spaCy + Claude Haiku |
| Relation extraction | `evomap/extraction/relations.py` | Co-occurrence + LLM |
| Deduplication | `evomap/extraction/dedup.py` | Blocking + cosine + edit distance |
| Hybrid search | `evomap/search/hybrid.py` | BM25 + dense → RRF → K-hop graph |
| Memory consolidation | `evomap/memory/consolidation.py` | Working memory + importance decay |
| Insight agents | `evomap/agents/insight.py` | Hypothesis → Validate → Synthesize |
| MCP server | `evomap/mcp/server.py` | 5 Claude tools wired up |
| PDF ingestion | `evomap/ingestion/pdf.py` | ArXiv + local PDF |
| Conversation ingestion | `evomap/ingestion/conversation.py` | Parses `/home/server/conversations/` |
| Airflow DAGs | `evomap/pipeline/dag.py` | ArXiv daily + conversation hourly |
| FastAPI | `evomap/api/main.py` | `/search`, `/entity`, `/ingest`, `/insight`, `/stats` |
| CLI | `evomap/cli.py` | `evomap init/search/ingest/mcp/stats` |

### Infrastructure (Docker Compose)

```bash
docker compose up -d   # starts Neo4j + Qdrant + PostgreSQL + Prometheus + Grafana
```

Default credentials (dev only):
- Neo4j: `neo4j` / `evomap_dev` → bolt://localhost:7687, browser at http://localhost:7474
- Qdrant: http://localhost:6333
- PostgreSQL: `evomap` / `evomap_dev` → localhost:5432/evomap
- Grafana: http://localhost:3000 (admin / evomap)

### Environment

Copy `.env.example` to `.env` and fill in `ANTHROPIC_API_KEY` and passwords.

```bash
cp .env.example .env
```

## Study plan milestones

Full plan: `docs/STUDY_PLAN.md`

| Milestone | Description | Status |
|-----------|-------------|--------|
| M1 | Graph schema + Neo4j + ingestion pipeline skeleton | ✅ Scaffolded |
| M2 | Ingestion pipeline (PDF + conversations) running | ⏳ Next |
| M3 | Hybrid search (BM25 + dense + RRF) working end-to-end | ⏳ Planned |
| M4 | LLM extraction pipeline with real data | ⏳ Planned |
| M5 | Multi-agent insight generation loop | ⏳ Planned |
| M6 | MCP server + Claude integration live | ⏳ Planned |
| M7 | Temporal evolution tracking | ⏳ Planned |
| M8 | Production deployment + monitoring | ⏳ Planned |

## Next concrete steps

1. **Start infrastructure**: `docker compose up -d`
2. **Install dependencies**: `pip install -e ".[dev]"` + `python -m spacy download en_core_web_sm`
3. **Init graph schema**: `evomap init` (requires Neo4j running)
4. **First real ingest**: `evomap ingest --source "arxiv:2404.16130"` (GraphRAG paper)
5. **Run unit tests**: `pytest tests/unit/ -v`
6. **Run integration tests** (requires Docker services): `pytest tests/integration/ -v`

## Key architectural decisions (don't re-litigate these)

- **Append-only mutations**: entities have `valid_from`/`valid_to`, never hard-deleted
- **RRF over learned fusion**: no training data needed, generalizes better
- **spaCy pass 1 + LLM pass 2**: keeps extraction cost below $0.01/paper
- **Neo4j full-text index as BM25**: avoids separate Elasticsearch deployment
- **INFERRED entity type**: LLM-generated insights are separable from ground truth
- **MERGE_THRESHOLD = 0.88**: combined cosine+edit score for entity deduplication

## Conversation history

Previous conversation logs are in `/home/server/conversations/`. The `ConversationIngestor` at `evomap/ingestion/conversation.py` can ingest them into the knowledge graph — this is intentional, so past Claude sessions become part of the graph's knowledge.

## Related projects on this machine

- `/home/server/mempalace/` — personal episodic memory system (complementary to evomap)
- `/home/server/second_brain/` — Docker + PostgreSQL second brain setup
- `/home/server/DE_project/My_DE_Project/` — earlier DE pipeline practice project
