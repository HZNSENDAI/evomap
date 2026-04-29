# 1-Month ML Data Engineering Intensive — Study & Build Plan

**Target role:** ML Data Engineer  
**Core project:** evomap (this repo)  
**Study rhythm:** 8–10 hrs/day, 6 days/week

---

## Weekly Overview

| Week | Theme | evomap Milestone |
|------|-------|-----------------|
| 1 | Data Engineering Core + Knowledge Graph Foundations | M1: Graph schema + Neo4j + Ingestion pipeline skeleton |
| 2 | Vector Databases + Hybrid Search Architecture | M2–M3: Qdrant integration + BM25+dense fusion |
| 3 | LLM Agent Patterns + Memory Systems | M4–M6: Extraction pipeline + Agent insight loop + MCP server |
| 4 | Production Engineering + evomap Polish | M7–M8: Temporal evolution + Docker + Monitoring + GitHub ready |

---

## Week 1 — Data Engineering Core + KG Foundations

### Day 1 — Airflow Deep Dive
**Study (3h):** Airflow 2.x architecture — executor types (LocalExecutor vs CeleryExecutor), dynamic task mapping (`.expand()`), sensor patterns, XCom design patterns. Read: [Airflow 2.9 release notes](https://airflow.apache.org/docs/apache-airflow/2.9.0/release_notes.html), TaskFlow API docs.

**Build (5h):**
- [ ] Set up Airflow with Docker Compose (LocalExecutor)
- [ ] Write `evomap_arxiv_ingest` DAG skeleton with dynamic task mapping
- [ ] Add sensors: FileSensor for conversation dir, HttpSensor for ArXiv API
- [ ] Test with 5 real ArXiv papers on "knowledge graph RAG"

**Drill:** Explain the difference between XCom and Airflow Variables, and when each breaks.

---

### Day 2 — dbt + Data Modeling
**Study (3h):** dbt model types (incremental vs table vs view), snapshot strategy for slowly changing dimensions, generic tests, `ref()` dependency graph. Read: dbt best practices for ML feature tables.

**Build (5h):**
- [ ] Set up dbt project targeting PostgreSQL (evomap doc store)
- [ ] Write `stg_entities` → `int_entity_dedup` → `fct_entity_graph` model chain
- [ ] Add `unique` and `not_null` tests on entity `canonical_name`
- [ ] Write incremental model for `fct_document_chunks` (append-only)

**Key concept to internalize:** Why dbt snapshots use `dbt_valid_from`/`dbt_valid_to` — same pattern as evomap's temporal graph.

---

### Day 3 — Polars + Columnar Processing
**Study (2h):** Polars lazy API, scan_parquet, expression API, comparison with pandas (memory, speed). When to use Polars vs Spark.

**Build (4h):**
- [ ] Rewrite the entity deduplication logic in `extraction/dedup.py` using Polars
- [ ] Benchmark vs pandas on 100K simulated entity records
- [ ] Write Parquet export of graph entities for offline analysis

**Drill:** Profile memory usage of eager vs lazy Polars on a 1GB CSV.

---

### Day 4 — Neo4j + Cypher Mastery
**Study (3h):** Cypher query patterns — MERGE semantics (critical!), relationship direction, APOC procedures, graph algorithms (PageRank, Louvain, betweenness). Read: Neo4j graph data science library docs.

**Build (5h):**
- [ ] `evomap init` — implement full schema init with constraints + indexes
- [ ] Write Cypher for top-N entities by PageRank (surface the most-connected concepts)
- [ ] Implement Louvain community detection to auto-cluster entity topics
- [ ] Test `k_hop_neighbors` with 3-hop traversal on a 1000-node test graph

**Debug challenge:** Why does `MERGE (a)-[r:REL]->(b)` behave unexpectedly when `a` or `b` don't exist?

---

### Day 5 — Graph Algorithms + Entity Deduplication
**Study (2h):** Entity resolution literature — blocking strategies, similarity scoring, threshold tuning. Read: DeepMatcher paper (SIGMOD 2018).

**Build (5h):**
- [ ] Implement `extraction/dedup.py` — embedding cosine sim + edit distance hybrid scorer
- [ ] Add blocking by first token to avoid O(n²) comparisons
- [ ] Write the entity merge logic in Neo4j (when two canonical_names map to same entity)
- [ ] Benchmark deduplication precision/recall on a synthetic entity dataset

---

### Day 6 — Ingestion Pipeline Integration
**Build (8h) — integration day:**
- [ ] End-to-end test: ArXiv PDF → chunk → embed (bge-m3) → extract entities → Neo4j
- [ ] Hook up conversation ingestor to `/home/server/conversations/`
- [ ] Verify Airflow DAG runs successfully with real data
- [ ] Write 5 unit tests for chunking, canonicalization, entity schema validation

**Deliverable:** M1 complete — graph populated with 500+ entities from ArXiv papers.

---

## Week 2 — Vector Databases + Hybrid Search

### Day 8 — Qdrant Deep Dive
**Study (3h):** Qdrant architecture — collections, HNSW index tuning (`m`, `ef_construct`), payload indexing, named vectors (multi-embedding per document), sparse vectors API.

**Build (5h):**
- [ ] Create `evomap_entities` and `evomap_chunks` collections with payload indexes
- [ ] Implement named vectors: one embedding per entity (bge-m3), one for title only
- [ ] Test scalar quantization (INT8) for memory reduction — measure accuracy tradeoff
- [ ] Benchmark HNSW params: `m=16` vs `m=32` on 10K vectors

**Key insight to internalize:** Why HNSW is approximate and what the recall-latency tradeoff means for production.

---

### Day 9 — Embedding Model Selection
**Study (2h):** BGE-M3 paper, E5-large, Nomic-embed-text-v1.5 comparison. MTEB leaderboard interpretation. Domain-specific fine-tuning with sentence-transformers.

**Build (4h):**
- [ ] Benchmark bge-m3 vs all-MiniLM-L-6-v2 on a custom eval set of ML paper queries
- [ ] Build eval set: 50 queries + ground truth (manual annotation from ArXiv papers)
- [ ] Compute Recall@10 for each model
- [ ] Decision: which model goes into evomap? Document the reasoning.

**Deliverable:** Embedding benchmark notebook in `notebooks/02_embedding_benchmark.ipynb`

---

### Day 10 — BM25 + Sparse Retrieval
**Study (2h):** BM25 formula derivation (IDF weighting, term saturation). When sparse outperforms dense (exact technical terms, rare proper nouns). SPLADE as learned sparse.

**Build (4h):**
- [ ] Integrate Qdrant sparse vectors for BM25-style retrieval
- [ ] Alternatively: use Neo4j full-text index as BM25 backend (lower ops overhead)
- [ ] Compare Neo4j FTS vs Qdrant sparse on 200 test queries
- [ ] Document latency and recall differences

---

### Day 11 — RRF Fusion + Reranking
**Study (2h):** RRF derivation, α-tuning in hybrid search, cross-encoder reranker mechanics. ColBERT late interaction model.

**Build (5h):**
- [ ] Implement `HybridSearchEngine` with RRF fusion (already scaffolded in `search/hybrid.py`)
- [ ] Add cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- [ ] A/B test: RRF only vs RRF + reranker on the eval set
- [ ] Tune RRF k parameter (try k=20, 60, 120)

---

### Day 12 — Query Understanding + HyDE
**Study (2h):** HyDE (Hypothetical Document Embeddings) paper. Query decomposition strategies. Multi-query retrieval for robustness.

**Build (4h):**
- [ ] Implement HyDE wrapper for evomap: generate a hypothetical answer, embed it, search
- [ ] Compare HyDE vs direct query embedding on ambiguous queries
- [ ] Add query decomposition: break complex questions into sub-queries, merge results
- [ ] Eval: does HyDE improve Recall@10 on the eval set?

---

### Day 13 — GraphRAG Integration
**Study (2h):** Microsoft GraphRAG paper. Graph-enhanced retrieval vs pure vector RAG. Community summaries as retrieval units.

**Build (5h):**
- [ ] Implement the post-retrieval graph expansion in `HybridSearchEngine._merge_graph_results`
- [ ] Generate community summaries via Louvain clusters: run LLM over top-N entities per cluster
- [ ] Store summaries as special CONCEPT nodes with entity_type=INFERRED
- [ ] Test: does graph expansion improve answer quality on multi-hop questions?

---

### Day 14 — Search API + Observability
**Build (8h) — integration day:**
- [ ] Build FastAPI `/search` endpoint with OpenTelemetry spans
- [ ] Add Prometheus metrics: `search_latency_seconds`, `retrieval_recall`, `qdrant_query_count`
- [ ] Load test with Locust: 100 concurrent users, measure P95 latency
- [ ] Profile and optimize: async everywhere, batch embedding inference

**Deliverable:** M3 complete — hybrid search running with <200ms P95 on 10K entity graph.

---

## Week 3 — LLM Agent Patterns + Memory Systems

### Day 15 — Agent Memory Architecture
**Study (3h):** Survey: episodic/semantic/procedural/working memory in LLM agents. MemGPT paper. Letta architecture. How evomap's graph maps to semantic memory.

**Build (3h):**
- [ ] Implement `memory/consolidation.py` — importance-weighted decay (already scaffolded in `core/evolution.py`)
- [ ] Write working memory manager: sliding window of recent entities accessed by an agent session
- [ ] Design the "memory hierarchy": working (in-context) → semantic (graph) → episodic (conversation store)

---

### Day 16 — Spaced Repetition + Forgetting Curves
**Study (1h):** Ebbinghaus forgetting curve. Anki SM-2 algorithm. How to apply to knowledge graphs.

**Build (4h):**
- [ ] Implement `EvolutionTracker.apply_decay()` using exponential decay with configurable half-life
- [ ] Write a scheduler that runs decay weekly on all active entities
- [ ] Reinforce entities on access: `reinforce_entity()` boosts importance
- [ ] Visualize importance distribution over time in a notebook

---

### Day 17 — Multi-Hop Reasoning + KGQA
**Study (2h):** KGQA (Knowledge Graph Question Answering) approaches: SP-based (semantic parsing), IR-based (entity linking + path ranking). KGRAG paper.

**Build (5h):**
- [ ] Implement multi-hop query: decompose question → retrieve seed entities → traverse → synthesize answer
- [ ] Test on 20 multi-hop questions about ML papers in the graph
- [ ] Compare: flat RAG vs graph-augmented RAG answer quality (GPT-4o judge)
- [ ] Document where graph traversal adds value vs fails

---

### Day 18 — Self-RAG + Corrective RAG
**Study (2h):** Self-RAG paper. CRAG (Corrective RAG) paper. When to retrieve, what to retrieve, and how to verify retrieval quality.

**Build (4h):**
- [ ] Implement a simple Self-RAG loop: retrieve → grade relevance → re-retrieve if needed
- [ ] Add retrieval grading: LLM scores each retrieved chunk for relevance (0-2 scale)
- [ ] If all chunks score <1, trigger query reformulation and re-search
- [ ] Eval: does this reduce hallucination on factual KG questions?

---

### Day 19 — MCP Server + Claude Integration
**Build (8h) — integration day:**
- [ ] Complete `mcp/server.py` — all 5 tools working end-to-end
- [ ] Test with Claude Code: add evomap MCP server to `~/.claude/settings.json`
- [ ] Use Claude to search the knowledge graph, traverse paths, add insights
- [ ] Document the MCP config snippet for the README

**Deliverable:** M6 complete — evomap fully usable as a Claude tool.

---

### Day 20 — Multi-Agent Insight Generation
**Build (8h):**
- [ ] Complete `agents/insight.py` — full Hypothesis → Validate → Synthesize pipeline
- [ ] Run the insight cycle on two topic clusters: "knowledge graphs" vs "transformer architectures"
- [ ] Inspect generated inferences in Neo4j browser — are they sensible?
- [ ] Measure: how many accepted hypotheses per run? What's the acceptance rate?

**Deliverable:** M5 complete — insight engine producing and writing back to graph.

---

### Day 21 — Temporal Evolution Tracking
**Build (6h):**
- [ ] Complete `core/evolution.py` — decay, reinforce, drift detection
- [ ] Write a weekly Airflow DAG for evolution tracking
- [ ] Add Neo4j query: "show entities whose importance has dropped >50% this month"
- [ ] Visualize entity importance timeline in `notebooks/03_evolution.ipynb`

---

## Week 4 — Production Engineering

### Day 22 — Streaming Pipeline with Kafka (optional but high-signal)
**Study (2h):** Kafka producer/consumer model, exactly-once semantics, consumer groups. When to use Kafka vs polling in a DE pipeline.

**Build (4h):**
- [ ] Set up Kafka in Docker Compose
- [ ] Write a Kafka producer that streams new ArXiv papers as they're published
- [ ] Write a consumer that triggers the ingestion pipeline on new messages
- [ ] Compare: polling DAG vs event-driven consumer — latency and cost tradeoffs

---

### Day 23 — Feature Store Integration
**Study (2h):** Feast feature store concepts: entity, feature view, online/offline stores. Why feature stores matter for ML platforms.

**Build (4h):**
- [ ] Define entity features from the evomap graph: `entity_importance`, `degree_centrality`, `community_id`
- [ ] Set up Feast with Redis online store + Parquet offline store
- [ ] Write feature retrieval for downstream ML: "given entity name, get its graph features"
- [ ] Document how this bridges evomap to an ML training pipeline

---

### Day 24 — Monitoring Stack
**Build (6h):**
- [ ] Add Prometheus metrics to all evomap FastAPI endpoints
- [ ] Build Grafana dashboard: search latency P50/P95/P99, entity growth over time, retrieval recall
- [ ] Set up alerting: search P99 > 500ms triggers alert
- [ ] Add structured logging (structlog) with trace IDs

---

### Day 25 — Testing + CI/CD
**Build (6h):**
- [ ] Achieve 70%+ test coverage: write integration tests for graph + search + ingestion
- [ ] Add pytest fixtures for Neo4j + Qdrant test instances (testcontainers)
- [ ] Complete GitHub Actions CI workflow (lint + type-check + test)
- [ ] Add pre-commit hooks: ruff, mypy

---

### Day 26 — Performance Optimization
**Build (5h):**
- [ ] Profile the ingestion pipeline — find bottlenecks (LLM calls? embedding? graph writes?)
- [ ] Batch embedding inference: encode all chunks in one `model.encode()` call
- [ ] Async entity upserts: batch Neo4j writes instead of one-by-one
- [ ] Cache: Redis cache for hot search queries (TTL=60s)

---

### Day 27 — Documentation + Architecture Diagrams
**Build (4h):**
- [ ] Write `docs/architecture.md` with Mermaid diagrams of each component
- [ ] Write `docs/api.md` — document all FastAPI endpoints
- [ ] Add docstrings to all public functions (not inline comments — function-level only)
- [ ] Write `CONTRIBUTING.md`

---

### Day 28 — End-to-End Demo + GitHub Polish
**Build (6h) — final integration:**
- [ ] Record a demo: ingest 20 ArXiv papers → search → Claude uses MCP tools to traverse the graph → insight generation writes back 3 new inferences → show the graph evolving in Neo4j browser
- [ ] Write final README benchmarks section (actual numbers from your runs)
- [ ] Tag v0.1.0 release
- [ ] Push to GitHub — public repository

---

### Days 29–30 — Interview Preparation

**System Design Practice (3h/day):**
- Design a real-time feature pipeline for 1M events/second
- Design a knowledge graph system for an e-commerce recommendation engine
- Design a RAG system for a legal document QA product — emphasize latency, accuracy, cost tradeoffs
- Design an ML training data pipeline with lineage tracking

**Technical Questions to drill:**
- Explain RRF vs learned fusion for hybrid search
- How does Louvain community detection work and why it's better than k-means for graphs?
- What happens to HNSW recall when you delete vectors? (It doesn't rebalance — use soft delete)
- When does dbt incremental model break and how do you debug it?
- What's the difference between Airflow's `schedule_interval` and `timetable`?
- How do you handle schema evolution in a production graph database without downtime?

---

## Key Skills Demonstrated by evomap

| Skill Area | Demonstrated By |
|------------|----------------|
| Data pipeline orchestration | Airflow DAGs with dynamic task mapping, sensors |
| Data transformation | dbt models, Polars for entity processing |
| Vector databases | Qdrant HNSW, named vectors, payload filtering |
| Knowledge graphs | Neo4j, Cypher, APOC, temporal versioning |
| LLM integration | Anthropic SDK, structured extraction, agents |
| Hybrid search | BM25 + dense + RRF fusion + reranking |
| Production engineering | FastAPI, Docker, Prometheus, Grafana, CI/CD |
| ML engineering | Embedding benchmarking, eval datasets, recall metrics |
| System design | Append-only mutations, provenance tracking, CQRS-inspired |

---

## Weekly Time Budget

```
6 days × 9 hours = 54 hours/week × 4 weeks = 216 hours total

Per day:
  Study / reading / papers: 2-3h
  Building / coding:        5-6h
  Review / testing:         1h
```

Day 7 each week = rest + review. Summarize what you built into a weekly blog post or Obsidian note. This forces consolidation and produces portfolio content.
