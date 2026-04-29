# evomap Architecture

## System Overview

```mermaid
graph TD
    A[LLM Agent / Claude] -->|MCP tools| B[MCP Server]
    A -->|HTTP| C[FastAPI]
    B --> C
    C --> D[HybridSearchEngine]
    C --> E[InsightOrchestrator]
    C --> F[GraphEngine]
    D --> G[(Neo4j)]
    D --> H[(Qdrant)]
    D --> G
    F --> G
    E --> D
    E --> F
    I[Airflow DAGs] --> J[PDFIngestor]
    I --> K[ConversationIngestor]
    J --> L[EntityExtractor]
    K --> L
    L --> M[RelationExtractor]
    L --> N[EntityDeduplicator]
    M --> F
    N --> F
    J --> H
    F --> O[(PostgreSQL)]
```

## Data Flow

### Ingestion Path
```
Source document (PDF / conversation / web)
  │
  ▼
Ingestor           → structured chunks + metadata
  │
  ├─► Qdrant        → embed chunks, store in HNSW index
  │
  └─► EntityExtractor (spaCy pass + LLM pass)
        │
        ├─► EntityDeduplicator (blocking + cosine + edit distance)
        │
        ├─► RelationExtractor (co-occurrence + LLM)
        │
        └─► GraphEngine.upsert_entity / upsert_relation → Neo4j
```

### Query Path
```
User query (text)
  │
  ├─► Dense retrieval    Qdrant HNSW (bge-m3 embedding)  ─┐
  │                                                        │ RRF fusion
  └─► Sparse retrieval   Neo4j full-text (BM25)          ─┘
                                │
                                ▼
                        Fused ranked list
                                │
                                ▼
                        K-hop graph expansion (Neo4j APOC)
                                │
                                ▼
                        Cross-encoder reranker
                                │
                                ▼
                        Final top-K results
```

### Agent Insight Cycle
```
Two topic queries (cluster A, cluster B)
  │
  ▼
HybridSearchEngine → retrieve top-5 entities per cluster
  │
  ▼
HypothesisAgent → propose 3 missing relationships (LLM)
  │
  ▼
ValidationAgent → retrieve evidence, score confidence (LLM)
  │
  ▼
Accept if confidence ≥ 0.65
  │
  ▼
GraphEngine.upsert_entity → write INFERRED node with provenance
```

## Key Design Decisions

### Temporal immutability
Every entity and relationship has `valid_from` / `valid_to` timestamps. Mutations are append-only — nothing is ever hard-deleted. This enables:
- Time-travel queries ("what did we know about X on date Y?")
- Auditing: every change is traceable to a source
- Safe agent writes: INFERRED nodes can be invalidated without data loss

### Two-tier extraction
spaCy for named entities (fast, cheap), LLM for domain concepts (slower, expensive). This keeps the cost per document below $0.01 for most papers while still extracting ML-specific terminology that rule-based NER misses.

### RRF over learned fusion
Reciprocal Rank Fusion requires no training data and generalises well. Learned fusion (e.g., point-wise linear) would overfit to the eval set. RRF is the correct default until a large labelled dataset is available.

### Neo4j over a pure graph library
networkx is fine for in-memory analysis, but Neo4j gives us:
- Persistent storage with ACID guarantees
- APOC path expansion for K-hop traversal at graph scale
- GDS (Graph Data Science) library for PageRank, Louvain, etc.
- Native full-text index (BM25) — avoids a separate Elasticsearch deployment

## Scalability Limits

| Component | Current limit | Scaling path |
|-----------|--------------|--------------|
| Neo4j (single node) | ~100M nodes | Causal cluster |
| Qdrant HNSW | ~10M vectors on 32GB RAM | Distributed Qdrant |
| Embedding inference | ~50 docs/min on CPU | GPU batch inference |
| Airflow (LocalExecutor) | ~10 concurrent tasks | CeleryExecutor + workers |
| FastAPI | ~500 req/s on single worker | Multiple uvicorn workers behind nginx |
