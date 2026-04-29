-- evomap PostgreSQL schema initialization
-- Runs automatically on first container start via docker-entrypoint-initdb.d

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;  -- for trigram similarity search

-- Document store: raw chunks with optional pgvector embedding
CREATE TABLE IF NOT EXISTS document_chunks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id          TEXT NOT NULL,
    chunk_index     INTEGER NOT NULL,
    text            TEXT NOT NULL,
    embedding       VECTOR(1024),       -- bge-m3 output dimension
    source          TEXT NOT NULL,      -- "arxiv:xxx" | "file:..." | "conversation:..."
    metadata        JSONB DEFAULT '{}',
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (doc_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON document_chunks (doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding ON document_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Graph mutation event log (append-only, used for audit and replay)
CREATE TABLE IF NOT EXISTS graph_mutations (
    mutation_id     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    mutation_type   TEXT NOT NULL,      -- "add_entity" | "add_relation" | "invalidate" | ...
    payload         JSONB NOT NULL,
    applied_at      TIMESTAMPTZ DEFAULT NOW(),
    applied_by      TEXT NOT NULL       -- "paper" | "conversation" | "agent"
);

CREATE INDEX IF NOT EXISTS idx_mutations_type ON graph_mutations (mutation_type);
CREATE INDEX IF NOT EXISTS idx_mutations_time ON graph_mutations (applied_at DESC);

-- Search query log for analytics and eval dataset construction
CREATE TABLE IF NOT EXISTS search_log (
    id              BIGSERIAL PRIMARY KEY,
    query           TEXT NOT NULL,
    top_k           INTEGER,
    latency_ms      FLOAT,
    result_count    INTEGER,
    result_ids      TEXT[],
    session_id      TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

-- Entity importance history (daily snapshot for trend analysis)
CREATE TABLE IF NOT EXISTS entity_importance_history (
    entity_id       TEXT NOT NULL,
    snapshot_date   DATE NOT NULL,
    importance      FLOAT NOT NULL,
    PRIMARY KEY (entity_id, snapshot_date)
);

-- Ingested documents registry (prevents duplicate ingestion)
CREATE TABLE IF NOT EXISTS ingested_documents (
    doc_id          TEXT PRIMARY KEY,
    source          TEXT NOT NULL,
    title           TEXT,
    chunk_count     INTEGER,
    entity_count    INTEGER,
    ingested_at     TIMESTAMPTZ DEFAULT NOW(),
    metadata        JSONB DEFAULT '{}'
);
