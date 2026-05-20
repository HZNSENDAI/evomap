"""
End-to-end test for evomap core infrastructure.
Tests: Neo4j schema init → entity upsert → relation write → fulltext search
       Qdrant collection create → vector upsert → similarity search
       PostgreSQL connection → table check
Run: python3 scripts/e2e_test.py
"""
from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime
from uuid import uuid4

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))


PASS = "✓"
FAIL = "✗"
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    symbol = PASS if ok else FAIL
    results.append((name, ok, detail))
    print(f"  {symbol} {name}" + (f"  — {detail}" if detail else ""))


# ─────────────────────────────────────────────────────────────────────────────
# 1. Neo4j
# ─────────────────────────────────────────────────────────────────────────────
async def test_neo4j() -> None:
    print("\n[1/3] Neo4j Tests")
    from neo4j import AsyncGraphDatabase

    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    pwd = os.getenv("NEO4J_PASSWORD", "evomap_dev")
    driver = AsyncGraphDatabase.driver(uri, auth=(user, pwd))

    try:
        # 1a. Basic connectivity
        async with driver.session() as s:
            r = await s.run("RETURN 1 AS n")
            rec = await r.single()
            check("Neo4j connection", rec["n"] == 1)

        # 1b. Schema init (idempotent constraints + indexes)
        async with driver.session() as s:
            await s.run("CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE")
            await s.run("CREATE INDEX entity_canonical IF NOT EXISTS FOR (e:Entity) ON (e.canonical_name)")
            await s.run("CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.entity_type)")
            await s.run("CREATE FULLTEXT INDEX entity_text IF NOT EXISTS FOR (e:Entity) ON EACH [e.name, e.description]")
        check("Schema init (constraints + indexes)", True)

        # 1c. Entity upsert (MERGE — idempotent by canonical_name+entity_type)
        now = datetime.utcnow().isoformat()
        async with driver.session() as s:
            r1 = await s.run(
                """
                MERGE (e:Entity {canonical_name: $cn, entity_type: $et})
                ON CREATE SET e.id=$id, e.name=$name, e.description=$desc,
                              e.confidence=0.9, e.importance=0.5,
                              e.valid_from=$now, e.created_at=$now, e.source_ids=[]
                RETURN e.id AS eid
                """,
                cn="attention_mechanism", et="CONCEPT", id=str(uuid4()),
                name="Attention Mechanism", desc="A neural network component that weighs input relevance.",
                now=now,
            )
            eid1 = (await r1.single())["eid"]   # always the REAL id from DB

            r2 = await s.run(
                """
                MERGE (e:Entity {canonical_name: $cn, entity_type: $et})
                ON CREATE SET e.id=$id, e.name=$name, e.description=$desc,
                              e.confidence=0.85, e.importance=0.6,
                              e.valid_from=$now, e.created_at=$now, e.source_ids=[]
                RETURN e.id AS eid
                """,
                cn="transformer", et="METHOD", id=str(uuid4()),
                name="Transformer", desc="Seq2seq architecture relying entirely on attention.",
                now=now,
            )
            eid2 = (await r2.single())["eid"]

        check("Entity upsert (2 entities created)", True, "attention_mechanism + transformer")

        # 1d. Entity upsert idempotency (same canonical_name → ON MATCH)
        async with driver.session() as s:
            r = await s.run("MATCH (e:Entity {canonical_name: 'attention_mechanism'}) RETURN count(e) AS n")
            rec = await r.single()
            check("Entity upsert idempotency", rec["n"] == 1, f"node count={rec['n']}")

        # 1e. Relationship write
        async with driver.session() as s:
            await s.run(
                """
                MATCH (src:Entity {id: $sid})
                MATCH (tgt:Entity {id: $tid})
                MERGE (src)-[r:RELATES {relation_type: 'USES'}]->(tgt)
                ON CREATE SET r.id=$rid, r.confidence=0.8,
                              r.evidence='Transformer uses attention mechanism',
                              r.source_type='PAPER', r.valid_from=$now
                ON MATCH SET r.confidence = CASE WHEN r.confidence + 0.05 > 1.0
                                                THEN 1.0 ELSE r.confidence + 0.05 END
                """,
                sid=eid1, tid=eid2, rid=str(uuid4()), now=now,
            )
        # verify it exists
        async with driver.session() as s:
            r = await s.run("MATCH ()-[r:RELATES {relation_type:'USES'}]->() RETURN count(r) AS n")
            rec = await r.single()
            check("Relationship write", rec["n"] >= 1, f"USES relations={rec['n']}")

        # 1f. Fulltext search
        await asyncio.sleep(2)  # let index update
        async with driver.session() as s:
            r = await s.run(
                """
                CALL db.index.fulltext.queryNodes('entity_text', 'attention neural')
                YIELD node, score
                WHERE node.valid_to IS NULL
                RETURN node.name AS name, score
                ORDER BY score DESC LIMIT 5
                """
            )
            rows = [dict(rec) async for rec in r]
        check("Fulltext search", len(rows) > 0, f"hits={len(rows)}: {[r['name'] for r in rows]}")

        # 1g. Graph stats
        async with driver.session() as s:
            r = await s.run(
                "MATCH (e:Entity) WHERE e.valid_to IS NULL RETURN count(e) AS n"
            )
            rec = await r.single()
            check("Graph stats query", rec["n"] >= 2, f"active entities={rec['n']}")

    except Exception as e:
        check("Neo4j suite", False, str(e))
    finally:
        await driver.close()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Qdrant
# ─────────────────────────────────────────────────────────────────────────────
def test_qdrant() -> None:
    print("\n[2/3] Qdrant Tests")
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams

    url = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant = QdrantClient(url=url)

    try:
        # 2a. Connectivity
        info = qdrant.get_collections()
        check("Qdrant connection", True, f"existing collections={len(info.collections)}")

        # 2b. Create collections (idempotent)
        DIM = 16  # small for testing, real system uses 1024
        for col_name in ["evomap_chunks", "evomap_entities"]:
            existing = [c.name for c in qdrant.get_collections().collections]
            if col_name not in existing:
                qdrant.create_collection(
                    col_name,
                    vectors_config=VectorParams(size=DIM, distance=Distance.COSINE),
                )
        check("Collection creation (chunks + entities)", True)

        # 2c. Upsert a test vector (chunk)
        test_id = 42
        test_vec = [0.1 * i for i in range(DIM)]
        qdrant.upsert(
            "evomap_chunks",
            points=[PointStruct(id=test_id, vector=test_vec,
                                payload={"doc_id": "test_doc", "chunk_index": 0,
                                         "text": "Attention mechanism in transformers"})],
        )
        check("Vector upsert (chunk)", True)

        # 2d. Similarity search (qdrant-client 1.7+ uses query_points)
        try:
            from qdrant_client.models import Query
            res = qdrant.query_points("evomap_chunks", query=test_vec, limit=3)
            hits = res.points
        except AttributeError:
            hits = qdrant.search("evomap_chunks", query_vector=test_vec, limit=3)
        check("Similarity search", len(hits) > 0, f"top-1 score={hits[0].score:.3f}" if hits else "no hits")

        # 2e. Entity vector upsert + search
        ent_vec = [0.2 * i for i in range(DIM)]
        qdrant.upsert(
            "evomap_entities",
            points=[PointStruct(id=1, vector=ent_vec,
                                payload={"entity_id": "eid1", "name": "Attention Mechanism",
                                         "entity_type": "CONCEPT", "importance": 0.5})],
        )
        try:
            res = qdrant.query_points("evomap_entities", query=ent_vec, limit=3)
            ent_hits = res.points
        except AttributeError:
            ent_hits = qdrant.search("evomap_entities", query_vector=ent_vec, limit=3)
        check("Entity vector upsert + search", len(ent_hits) > 0, f"hits={len(ent_hits)}")

    except Exception as e:
        check("Qdrant suite", False, str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 3. PostgreSQL
# ─────────────────────────────────────────────────────────────────────────────
def test_postgres() -> None:
    print("\n[3/3] PostgreSQL Tests")
    import psycopg

    dsn = "host=localhost port=5433 dbname=evomap user=evomap password=evomap_dev"
    try:
        conn = psycopg.connect(dsn)
        cur = conn.execute("SELECT current_database(), current_user")
        db, usr = cur.fetchone()
        check("PostgreSQL connection", True, f"db={db} user={usr}")

        # check pgvector extension
        cur = conn.execute("SELECT extname FROM pg_extension WHERE extname='vector'")
        row = cur.fetchone()
        check("pgvector extension", row is not None, "vector extension installed")

        # check tables from init_db.sql
        cur = conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema='public' ORDER BY table_name"
        )
        tables = [r[0] for r in cur.fetchall()]
        check("Schema tables exist", len(tables) > 0, f"tables={tables}")

        conn.close()
    except Exception as e:
        check("PostgreSQL suite", False, str(e))


# ─────────────────────────────────────────────────────────────────────────────
# 4. LLM connectivity (Ollama only, no API key needed)
# ─────────────────────────────────────────────────────────────────────────────
def test_ollama() -> None:
    print("\n[4/4] Ollama Tests (gemma4:31b)")
    import httpx

    base_url = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")
    model = os.getenv("EXTRACTION_LLM_MODEL", "gemma4:31b")

    try:
        # Check model list
        resp = httpx.get(base_url.replace("/v1", "/api/tags"), timeout=10)
        models = [m["name"] for m in resp.json().get("models", [])]
        model_ok = any(model in m for m in models)
        check("Ollama reachable + model listed", model_ok, f"{model} in {models[:3]}...")

        # Quick completion test — use generate API (simpler), long timeout for first load
        if model_ok:
            import json
            resp = httpx.post(
                base_url.replace("/v1", "/api/generate"),
                json={"model": model, "prompt": 'Return JSON: {"ok": true}',
                      "stream": False, "format": "json", "options": {"num_predict": 20}},
                timeout=180,  # first call may need to load model into VRAM
            )
            if resp.status_code == 200:
                body = resp.json()
                raw = body.get("response", "")
                try:
                    parsed = json.loads(raw)
                    check("Ollama completion (json_mode)", True, f"response={raw[:60]}")
                except json.JSONDecodeError:
                    check("Ollama completion (json_mode)", False, f"invalid JSON: {raw[:60]}")
            else:
                check("Ollama completion (json_mode)", False, f"HTTP {resp.status_code}: {resp.text[:100]}")
    except Exception as e:
        check("Ollama suite", False, str(e))


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
async def main() -> None:
    print("=" * 60)
    print("evomap End-to-End Infrastructure Test")
    print("=" * 60)

    await test_neo4j()
    test_qdrant()
    test_postgres()
    test_ollama()

    # Summary
    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print("\n" + "=" * 60)
    print(f"Results: {passed}/{total} passed")
    if passed == total:
        print("✓ All checks passed — infrastructure is ready!")
    else:
        print("✗ Some checks failed — see details above")
        failed = [(n, d) for n, ok, d in results if not ok]
        for name, detail in failed:
            print(f"  FAILED: {name} — {detail}")
    print("=" * 60)
    return passed == total


if __name__ == "__main__":
    ok = asyncio.run(main())
    sys.exit(0 if ok else 1)
