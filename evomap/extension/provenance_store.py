"""
SQLite sidecar database for wiki page provenance tracking.

Tracks the lifecycle of every wiki page seen from nashsu:
  FRESH       — recently ingested or confirmed, no conflicts
  STALE       — source document has changed but page not yet re-synthesized
  ORPHANED    — no inbound wikilinks and no source reference; likely abandoned
  CONTRADICTED — at least one detected contradiction with another page

Also maintains a temporal version log: every time a page changes (detected by
content hash), we record the old version before overwriting. This gives us the
valid_from/valid_to chain that nashsu itself does not track.

Schema:
  wiki_pages   — current state of each page
  page_versions — append-only version history
  contradictions — detected contradictions between page pairs
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import AsyncIterator

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path.home() / ".evomap" / "wiki_provenance.db"

# Run blocking SQLite calls in a thread pool to avoid blocking the event loop
_lock = asyncio.Lock()


class ProvenanceStatus(str, Enum):
    FRESH = "FRESH"
    STALE = "STALE"
    ORPHANED = "ORPHANED"
    CONTRADICTED = "CONTRADICTED"


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS wiki_pages (
    path            TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    page_type       TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'FRESH',
    content_hash    TEXT NOT NULL,
    importance      REAL NOT NULL DEFAULT 0.5,
    access_count    INTEGER NOT NULL DEFAULT 0,
    last_accessed   TEXT,
    valid_from      TEXT NOT NULL,
    sources_json    TEXT NOT NULL DEFAULT '[]',
    tags_json       TEXT NOT NULL DEFAULT '[]',
    wikilinks_json  TEXT NOT NULL DEFAULT '[]',
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS page_versions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    path            TEXT NOT NULL,
    content_hash    TEXT NOT NULL,
    valid_from      TEXT NOT NULL,
    valid_to        TEXT NOT NULL,
    snapshot_json   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS contradictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    page_a          TEXT NOT NULL,
    page_b          TEXT NOT NULL,
    claim_a         TEXT NOT NULL,
    claim_b         TEXT NOT NULL,
    detected_at     TEXT NOT NULL,
    resolved        INTEGER NOT NULL DEFAULT 0,
    resolution_note TEXT
);

CREATE INDEX IF NOT EXISTS idx_pages_status ON wiki_pages(status);
CREATE INDEX IF NOT EXISTS idx_pages_importance ON wiki_pages(importance);
CREATE INDEX IF NOT EXISTS idx_versions_path ON page_versions(path);
CREATE INDEX IF NOT EXISTS idx_contradictions_pages ON contradictions(page_a, page_b);
"""


def _hash(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def _now() -> str:
    return datetime.utcnow().isoformat()


class ProvenanceStore:
    """Async-safe SQLite store for wiki page provenance and versioning."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._path = str(db_path)
        self._conn: sqlite3.Connection | None = None

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self._path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()
        return self._conn

    async def _run(self, fn):
        """Execute a blocking SQLite call in the default thread pool."""
        loop = asyncio.get_event_loop()
        async with _lock:
            return await loop.run_in_executor(None, fn)

    # -------------------------------------------------------------------------
    # Upsert page
    # -------------------------------------------------------------------------

    async def upsert_page(
        self,
        path: str,
        title: str,
        page_type: str,
        content: str,
        sources: list[str],
        tags: list[str],
        wikilinks: list[str],
    ) -> ProvenanceStatus:
        """
        Insert or update a wiki page record.
        If content changed, archive the old version first.
        Returns the new status.
        """
        new_hash = _hash(content)
        now = _now()

        def _exec():
            conn = self._get_conn()
            existing = conn.execute(
                "SELECT content_hash, valid_from, status FROM wiki_pages WHERE path=?",
                (path,),
            ).fetchone()

            if existing:
                old_hash = existing["content_hash"]
                if old_hash != new_hash:
                    # Archive old version
                    conn.execute(
                        """INSERT INTO page_versions
                           (path, content_hash, valid_from, valid_to, snapshot_json)
                           VALUES (?, ?, ?, ?, ?)""",
                        (
                            path,
                            old_hash,
                            existing["valid_from"],
                            now,
                            json.dumps({"title": title}),
                        ),
                    )
                    status = ProvenanceStatus.FRESH.value
                else:
                    status = existing["status"]

                conn.execute(
                    """UPDATE wiki_pages SET
                         title=?, page_type=?, content_hash=?, status=?,
                         sources_json=?, tags_json=?, wikilinks_json=?, updated_at=?
                       WHERE path=?""",
                    (
                        title, page_type, new_hash, status,
                        json.dumps(sources), json.dumps(tags),
                        json.dumps(wikilinks), now, path,
                    ),
                )
            else:
                status = ProvenanceStatus.FRESH.value
                conn.execute(
                    """INSERT INTO wiki_pages
                       (path, title, page_type, status, content_hash,
                        sources_json, tags_json, wikilinks_json, valid_from, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        path, title, page_type, status, new_hash,
                        json.dumps(sources), json.dumps(tags),
                        json.dumps(wikilinks), now, now,
                    ),
                )
            conn.commit()
            return ProvenanceStatus(status)

        return await self._run(_exec)

    # -------------------------------------------------------------------------
    # Status updates
    # -------------------------------------------------------------------------

    async def mark_status(self, path: str, status: ProvenanceStatus) -> None:
        def _exec():
            conn = self._get_conn()
            conn.execute(
                "UPDATE wiki_pages SET status=?, updated_at=? WHERE path=?",
                (status.value, _now(), path),
            )
            conn.commit()
        await self._run(_exec)

    async def record_access(self, path: str) -> None:
        def _exec():
            conn = self._get_conn()
            conn.execute(
                """UPDATE wiki_pages
                   SET access_count = access_count + 1, last_accessed = ?
                   WHERE path = ?""",
                (_now(), path),
            )
            conn.commit()
        await self._run(_exec)

    async def update_importance(self, path: str, importance: float) -> None:
        def _exec():
            conn = self._get_conn()
            conn.execute(
                "UPDATE wiki_pages SET importance=? WHERE path=?",
                (max(0.0, min(1.0, importance)), path),
            )
            conn.commit()
        await self._run(_exec)

    # -------------------------------------------------------------------------
    # Contradiction tracking
    # -------------------------------------------------------------------------

    async def record_contradiction(
        self,
        page_a: str,
        page_b: str,
        claim_a: str,
        claim_b: str,
    ) -> None:
        def _exec():
            conn = self._get_conn()
            conn.execute(
                """INSERT INTO contradictions
                   (page_a, page_b, claim_a, claim_b, detected_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (page_a, page_b, claim_a, claim_b, _now()),
            )
            conn.execute(
                "UPDATE wiki_pages SET status='CONTRADICTED' WHERE path IN (?, ?)",
                (page_a, page_b),
            )
            conn.commit()
        await self._run(_exec)

    async def list_contradictions(self, unresolved_only: bool = True) -> list[dict]:
        def _exec():
            conn = self._get_conn()
            q = "SELECT * FROM contradictions"
            if unresolved_only:
                q += " WHERE resolved=0"
            q += " ORDER BY detected_at DESC LIMIT 100"
            return [dict(r) for r in conn.execute(q).fetchall()]
        return await self._run(_exec)

    # -------------------------------------------------------------------------
    # Queries
    # -------------------------------------------------------------------------

    async def get_page(self, path: str) -> dict | None:
        def _exec():
            conn = self._get_conn()
            row = conn.execute(
                "SELECT * FROM wiki_pages WHERE path=?", (path,)
            ).fetchone()
            return dict(row) if row else None
        return await self._run(_exec)

    async def list_by_status(self, status: ProvenanceStatus) -> list[dict]:
        def _exec():
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT * FROM wiki_pages WHERE status=? ORDER BY importance DESC",
                (status.value,),
            ).fetchall()
            return [dict(r) for r in rows]
        return await self._run(_exec)

    async def list_orphaned(self) -> list[dict]:
        """Pages with no inbound wikilinks and no sources — likely abandoned."""
        def _exec():
            conn = self._get_conn()
            all_pages = conn.execute(
                "SELECT path, wikilinks_json, sources_json, title FROM wiki_pages"
            ).fetchall()

            # Collect all targets of wikilinks across all pages
            linked_titles: set[str] = set()
            for row in all_pages:
                for link in json.loads(row["wikilinks_json"]):
                    linked_titles.add(link.lower())

            orphans = []
            for row in all_pages:
                has_sources = bool(json.loads(row["sources_json"]))
                is_linked = row["title"].lower() in linked_titles
                if not has_sources and not is_linked:
                    orphans.append(dict(row))
            return orphans
        return await self._run(_exec)

    async def get_version_history(self, path: str) -> list[dict]:
        def _exec():
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT * FROM page_versions WHERE path=? ORDER BY valid_from DESC",
                (path,),
            ).fetchall()
            return [dict(r) for r in rows]
        return await self._run(_exec)

    async def health_summary(self) -> dict:
        def _exec():
            conn = self._get_conn()
            counts = dict(conn.execute(
                "SELECT status, COUNT(*) as n FROM wiki_pages GROUP BY status"
            ).fetchall())
            total = conn.execute("SELECT COUNT(*) FROM wiki_pages").fetchone()[0]
            contradictions = conn.execute(
                "SELECT COUNT(*) FROM contradictions WHERE resolved=0"
            ).fetchone()[0]
            return {
                "total_pages": total,
                "by_status": {k: v for k, v in counts.items()},
                "unresolved_contradictions": contradictions,
            }
        return await self._run(_exec)
