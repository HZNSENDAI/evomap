"""
HTTP client for nashsu/llm_wiki's local API (port 19828).

Wraps the REST API surface we need:
  - list projects / get current project
  - list wiki files
  - read file content
  - search (tokenized + vector)
  - get graph (nodes + edges)
  - trigger rescan

Rate limit: nashsu enforces 120 req/s; we stay well below that.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_BASE = "http://127.0.0.1:19828/api/v1"
TIMEOUT = 10.0


@dataclass
class WikiFile:
    name: str
    path: str
    is_dir: bool
    size: int | None = None


@dataclass
class SearchResult:
    path: str
    title: str
    snippet: str
    score: float
    vector_score: float = 0.0


@dataclass
class GraphData:
    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)


class WikiClient:
    """Async HTTP client for nashsu/llm_wiki API."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE,
        token: str | None = None,
        timeout: float = TIMEOUT,
    ) -> None:
        headers = {}
        if token:
            headers["X-LLM-Wiki-Token"] = token
        self._http = httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=timeout,
        )
        self._project_id: str | None = None

    async def __aenter__(self) -> "WikiClient":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self._http.aclose()

    async def close(self) -> None:
        await self._http.aclose()

    async def health(self) -> bool:
        try:
            r = await self._http.get("/health")
            return r.json().get("ok", False)
        except Exception:
            return False

    async def get_current_project(self) -> dict[str, Any] | None:
        r = await self._http.get("/projects")
        data = r.json()
        return data.get("currentProject")

    async def project_id(self) -> str:
        if self._project_id:
            return self._project_id
        proj = await self.get_current_project()
        if not proj:
            raise RuntimeError("nashsu/llm_wiki: no active project")
        self._project_id = proj["id"]
        return self._project_id

    async def list_files(
        self,
        root: str = "wiki",
        recursive: bool = True,
    ) -> list[WikiFile]:
        pid = await self.project_id()
        r = await self._http.get(
            f"/projects/{pid}/files",
            params={"root": root, "recursive": str(recursive).lower()},
        )
        raw = r.json()
        return [
            WikiFile(
                name=f["name"],
                path=f["path"],
                is_dir=f["isDir"],
                size=f.get("size"),
            )
            for f in raw.get("files", [])
            if not f["isDir"]
        ]

    async def read_file(self, path: str) -> str:
        pid = await self.project_id()
        r = await self._http.get(
            f"/projects/{pid}/files/content",
            params={"path": path},
        )
        return r.json().get("content", "")

    async def search(
        self,
        query: str,
        top_k: int = 20,
        include_content: bool = False,
        embedding: list[float] | None = None,
    ) -> list[SearchResult]:
        pid = await self.project_id()
        payload: dict[str, Any] = {
            "query": query,
            "topK": top_k,
            "includeContent": include_content,
        }
        if embedding:
            payload["queryEmbedding"] = embedding

        r = await self._http.post(f"/projects/{pid}/search", json=payload)
        raw = r.json()
        results = []
        for item in raw.get("results", []):
            results.append(SearchResult(
                path=item.get("path", ""),
                title=item.get("title", ""),
                snippet=item.get("snippet", ""),
                score=float(item.get("score", 0.0)),
                vector_score=float(item.get("vectorScore", 0.0)),
            ))
        return results

    async def get_graph(self, root: str = "wiki") -> GraphData:
        pid = await self.project_id()
        r = await self._http.get(
            f"/projects/{pid}/graph",
            params={"root": root},
        )
        raw = r.json()
        return GraphData(
            nodes=raw.get("nodes", []),
            edges=raw.get("edges", []),
        )

    async def rescan(self) -> bool:
        pid = await self.project_id()
        r = await self._http.post(f"/projects/{pid}/sources/rescan")
        return r.json().get("ok", False)

    async def get_project_path(self) -> str | None:
        proj = await self.get_current_project()
        return proj.get("path") if proj else None
