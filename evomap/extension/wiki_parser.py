"""
Parser for nashsu/llm_wiki markdown format.

nashsu wiki pages follow this structure:
  ---
  title: Entity Name
  type: entity | concept | source | insight | maintenance
  tags: [tag1, tag2]
  sources: [source_path1, source_path2]  # frontmatter source overlap field
  created: ISO datetime
  updated: ISO datetime
  ---

  # Entity Name

  Body text with [[wikilinks]] to other pages.

We extract:
  - Frontmatter metadata
  - All [[wikilinks]] (direct graph edges)
  - All factual claims (sentences ending with citations or declarative statements)
  - Source references
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import yaml

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]")
_HEADING_RE = re.compile(r"^#{1,3}\s+(.+)$", re.MULTILINE)
# Sentence boundary — rough heuristic sufficient for claim extraction
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


@dataclass
class WikiPage:
    path: str                              # relative path within wiki dir
    title: str
    page_type: str                         # entity | concept | source | insight | maintenance
    tags: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    wikilinks: list[str] = field(default_factory=list)   # outbound [[links]]
    claims: list[str] = field(default_factory=list)       # extracted sentences
    created_at: datetime | None = None
    updated_at: datetime | None = None
    raw_body: str = ""
    frontmatter: dict[str, Any] = field(default_factory=dict)

    @property
    def slug(self) -> str:
        """Stable identifier derived from path."""
        return self.path.replace("/", "_").replace(".md", "").lower()


def parse(path: str, content: str) -> WikiPage:
    """Parse a nashsu wiki markdown file into a WikiPage."""
    frontmatter: dict[str, Any] = {}
    body = content

    m = _FRONTMATTER_RE.match(content)
    if m:
        try:
            frontmatter = yaml.safe_load(m.group(1)) or {}
        except yaml.YAMLError:
            frontmatter = {}
        body = content[m.end():]

    title = _extract_title(frontmatter, body, path)
    page_type = _coerce_str(frontmatter.get("type", _infer_type(path)))
    tags = _coerce_list(frontmatter.get("tags", []))
    sources = _coerce_list(frontmatter.get("sources", []))
    created_at = _parse_dt(frontmatter.get("created"))
    updated_at = _parse_dt(frontmatter.get("updated"))

    wikilinks = [m.group(1).strip() for m in _WIKILINK_RE.finditer(body)]
    claims = _extract_claims(body)

    return WikiPage(
        path=path,
        title=title,
        page_type=page_type,
        tags=tags,
        sources=sources,
        wikilinks=wikilinks,
        claims=claims,
        created_at=created_at,
        updated_at=updated_at,
        raw_body=body,
        frontmatter=frontmatter,
    )


def _extract_title(fm: dict, body: str, path: str) -> str:
    if "title" in fm:
        return str(fm["title"])
    m = _HEADING_RE.search(body)
    if m:
        return m.group(1).strip()
    # fallback: filename without extension
    return path.rsplit("/", 1)[-1].replace(".md", "").replace("_", " ").title()


def _infer_type(path: str) -> str:
    lower = path.lower()
    if "/entities/" in lower:
        return "entity"
    if "/concepts/" in lower:
        return "concept"
    if "/sources/" in lower:
        return "source"
    if "/insights/" in lower:
        return "insight"
    if "/maintenance/" in lower:
        return "maintenance"
    return "page"


def _coerce_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(v) for v in val]
    if isinstance(val, str):
        return [val] if val else []
    return []


def _coerce_str(val: Any) -> str:
    return str(val) if val is not None else ""


def _parse_dt(val: Any) -> datetime | None:
    if not val:
        return None
    if isinstance(val, datetime):
        return val
    try:
        return datetime.fromisoformat(str(val))
    except (ValueError, TypeError):
        return None


def _extract_claims(body: str) -> list[str]:
    """
    Extract declarative sentences from body text.
    Skips headings, code blocks, and very short fragments.
    """
    # Strip code blocks
    clean = re.sub(r"```[\s\S]*?```", "", body)
    clean = re.sub(r"`[^`]+`", "", clean)
    # Strip markdown headings and links
    clean = re.sub(r"^#{1,6}\s+.*$", "", clean, flags=re.MULTILINE)
    clean = re.sub(r"\[\[([^\]]+)\]\]", r"\1", clean)
    clean = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", clean)

    sentences = _SENTENCE_RE.split(clean)
    claims = []
    for s in sentences:
        s = s.strip()
        if len(s) > 30 and not s.startswith("|") and not s.startswith("-"):
            claims.append(s)
    return claims[:50]  # cap at 50 claims per page
