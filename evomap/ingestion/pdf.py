"""
ArXiv / PDF ingestion pipeline.
Chunking strategy: semantic chunking by paragraph, max 512 tokens, 64-token overlap.
"""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Iterator

import arxiv
import pymupdf
from pydantic import BaseModel

logger = logging.getLogger(__name__)

CHUNK_SIZE = 512      # tokens (approximated as words * 1.3)
CHUNK_OVERLAP = 64


class IngestedDocument(BaseModel):
    doc_id: str
    title: str
    source: str  # "arxiv:2401.00001" or "file:/path"
    chunks: list[str]
    metadata: dict


class PDFIngestor:
    def ingest_file(self, path: Path) -> IngestedDocument:
        text = self._extract_text(path)
        doc_id = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        chunks = list(self._chunk(text))
        return IngestedDocument(
            doc_id=doc_id,
            title=path.stem,
            source=f"file:{path}",
            chunks=chunks,
            metadata={"path": str(path)},
        )

    async def ingest_arxiv(self, arxiv_id: str) -> IngestedDocument:
        client = arxiv.Client()
        search = arxiv.Search(id_list=[arxiv_id])
        results = list(client.results(search))
        if not results:
            raise ValueError(f"ArXiv ID not found: {arxiv_id}")
        paper = results[0]

        # Download PDF to temp file
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            paper.download_pdf(dirpath=str(Path(f.name).parent), filename=Path(f.name).name)
            tmp_path = Path(f.name)

        doc = self.ingest_file(tmp_path)
        tmp_path.unlink()

        return IngestedDocument(
            doc_id=f"arxiv_{arxiv_id.replace('/', '_')}",
            title=paper.title,
            source=f"arxiv:{arxiv_id}",
            chunks=doc.chunks,
            metadata={
                "arxiv_id": arxiv_id,
                "authors": [a.name for a in paper.authors],
                "published": paper.published.isoformat() if paper.published else None,
                "categories": paper.categories,
                "abstract": paper.summary[:500],
            },
        )

    def _extract_text(self, path: Path) -> str:
        doc = pymupdf.open(str(path))
        pages = []
        for page in doc:
            pages.append(page.get_text("text"))
        return "\n\n".join(pages)

    def _chunk(self, text: str) -> Iterator[str]:
        """Paragraph-aware chunking with token-size limit."""
        paragraphs = re.split(r"\n{2,}", text)
        current: list[str] = []
        current_size = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            para_size = int(len(para.split()) * 1.3)

            if current_size + para_size > CHUNK_SIZE and current:
                yield " ".join(current)
                # Keep overlap: last few words of previous chunk
                overlap_text = " ".join(current[-3:]) if len(current) >= 3 else ""
                current = [overlap_text] if overlap_text else []
                current_size = int(len(overlap_text.split()) * 1.3)

            current.append(para)
            current_size += para_size

        if current:
            yield " ".join(current)
