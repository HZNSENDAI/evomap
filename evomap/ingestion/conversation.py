"""
Ingestor for Claude Code conversation exports (the format saved by /home/server/scripts/save_conversation.py).
Extracts entities and relationships from conversation history to populate the knowledge graph.
"""

from __future__ import annotations

import re
from pathlib import Path
from datetime import datetime

from pydantic import BaseModel


class ConversationTurn(BaseModel):
    role: str  # "user" | "assistant"
    content: str
    timestamp: datetime | None = None


class IngestedConversation(BaseModel):
    doc_id: str
    session_date: str
    turns: list[ConversationTurn]
    chunks: list[str]  # assistant turns, filtered for substantive content
    metadata: dict


class ConversationIngestor:
    """
    Parses the markdown conversation format:
      ## User
      <content>
      ## Claude
      <content>
    """

    MIN_CHUNK_LENGTH = 80  # skip trivially short turns

    def ingest_file(self, path: Path) -> IngestedConversation:
        text = path.read_text(encoding="utf-8")
        turns = self._parse_turns(text)
        doc_id = f"conv_{path.stem}"

        # Only index assistant turns with substantive content
        chunks = [
            t.content for t in turns
            if t.role == "assistant" and len(t.content) > self.MIN_CHUNK_LENGTH
        ]

        return IngestedConversation(
            doc_id=doc_id,
            session_date=self._extract_date(path.name),
            turns=turns,
            chunks=chunks,
            metadata={"path": str(path), "total_turns": len(turns)},
        )

    def ingest_directory(self, directory: Path) -> list[IngestedConversation]:
        results = []
        for md_file in sorted(directory.glob("*.md")):
            try:
                results.append(self.ingest_file(md_file))
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning("Failed to ingest %s: %s", md_file, e)
        return results

    def _parse_turns(self, text: str) -> list[ConversationTurn]:
        # Split on ## User / ## Claude headers
        pattern = re.compile(r"^##\s+(User|Claude|Assistant)\s*$", re.MULTILINE | re.IGNORECASE)
        parts = pattern.split(text)
        turns = []
        for i in range(1, len(parts) - 1, 2):
            role = parts[i].strip().lower()
            if role == "claude":
                role = "assistant"
            content = parts[i + 1].strip()
            if content:
                turns.append(ConversationTurn(role=role, content=content))
        return turns

    def _extract_date(self, filename: str) -> str:
        # Format: YYYY-MM-DD_<session>.md
        match = re.match(r"(\d{4}-\d{2}-\d{2})", filename)
        return match.group(1) if match else "unknown"
