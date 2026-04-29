"""
Core Pydantic schemas for entities, relationships, and graph mutations.
All mutations are append-only — `valid_to=None` means currently active.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class EntityType(str, Enum):
    CONCEPT = "CONCEPT"
    PERSON = "PERSON"
    ORGANIZATION = "ORGANIZATION"
    PAPER = "PAPER"
    METHOD = "METHOD"
    DATASET = "DATASET"
    TOOL = "TOOL"
    INFERRED = "INFERRED"  # LLM-generated, not grounded in source doc


class RelationType(str, Enum):
    CITES = "CITES"
    DEFINES = "DEFINES"
    USES = "USES"
    EXTENDS = "EXTENDS"
    CONTRADICTS = "CONTRADICTS"
    RELATED_TO = "RELATED_TO"
    AUTHORED_BY = "AUTHORED_BY"
    PART_OF = "PART_OF"
    INFERRED_LINK = "INFERRED_LINK"  # agent-generated


class SourceType(str, Enum):
    PAPER = "paper"
    CONVERSATION = "conversation"
    WEB = "web"
    AGENT = "agent"  # LLM inference


class Entity(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    name: str
    canonical_name: str  # normalized, lowercase, deduplicated form
    entity_type: EntityType
    description: str = ""
    embedding: list[float] | None = None
    properties: dict[str, Any] = Field(default_factory=dict)
    source_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    valid_from: datetime = Field(default_factory=datetime.utcnow)
    valid_to: datetime | None = None  # None = currently active
    importance: float = Field(ge=0.0, le=1.0, default=0.5)


class Relationship(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    source_id: UUID
    target_id: UUID
    relation_type: RelationType
    properties: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    source_type: SourceType = SourceType.PAPER
    created_at: datetime = Field(default_factory=datetime.utcnow)
    valid_from: datetime = Field(default_factory=datetime.utcnow)
    valid_to: datetime | None = None
    evidence: str = ""  # text snippet supporting this relationship


class DocumentChunk(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    doc_id: str
    chunk_index: int
    text: str
    embedding: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class GraphMutation(BaseModel):
    """Atomic unit of graph change — used for event sourcing."""
    mutation_id: UUID = Field(default_factory=uuid4)
    mutation_type: str  # "add_entity", "add_relation", "invalidate_entity", ...
    payload: dict[str, Any]
    applied_at: datetime = Field(default_factory=datetime.utcnow)
    applied_by: SourceType = SourceType.PAPER


class SearchResult(BaseModel):
    entity: Entity
    score: float
    retrieval_path: str  # "dense" | "sparse" | "graph" | "fused"
    hop_distance: int = 0  # 0 = direct hit, 1+ = graph expansion
