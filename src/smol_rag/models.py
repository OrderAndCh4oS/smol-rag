from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DocType = Literal["markdown", "openapi", "text"]
ChunkKind = Literal["prose", "code", "code_summary", "openapi_operation", "openapi_schema", "openapi_overview"]
QueryMode = Literal["auto", "vector", "local_kg", "global_kg", "hybrid_kg", "mix", "openapi"]
ExtractionMode = Literal["deterministic", "hybrid", "full_llm"]


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
        )


class DocumentRecord(BaseModel):
    doc_id: str
    relative_path: str
    content_hash: str
    doc_type: DocType
    title: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    updated_at: float = 0.0


class ParentSection(BaseModel):
    parent_id: str
    doc_id: str
    order_index: int
    section_path: str
    content: str
    token_count: int
    prev_parent_id: str | None = None
    next_parent_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChildChunk(BaseModel):
    child_id: str
    parent_id: str
    doc_id: str
    chunk_kind: ChunkKind
    breadcrumb: str
    search_text: str
    token_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class KgNodeContribution(BaseModel):
    node_id: str
    canonical_name: str
    display_name: str
    node_type: str
    description: str
    doc_id: str
    parent_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class KgEdgeContribution(BaseModel):
    edge_id: str
    source_id: str
    target_id: str
    relation_type: str
    description: str = ""
    keywords: str = ""
    weight: float = 1.0
    doc_id: str
    parent_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParsedDocument(BaseModel):
    document: DocumentRecord
    parents: list[ParentSection] = Field(default_factory=list)
    children: list[ChildChunk] = Field(default_factory=list)
    node_contributions: list[KgNodeContribution] = Field(default_factory=list)
    edge_contributions: list[KgEdgeContribution] = Field(default_factory=list)


class Citation(BaseModel):
    source_path: str
    doc_type: DocType
    section_path: str
    parent_id: str
    score: float
    snippet: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryResult(BaseModel):
    answer: str
    mode_used: str
    citations: list[Citation] = Field(default_factory=list)
    entities: list[dict[str, Any]] = Field(default_factory=list)
    relationships: list[dict[str, Any]] = Field(default_factory=list)
    hydrated_operations: list[str] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    cached: bool = False


class IngestStats(BaseModel):
    added: int = 0
    updated: int = 0
    deleted: int = 0
    skipped: int = 0
    failed: int = 0
    total_parents: int = 0
    total_children: int = 0
    total_nodes: int = 0
    total_edges: int = 0
    duration_seconds: float = 0.0
    errors: list[str] = Field(default_factory=list)
