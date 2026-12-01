from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from smol_rag.config import Settings
from smol_rag.logging import logger
from smol_rag.models import Citation, IngestStats, QueryMode, TokenUsage
from smol_rag.rag import SmolRag

_VALID_QUERY_MODES: dict[str, QueryMode] = {
    "auto": "auto",
    "standard": "vector",  # v1 alias
    "vector": "vector",
    "local_kg": "local_kg",
    "global_kg": "global_kg",
    "hybrid_kg": "hybrid_kg",
    "mix": "mix",
    "openapi": "openapi",
}

MAX_QUERY_CHARS = 8_000


class QueryRequest(BaseModel):
    text: str
    query_type: str | None = "auto"
    include_sources: bool = True
    use_cache: bool | None = None


class QueryResponse(BaseModel):
    result: str
    mode_used: str
    citations: list[Citation] = Field(default_factory=list)
    hydrated_operations: list[str] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    cached: bool = False


class DocumentInfo(BaseModel):
    doc_id: str
    relative_path: str
    doc_type: str
    title: str
    updated_at: float


def _resolve_query_mode(request: QueryRequest) -> QueryMode:
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="Query text cannot be empty")
    if len(request.text) > MAX_QUERY_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Query text exceeds maximum length of {MAX_QUERY_CHARS} characters",
        )
    raw_type = (request.query_type or "").strip().lower()
    mode = _VALID_QUERY_MODES.get(raw_type)
    if mode is None:
        valid = ", ".join(sorted(_VALID_QUERY_MODES.keys()))
        raise HTTPException(
            status_code=400,
            detail=f"Invalid query_type: {request.query_type}. Valid types are: {valid}",
        )
    return mode


def create_app(
    *,
    rag: SmolRag | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create a FastAPI application without import-time database or LLM client initialization."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owns_rag = rag is None
        if rag is not None:
            instance = rag
        else:
            cfg_path = os.getenv("SMOL_RAG_CONFIG")
            loaded = settings or Settings.load(config_path=cfg_path)
            instance = SmolRag(loaded)
        app.state.rag = instance
        try:
            yield
        finally:
            if owns_rag:
                await instance.aclose()

    api = FastAPI(title="SmolRAG v2 API", version="2.0.0", lifespan=lifespan)

    @api.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        instance: SmolRag = request.app.state.rag
        stats = await instance.stats()
        return {"status": "ok", "stats": stats}

    @api.get("/documents", response_model=list[DocumentInfo])
    async def list_documents(request: Request) -> list[DocumentInfo]:
        instance: SmolRag = request.app.state.rag
        docs = await instance.list_documents()
        return [
            DocumentInfo(
                doc_id=d.doc_id,
                relative_path=d.relative_path,
                doc_type=d.doc_type,
                title=d.title,
                updated_at=d.updated_at,
            )
            for d in docs
        ]

    @api.post("/ingest", response_model=IngestStats)
    async def ingest_endpoint(request: Request) -> IngestStats:
        instance: SmolRag = request.app.state.rag
        try:
            return await instance.ingest()
        except Exception as exc:
            logger.exception("Unhandled exception in /ingest endpoint: %s", exc)
            raise HTTPException(status_code=500, detail="Internal server error") from None

    @api.post("/query", response_model=QueryResponse)
    async def query_endpoint(payload: QueryRequest, request: Request) -> QueryResponse:
        mode = _resolve_query_mode(payload)
        instance: SmolRag = request.app.state.rag
        try:
            res = await instance.query(
                payload.text.strip(),
                mode=mode,
                use_cache=payload.use_cache,
            )
            return QueryResponse(
                result=res.answer,
                mode_used=res.mode_used,
                citations=res.citations if payload.include_sources else [],
                hydrated_operations=res.hydrated_operations,
                usage=res.usage,
                latency_ms=res.latency_ms,
                cached=res.cached,
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Unhandled exception in /query endpoint: %s", exc)
            raise HTTPException(status_code=500, detail="Internal server error") from None

    return api


app = create_app()
