from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel

from smol_rag.config import IngestionConfig, RetrievalConfig, Settings, StorageConfig
from smol_rag.models import TokenUsage
from smol_rag.providers import (
    CachedChatProvider,
    CachedEmbeddingProvider,
    NoOpReranker,
    ProviderRegistry,
)
from smol_rag.providers.base import ChatMessage, ChatResponse
from smol_rag.rag import SmolRag
from smol_rag.storage.sqlite_store import SqliteStore

T = TypeVar("T", bound=BaseModel)


class DeterministicEmbeddingProvider:
    """Fast, offline bag-of-tokens hash embedder with real lexical cosine similarity."""

    def __init__(self, model_id: str = "fake:embed-64", dimensions: int = 64) -> None:
        self.model_id = model_id
        self.dimensions: int | None = dimensions
        self.query_calls: list[str] = []
        self.doc_calls: list[list[str]] = []

    def _encode(self, text: str) -> list[float]:
        dim = self.dimensions or 64
        vec = [0.0] * dim
        tokens = re.findall(r"[A-Za-z0-9_/-]{2,}", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % dim
            sign = 1.0 if (digest[2] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return self._encode(text)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls.append(list(texts))
        return [self._encode(t) for t in texts]

    async def embed_document_groups(self, groups: list[list[str]]) -> list[list[list[float]]]:
        return [[self._encode(t) for t in g] for g in groups]

    async def aclose(self) -> None:
        return None


class FakeChatProvider:
    """Deterministic async ChatProvider supporting both free-text and Pydantic structured outputs."""

    def __init__(
        self,
        model_id: str = "fake:chat",
        *,
        reply_fn: Any = None,
        structured_map: dict[str, Any] | None = None,
    ) -> None:
        self.model_id = model_id
        self.reply_fn = reply_fn
        self.structured_map = structured_map or {}
        self.complete_calls: list[list[ChatMessage]] = []
        self.structured_calls: list[tuple[str, list[ChatMessage]]] = []

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_cache: bool = True,
    ) -> ChatResponse:
        del temperature, max_tokens, use_cache
        self.complete_calls.append(messages)
        if self.reply_fn is not None:
            content = self.reply_fn(messages)
        else:
            user_msg = messages[-1].content if messages else ""
            sys_msg = messages[0].content if messages and messages[0].role == "system" else ""
            content = f"Answer to '{user_msg}' (context_len={len(sys_msg)})"
        return ChatResponse(
            content=content,
            usage=TokenUsage(input_tokens=50, output_tokens=20),
            model_id=self.model_id,
        )

    async def complete_structured(
        self,
        messages: list[ChatMessage],
        schema: type[T],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_cache: bool = True,
    ) -> tuple[T, TokenUsage]:
        del temperature, max_tokens, use_cache
        self.structured_calls.append((schema.__name__, messages))
        usage = TokenUsage(input_tokens=30, output_tokens=15)
        if schema.__name__ in self.structured_map:
            handler = self.structured_map[schema.__name__]
            value = handler(messages) if callable(handler) else handler
            return schema.model_validate(value), usage
        if schema.__name__ == "_QueryKeywords":
            q = messages[-1].content if messages else ""
            words = [w for w in re.findall(r"[A-Za-z0-9_/-]{3,}", q)][:5]
            return schema.model_validate({"high_level_keywords": words[:3], "low_level_keywords": words}), usage
        if schema.__name__ == "ExtractedGraph":
            return (
                schema.model_validate(
                    {
                        "entities": [
                            {
                                "name": "SmolRAG",
                                "category": "component",
                                "description": "Lightweight hybrid RAG engine.",
                            },
                            {
                                "name": "SQLite",
                                "category": "component",
                                "description": "Embedded transactional store with FTS5.",
                            },
                        ],
                        "relationships": [
                            {
                                "source": "SmolRAG",
                                "target": "SQLite",
                                "relation_type": "USES",
                                "description": "SmolRAG persists vectors, FTS5, and KG data in SQLite.",
                                "keywords": ["storage", "persistence"],
                                "weight": 2.0,
                            }
                        ],
                    }
                ),
                usage,
            )
        if schema.__name__ == "_JudgeVerdict":
            return schema.model_validate({"accurate": True, "reason": "Matches reference."}), usage
        return schema.model_validate({}), usage

    async def aclose(self) -> None:
        return None


@pytest.fixture
def make_rag(tmp_path: Path):
    """Factory creating completely isolated SmolRag instances backed by tmp_path."""
    created: list[SmolRag] = []

    def _factory(
        *,
        kg_extraction_mode: str = "deterministic",
        docs_dir: Path | None = None,
        fast_chat: FakeChatProvider | None = None,
        synth_chat: FakeChatProvider | None = None,
        embedder: DeterministicEmbeddingProvider | None = None,
        enable_cache: bool = True,
        min_vector_score: float = 0.05,
    ) -> SmolRag:
        db_path = tmp_path / f"smol_{len(created)}.db"
        d_dir = docs_dir or (tmp_path / f"docs_{len(created)}")
        d_dir.mkdir(parents=True, exist_ok=True)

        settings = Settings(
            docs_dir=d_dir,
            ingestion=IngestionConfig(kg_extraction_mode=kg_extraction_mode),  # type: ignore[arg-type]
            retrieval=RetrievalConfig(
                enable_query_cache=enable_cache,
                min_vector_score=min_vector_score,
            ),
            storage=StorageConfig(db_path=db_path, log_level="WARNING"),
        )
        store = SqliteStore(db_path, max_cache_entries=settings.storage.max_cache_entries)
        raw_fast = fast_chat or FakeChatProvider("fake:fast")
        raw_synth = synth_chat or FakeChatProvider("fake:synth")
        raw_emb = embedder or DeterministicEmbeddingProvider()

        providers = ProviderRegistry(
            fast=CachedChatProvider(raw_fast, store) if enable_cache else raw_fast,
            synthesis=CachedChatProvider(raw_synth, store) if enable_cache else raw_synth,
            complex=CachedChatProvider(raw_synth, store) if enable_cache else raw_synth,
            embedding=CachedEmbeddingProvider(raw_emb, store) if enable_cache else raw_emb,
            reranker=NoOpReranker(),
        )
        rag = SmolRag(settings, store=store, providers=providers)
        created.append(rag)
        return rag

    yield _factory

    for rag in created:
        rag.store._conn.close()
