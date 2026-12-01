from __future__ import annotations

import hashlib
import json
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from smol_rag.models import TokenUsage
from smol_rag.providers.base import ChatMessage, ChatProvider, ChatResponse, EmbeddingProvider

T = TypeVar("T", bound=BaseModel)


class CacheBackend(Protocol):
    async def cache_get(self, namespace: str, key: str) -> Any | None: ...
    async def cache_set(self, namespace: str, key: str, value: Any) -> None: ...


def _hash_payload(prefix: str, payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]
    return f"{prefix}_{digest}"


class CachedChatProvider:
    """Caches chat and structured completions scoped by provider, model, messages, and schema."""

    def __init__(self, inner: ChatProvider, cache: CacheBackend) -> None:
        self.inner = inner
        self.cache = cache
        self.model_id = inner.model_id

    def _chat_key(
        self,
        messages: list[ChatMessage],
        temperature: float | None,
        max_tokens: int | None,
        schema_sig: str | None = None,
    ) -> str:
        return _hash_payload(
            "chat",
            {
                "model_id": self.model_id,
                "messages": [{"role": m.role, "content": m.content} for m in messages],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "schema": schema_sig,
            },
        )

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_cache: bool = True,
    ) -> ChatResponse:
        key = self._chat_key(messages, temperature, max_tokens)
        if use_cache:
            cached = await self.cache.cache_get("chat", key)
            if cached is not None:
                return ChatResponse(
                    content=cached["content"],
                    usage=TokenUsage(),
                    model_id=self.model_id,
                    cached=True,
                )

        resp = await self.inner.complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            use_cache=use_cache,
        )
        if use_cache:
            await self.cache.cache_set("chat", key, {"content": resp.content, "model_id": self.model_id})
        return resp

    async def complete_structured(
        self,
        messages: list[ChatMessage],
        schema: type[T],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_cache: bool = True,
    ) -> tuple[T, TokenUsage]:
        schema_sig = json.dumps(schema.model_json_schema(), sort_keys=True)
        key = self._chat_key(messages, temperature, max_tokens, schema_sig=schema_sig)
        if use_cache:
            cached = await self.cache.cache_get("structured", key)
            if cached is not None:
                return schema.model_validate(cached), TokenUsage()

        parsed, usage = await self.inner.complete_structured(
            messages,
            schema,
            temperature=temperature,
            max_tokens=max_tokens,
            use_cache=use_cache,
        )
        if use_cache:
            await self.cache.cache_set("structured", key, parsed.model_dump(mode="json"))
        return parsed, usage

    async def aclose(self) -> None:
        await self.inner.aclose()


class CachedEmbeddingProvider:
    """Caches embeddings scoped by provider, model, dimensions, and asymmetric input_type."""

    def __init__(self, inner: EmbeddingProvider, cache: CacheBackend) -> None:
        self.inner = inner
        self.cache = cache
        self.model_id = inner.model_id

    @property
    def dimensions(self) -> int | None:
        return self.inner.dimensions

    def _emb_key(self, text: str, input_type: str) -> str:
        return _hash_payload(
            "emb",
            {
                "model_id": self.model_id,
                "dimensions": self.inner.dimensions,
                "input_type": input_type,
                "text": text,
            },
        )

    async def embed_query(self, text: str) -> list[float]:
        key = self._emb_key(text, "query")
        cached = await self.cache.cache_get("embedding", key)
        if cached is not None:
            return cached
        vec = await self.inner.embed_query(text)
        await self.cache.cache_set("embedding", key, vec)
        return vec

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        results: list[list[float] | None] = [None] * len(texts)
        uncached_map: dict[str, tuple[str, list[int]]] = {}

        for idx, text in enumerate(texts):
            key = self._emb_key(text, "document")
            cached = await self.cache.cache_get("embedding", key)
            if cached is not None:
                results[idx] = cached
            elif key in uncached_map:
                uncached_map[key][1].append(idx)
            else:
                uncached_map[key] = (text, [idx])

        if uncached_map:
            keys = list(uncached_map.keys())
            unique_texts = [uncached_map[k][0] for k in keys]
            new_vecs = await self.inner.embed_documents(unique_texts)
            for key, vec in zip(keys, new_vecs, strict=True):
                await self.cache.cache_set("embedding", key, vec)
                for idx in uncached_map[key][1]:
                    results[idx] = vec

        return [vec for vec in results if vec is not None]

    async def embed_document_groups(self, groups: list[list[str]]) -> list[list[list[float]]]:
        flat = [chunk for group in groups for chunk in group]
        vectors = await self.embed_documents(flat)
        out: list[list[list[float]]] = []
        idx = 0
        for group in groups:
            out.append(vectors[idx : idx + len(group)])
            idx += len(group)
        return out

    async def aclose(self) -> None:
        await self.inner.aclose()
