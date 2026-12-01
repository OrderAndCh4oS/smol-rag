from __future__ import annotations

from typing import Any

import httpx
from pydantic import BaseModel, Field

from smol_rag.config import RerankConfig
from smol_rag.providers.base import ChatMessage, ChatProvider, ProviderError, RankedItem
from smol_rag.tokens import truncate_text_by_tokens


class NoOpReranker:
    """Pass-through reranker preserving existing retrieval order at zero cost."""

    model_id = "rerank:none"

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[RankedItem]:
        del query
        limit = min(top_n, len(documents))
        return [RankedItem(index=i, score=1.0 / (i + 1)) for i in range(limit)]

    async def aclose(self) -> None:
        return None


class _LlmScoreEntry(BaseModel):
    index: int
    score: float = Field(ge=0.0, le=10.0)


class _LlmRerankOutput(BaseModel):
    rankings: list[_LlmScoreEntry] = Field(default_factory=list)


class LlmReranker:
    """Model-agnostic reranker powered by any configured ChatProvider."""

    def __init__(self, chat_provider: ChatProvider) -> None:
        self.chat = chat_provider
        self.model_id = f"rerank:llm:{chat_provider.model_id}"

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[RankedItem]:
        if not documents or top_n <= 0:
            return []
        formatted = "\n\n".join(
            f"[{i}] {truncate_text_by_tokens(doc, 300)}" for i, doc in enumerate(documents)
        )
        messages = [
            ChatMessage(
                role="system",
                content=(
                    "You are a precision search reranker. Score each numbered passage from 0.0 (irrelevant) "
                    "to 10.0 (directly answers or provides critical context for the query). "
                    "Return scores for the most relevant passages ordered best-first."
                ),
            ),
            ChatMessage(
                role="user",
                content=f"Query: {query}\n\nPassages:\n{formatted}",
            ),
        ]
        try:
            parsed, _ = await self.chat.complete_structured(messages, _LlmRerankOutput, temperature=0.0)
        except Exception:
            return await NoOpReranker().rerank(query, documents, top_n=top_n)

        seen: set[int] = set()
        items: list[RankedItem] = []
        for entry in sorted(parsed.rankings, key=lambda x: x.score, reverse=True):
            if 0 <= entry.index < len(documents) and entry.index not in seen:
                seen.add(entry.index)
                items.append(RankedItem(index=entry.index, score=entry.score / 10.0))
        # Append unranked tail in original order if model omitted indices.
        for idx in range(len(documents)):
            if len(items) >= top_n:
                break
            if idx not in seen:
                items.append(RankedItem(index=idx, score=0.0))
        return items[:top_n]

    async def aclose(self) -> None:
        return None


class HttpReranker:
    """
    Generic HTTP reranker supporting standard /rerank APIs
    (Voyage AI, Cohere, Jina, HuggingFace TEI, OpenRouter).
    """

    def __init__(self, config: RerankConfig, client: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self.model_id = f"rerank:http:{config.model or 'default'}"
        if not config.base_url:
            raise ProviderError("reranker.base_url is required when reranker.provider == 'http'.")
        self.url = config.base_url
        self.api_key = config.get_api_key()
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(timeout=config.timeout_seconds)

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[RankedItem]:
        if not documents or top_n <= 0:
            return []
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"

        body: dict[str, Any] = {
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
        }
        if self.config.model:
            body["model"] = self.config.model

        try:
            resp = await self.client.post(self.url, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise ProviderError(f"HTTP reranker request failed ({self.model_id}): {exc}") from exc

        # Normalize responses from Cohere/Jina ("results"), Voyage ("data"), or TEI (list).
        raw_items = data if isinstance(data, list) else (data.get("results") or data.get("data") or [])
        ranked: list[RankedItem] = []
        for entry in raw_items:
            idx = entry.get("index")
            score = entry.get("relevance_score", entry.get("score", 0.0))
            if isinstance(idx, int) and 0 <= idx < len(documents):
                ranked.append(RankedItem(index=idx, score=float(score)))
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:top_n]

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()
