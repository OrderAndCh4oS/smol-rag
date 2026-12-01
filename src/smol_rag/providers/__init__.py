from __future__ import annotations

from dataclasses import dataclass

from smol_rag.config import EmbeddingConfig, RerankConfig, RoleModelConfig, Settings
from smol_rag.providers.anthropic import AnthropicChatProvider
from smol_rag.providers.base import (
    ChatMessage,
    ChatProvider,
    ChatResponse,
    EmbeddingProvider,
    ProviderError,
    RankedItem,
    RerankProvider,
    StructuredOutputError,
)
from smol_rag.providers.cache import CacheBackend, CachedChatProvider, CachedEmbeddingProvider
from smol_rag.providers.google import GoogleChatProvider, GoogleEmbeddingProvider
from smol_rag.providers.openai_compat import (
    OpenAICompatChatProvider,
    OpenAICompatEmbeddingProvider,
)
from smol_rag.providers.rerank import HttpReranker, LlmReranker, NoOpReranker


def build_chat_provider(
    config: RoleModelConfig,
    *,
    cache: CacheBackend | None = None,
) -> ChatProvider:
    if config.provider == "openai_compat":
        provider: ChatProvider = OpenAICompatChatProvider(config)
    elif config.provider == "anthropic":
        provider = AnthropicChatProvider(config)
    elif config.provider == "google":
        provider = GoogleChatProvider(config)
    else:
        raise ProviderError(f"Unsupported chat provider: {config.provider}")
    return CachedChatProvider(provider, cache) if cache is not None else provider


def build_embedding_provider(
    config: EmbeddingConfig,
    *,
    cache: CacheBackend | None = None,
) -> EmbeddingProvider:
    if config.provider == "openai_compat":
        provider: EmbeddingProvider = OpenAICompatEmbeddingProvider(config)
    elif config.provider == "google":
        provider = GoogleEmbeddingProvider(config)
    else:
        raise ProviderError(f"Unsupported embedding provider: {config.provider}")
    return CachedEmbeddingProvider(provider, cache) if cache is not None else provider


def build_rerank_provider(
    config: RerankConfig,
    *,
    fast_chat: ChatProvider | None = None,
) -> RerankProvider:
    if config.provider == "none":
        return NoOpReranker()
    if config.provider == "llm":
        if fast_chat is None:
            raise ProviderError("fast_chat provider is required when reranker.provider == 'llm'.")
        return LlmReranker(fast_chat)
    if config.provider == "http":
        return HttpReranker(config)
    raise ProviderError(f"Unsupported rerank provider: {config.provider}")


@dataclass
class ProviderRegistry:
    fast: ChatProvider
    synthesis: ChatProvider
    complex: ChatProvider
    embedding: EmbeddingProvider
    reranker: RerankProvider

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        cache: CacheBackend | None = None,
    ) -> ProviderRegistry:
        fast = build_chat_provider(settings.llm_fast, cache=cache)
        synthesis = build_chat_provider(settings.llm_synthesis, cache=cache)
        complex_provider = (
            build_chat_provider(settings.llm_complex, cache=cache)
            if settings.llm_complex is not None
            else synthesis
        )
        embedding = build_embedding_provider(settings.embedding, cache=cache)
        reranker = build_rerank_provider(settings.reranker, fast_chat=fast)
        return cls(
            fast=fast,
            synthesis=synthesis,
            complex=complex_provider,
            embedding=embedding,
            reranker=reranker,
        )

    async def aclose(self) -> None:
        seen: set[int] = set()
        for provider in (self.fast, self.synthesis, self.complex, self.embedding, self.reranker):
            if id(provider) not in seen:
                seen.add(id(provider))
                await provider.aclose()


__all__ = [
    "AnthropicChatProvider",
    "CacheBackend",
    "CachedChatProvider",
    "CachedEmbeddingProvider",
    "ChatMessage",
    "ChatProvider",
    "ChatResponse",
    "EmbeddingProvider",
    "GoogleChatProvider",
    "GoogleEmbeddingProvider",
    "HttpReranker",
    "LlmReranker",
    "NoOpReranker",
    "OpenAICompatChatProvider",
    "OpenAICompatEmbeddingProvider",
    "ProviderError",
    "ProviderRegistry",
    "RankedItem",
    "RerankProvider",
    "StructuredOutputError",
    "build_chat_provider",
    "build_embedding_provider",
    "build_rerank_provider",
]
