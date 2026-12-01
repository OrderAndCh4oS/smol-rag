from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel

from smol_rag.config import EmbeddingConfig, RerankConfig, RoleModelConfig
from smol_rag.models import TokenUsage
from smol_rag.providers.anthropic import AnthropicChatProvider
from smol_rag.providers.base import (
    ChatMessage,
    ChatResponse,
    complete_structured_with_repair,
    validate_json_to_model,
)
from smol_rag.providers.cache import CachedChatProvider, CachedEmbeddingProvider
from smol_rag.providers.google import GoogleChatProvider, GoogleEmbeddingProvider
from smol_rag.providers.openai_compat import OpenAICompatChatProvider
from smol_rag.providers.rerank import HttpReranker, LlmReranker
from smol_rag.storage.sqlite_store import SqliteStore
from tests.conftest import DeterministicEmbeddingProvider, FakeChatProvider


class _SampleSchema(BaseModel):
    topic: str
    score: int


@pytest.mark.asyncio
async def test_chat_cache_scopes_by_context_and_respects_use_cache_false(tmp_path: Path):
    store = SqliteStore(tmp_path / "cache.db")
    inner = FakeChatProvider("fake:chat")
    cached = CachedChatProvider(inner, store)

    r1 = await cached.complete(
        [ChatMessage(role="system", content="ctx A"), ChatMessage(role="user", content="same q")],
        use_cache=True,
    )
    r2 = await cached.complete(
        [ChatMessage(role="system", content="ctx B"), ChatMessage(role="user", content="same q")],
        use_cache=True,
    )
    r3 = await cached.complete(
        [ChatMessage(role="system", content="ctx A"), ChatMessage(role="user", content="same q")],
        use_cache=True,
    )
    assert r1.cached is False
    assert r2.cached is False
    assert r3.cached is True
    assert len(inner.complete_calls) == 2

    # use_cache=False must neither hit cache nor overwrite cache.
    r4 = await cached.complete(
        [ChatMessage(role="system", content="ctx C"), ChatMessage(role="user", content="no cache")],
        use_cache=False,
    )
    assert r4.cached is False
    r5 = await cached.complete(
        [ChatMessage(role="system", content="ctx C"), ChatMessage(role="user", content="no cache")],
        use_cache=True,
    )
    assert r5.cached is False
    assert len(inner.complete_calls) == 4
    await store.aclose()


@pytest.mark.asyncio
async def test_embedding_cache_scopes_by_model_and_input_type(tmp_path: Path):
    store = SqliteStore(tmp_path / "emb_cache.db")
    emb_a = CachedEmbeddingProvider(DeterministicEmbeddingProvider("model:a", 16), store)
    emb_b = CachedEmbeddingProvider(DeterministicEmbeddingProvider("model:b", 16), store)

    v_q = await emb_a.embed_query("invoice")
    v_d = await emb_a.embed_documents(["invoice", "invoice"])  # Duplicate in same batch deduped!
    v_b = await emb_b.embed_query("invoice")

    assert len(v_q) == 16
    assert len(v_d) == 2
    assert len(v_b) == 16
    # Query and document have separate cache keys; duplicate inside batch only embeds once.
    assert len(emb_a.inner.query_calls) == 1  # type: ignore[attr-defined]
    assert len(emb_a.inner.doc_calls) == 1  # type: ignore[attr-defined]
    assert emb_a.inner.doc_calls[0] == ["invoice"]  # type: ignore[attr-defined]
    assert len(emb_b.inner.query_calls) == 1  # type: ignore[attr-defined]
    await store.aclose()


@pytest.mark.asyncio
async def test_structured_output_repair_recovers_from_invalid_json():
    replies = iter(["not valid json at all", '{"topic": "openapi", "score": 9}'])

    async def _fake_complete(_messages):
        return ChatResponse(content=next(replies), usage=TokenUsage(input_tokens=10, output_tokens=5))

    parsed, usage = await complete_structured_with_repair(
        _fake_complete,
        [ChatMessage(role="user", content="extract")],
        _SampleSchema,
    )
    assert parsed.topic == "openapi"
    assert parsed.score == 9
    assert usage.input_tokens == 20


@pytest.mark.asyncio
async def test_anthropic_provider_prompt_caching_and_tool_structured_output():
    captured_bodies: list[dict] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "sk-ant-test"
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        if "tools" in body:
            tool_name = body["tools"][0]["name"]
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "tool_use", "name": tool_name, "input": {"topic": "claude", "score": 10}}],
                    "usage": {"input_tokens": 100, "output_tokens": 25, "cache_read_input_tokens": 80},
                },
            )
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "Grounded Claude answer"}],
                "usage": {"input_tokens": 120, "output_tokens": 30, "cache_read_input_tokens": 90},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    cfg = RoleModelConfig(provider="anthropic", model="claude-haiku-5-5", api_key="sk-ant-test")
    provider = AnthropicChatProvider(cfg, client=client)

    resp = await provider.complete(
        [
            ChatMessage(role="system", content="long context", cache_control=True),
            ChatMessage(role="user", content="hello"),
        ]
    )
    assert resp.content == "Grounded Claude answer"
    assert resp.usage.cached_tokens == 90
    assert captured_bodies[0]["system"][0]["cache_control"] == {"type": "ephemeral"}

    parsed, usage = await provider.complete_structured(
        [ChatMessage(role="user", content="extract")],
        _SampleSchema,
    )
    assert parsed.topic == "claude"
    assert parsed.score == 10
    assert usage.cached_tokens == 80
    await client.aclose()


@pytest.mark.asyncio
async def test_google_chat_and_asymmetric_embedding_providers():
    seen_task_types: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "gem-test"
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path.endswith(":batchEmbedContents"):
            for req in body["requests"]:
                seen_task_types.append(req["taskType"])
            return httpx.Response(
                200,
                json={"embeddings": [{"values": [0.1, 0.2, 0.3, 0.4]} for _ in body["requests"]]},
            )
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"topic": "gemini", "score": 8}'}]}}],
                "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 12},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    chat = GoogleChatProvider(
        RoleModelConfig(provider="google", model="gemini-3.5-flash-lite", api_key="gem-test"),
        client=client,
    )
    emb = GoogleEmbeddingProvider(
        EmbeddingConfig(provider="google", model="gemini-embedding-001", dimensions=4, api_key="gem-test"),
        client=client,
    )

    parsed, usage = await chat.complete_structured([ChatMessage(role="user", content="test")], _SampleSchema)
    assert parsed.topic == "gemini"
    assert usage.input_tokens == 40

    q_vec = await emb.embed_query("find invoices")
    d_vecs = await emb.embed_documents(["doc one", "doc two"])
    assert len(q_vec) == 4
    assert len(d_vecs) == 2
    assert seen_task_types == ["RETRIEVAL_QUERY", "RETRIEVAL_DOCUMENT", "RETRIEVAL_DOCUMENT"]
    await client.aclose()


@pytest.mark.asyncio
async def test_http_and_llm_rerankers():
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"results": [{"index": 2, "relevance_score": 0.95}, {"index": 0, "relevance_score": 0.6}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    http_reranker = HttpReranker(
        RerankConfig(provider="http", model="rerank-2.5-lite", base_url="https://rerank.example/v1/rerank", api_key="k"),
        client=client,
    )
    ranked = await http_reranker.rerank("query", ["d0", "d1", "d2"], top_n=2)
    assert [r.index for r in ranked] == [2, 0]
    await client.aclose()

    chat = FakeChatProvider(
        structured_map={
            "_LlmRerankOutput": {"rankings": [{"index": 1, "score": 9.5}, {"index": 0, "score": 3.0}]}
        }
    )
    llm_reranker = LlmReranker(chat)
    llm_ranked = await llm_reranker.rerank("query", ["d0", "d1"], top_n=2)
    assert llm_ranked[0].index == 1
    assert llm_ranked[0].score == pytest.approx(0.95)


def test_openai_compat_reasoning_model_payload_rules_and_trailing_json_tolerance():
    gpt5 = OpenAICompatChatProvider(
        RoleModelConfig(
            provider="openai_compat",
            model="gpt-5-nano",
            api_key="sk-test",
            extra_params={"reasoning_effort": "minimal"},
        )
    )
    payload = gpt5._build_payload([ChatMessage(role="user", content="hi")], temperature=0.0, max_tokens=200)
    assert "temperature" not in payload
    assert "max_tokens" not in payload
    assert payload["max_completion_tokens"] == 200
    assert payload["reasoning_effort"] == "minimal"

    # Non-reasoning models strip reasoning_effort and keep temperature/max_tokens cleanly.
    gpt4 = OpenAICompatChatProvider(
        RoleModelConfig(
            provider="openai_compat",
            model="gpt-4.1-mini",
            api_key="sk-test",
            extra_params={"reasoning_effort": "minimal"},
        )
    )
    payload4 = gpt4._build_payload([ChatMessage(role="user", content="hi")], temperature=0.0, max_tokens=200)
    assert payload4["temperature"] == 0.0
    assert payload4["max_tokens"] == 200
    assert "reasoning_effort" not in payload4

    # Trailing text after valid JSON object must still validate cleanly via raw_decode.
    parsed = validate_json_to_model('{"topic": "rag", "score": 7}\nExtra trailing note.', _SampleSchema)
    assert parsed.topic == "rag"
    assert parsed.score == 7
