from __future__ import annotations

import json
from typing import Any, TypeVar

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

from smol_rag.config import EmbeddingConfig, RoleModelConfig
from smol_rag.models import TokenUsage
from smol_rag.providers.base import (
    ChatMessage,
    ChatResponse,
    ProviderError,
    complete_structured_with_repair,
    retry_async,
    validate_json_to_model,
)
from smol_rag.tokens import count_tokens

T = TypeVar("T", bound=BaseModel)


def _is_retryable_openai_error(exc: BaseException) -> bool:
    if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in {408, 409, 429, 500, 502, 503, 504}
    return False


def _extract_openai_usage(response: Any) -> TokenUsage:
    usage = getattr(response, "usage", None)
    if usage is None:
        return TokenUsage()
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    cached = getattr(prompt_details, "cached_tokens", 0) if prompt_details else 0
    return TokenUsage(
        input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        cached_tokens=cached or 0,
    )


def _is_reasoning_style_model(model: str) -> bool:
    """OpenAI GPT-5 and o-series reasoning models disallow custom temperature and legacy max_tokens."""
    low = model.strip().lower().split("/")[-1]
    return low.startswith(("gpt-5", "o1", "o3", "o4"))


def _is_temperature_unsupported(exc: BaseException) -> bool:
    return isinstance(exc, APIStatusError) and exc.status_code == 400 and "temperature" in str(exc).lower()


def _is_max_tokens_unsupported(exc: BaseException) -> bool:
    return isinstance(exc, APIStatusError) and exc.status_code == 400 and "max_tokens" in str(exc).lower()


def _is_reasoning_effort_unsupported(exc: BaseException) -> bool:
    return isinstance(exc, APIStatusError) and exc.status_code == 400 and "reasoning_effort" in str(exc).lower()


class OpenAICompatChatProvider:
    """Async chat provider for OpenAI and OpenAI-compatible servers (Ollama, vLLM, OpenRouter, DeepSeek)."""

    def __init__(self, config: RoleModelConfig, client: AsyncOpenAI | None = None) -> None:
        self.config = config
        self.model_id = f"openai_compat:{config.model}"
        is_reasoning = _is_reasoning_style_model(config.model)
        self._supports_temperature = not is_reasoning
        self._use_max_completion_tokens = is_reasoning
        self._supports_reasoning_effort = is_reasoning
        base_url = config.get_base_url()
        api_key = config.get_api_key() or ("local-no-key" if base_url else None)
        self.client = client or AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=config.timeout_seconds,
            max_retries=0,  # Managed centrally via retry_async
        )

    def _build_payload(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        extra = dict(self.config.extra_params)
        if not self._supports_reasoning_effort:
            extra.pop("reasoning_effort", None)
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            **extra,
        }
        if temperature is not None and self._supports_temperature:
            payload["temperature"] = temperature
        if max_tokens is not None:
            key = "max_completion_tokens" if self._use_max_completion_tokens else "max_tokens"
            payload[key] = max_tokens
        if response_format is not None:
            payload["response_format"] = response_format
        return payload

    async def _create_with_param_fallback(self, payload: dict[str, Any]) -> Any:
        async def _call(p: dict[str, Any]):
            return await self.client.chat.completions.create(**p)

        cur_payload = dict(payload)
        for _ in range(4):
            try:
                return await retry_async(
                    lambda p=cur_payload: _call(p),
                    max_retries=self.config.max_retries,
                    should_retry=_is_retryable_openai_error,
                )
            except APIStatusError as exc:
                if _is_temperature_unsupported(exc) and "temperature" in cur_payload:
                    self._supports_temperature = False
                    cur_payload.pop("temperature", None)
                    continue
                if _is_max_tokens_unsupported(exc) and "max_tokens" in cur_payload:
                    self._use_max_completion_tokens = True
                    cur_payload["max_completion_tokens"] = cur_payload.pop("max_tokens")
                    continue
                if _is_reasoning_effort_unsupported(exc) and "reasoning_effort" in cur_payload:
                    self._supports_reasoning_effort = False
                    cur_payload.pop("reasoning_effort", None)
                    continue
                raise

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_cache: bool = True,
    ) -> ChatResponse:
        del use_cache  # Caching is handled by CachedChatProvider wrapper.
        payload = self._build_payload(messages, temperature=temperature, max_tokens=max_tokens)

        try:
            response = await self._create_with_param_fallback(payload)
        except Exception as exc:
            raise ProviderError(f"OpenAI-compatible completion failed ({self.model_id}): {exc}") from exc

        content = (response.choices[0].message.content or "") if response.choices else ""
        return ChatResponse(
            content=content,
            usage=_extract_openai_usage(response),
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
        del use_cache
        # Attempt native JSON Schema response_format first; gracefully fall back to prompt+repair
        # for OpenAI-compatible servers (e.g. older Ollama/vLLM) that reject json_schema.
        payload = self._build_payload(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": schema.model_json_schema(),
                },
            },
        )

        try:
            response = await self._create_with_param_fallback(payload)
            content = (response.choices[0].message.content or "") if response.choices else ""
            usage = _extract_openai_usage(response)
            return validate_json_to_model(content, schema), usage
        except (APIStatusError, json.JSONDecodeError, ValidationError):
            return await complete_structured_with_repair(
                lambda msgs: self.complete(msgs, temperature=temperature, max_tokens=max_tokens),
                messages,
                schema,
            )
        except Exception as exc:
            raise ProviderError(
                f"OpenAI-compatible structured completion failed ({self.model_id}): {exc}"
            ) from exc

    async def aclose(self) -> None:
        await self.client.close()


class OpenAICompatEmbeddingProvider:
    """Async embedding provider with automatic count & token-budget batching."""

    def __init__(self, config: EmbeddingConfig, client: AsyncOpenAI | None = None) -> None:
        self.config = config
        self.model_id = f"openai_compat:{config.model}"
        self.dimensions: int | None = config.dimensions
        base_url = config.get_base_url()
        api_key = config.get_api_key() or ("local-no-key" if base_url else None)
        self.client = client or AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=config.timeout_seconds,
            max_retries=0,
        )

    def _split_batches(self, texts: list[str]) -> list[list[str]]:
        batches: list[list[str]] = []
        current: list[str] = []
        current_tokens = 0
        for text in texts:
            safe_text = text if text.strip() else " "
            toks = count_tokens(safe_text)
            if current and (
                len(current) >= self.config.batch_size
                or current_tokens + toks > self.config.max_batch_tokens
            ):
                batches.append(current)
                current = []
                current_tokens = 0
            current.append(safe_text)
            current_tokens += toks
        if current:
            batches.append(current)
        return batches

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "input": batch,
            **self.config.extra_params,
        }
        if self.config.dimensions is not None:
            payload["dimensions"] = self.config.dimensions

        async def _call():
            return await self.client.embeddings.create(**payload)

        try:
            response = await retry_async(
                _call,
                max_retries=self.config.max_retries,
                should_retry=_is_retryable_openai_error,
            )
        except Exception as exc:
            raise ProviderError(f"OpenAI-compatible embedding failed ({self.model_id}): {exc}") from exc

        ordered = sorted(response.data, key=lambda item: item.index)
        vectors = [list(item.embedding) for item in ordered]
        if vectors and self.dimensions is None:
            self.dimensions = len(vectors[0])
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self.embed_documents([text])
        return vectors[0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        all_vectors: list[list[float]] = []
        for batch in self._split_batches(texts):
            all_vectors.extend(await self._embed_batch(batch))
        return all_vectors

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
        await self.client.close()
