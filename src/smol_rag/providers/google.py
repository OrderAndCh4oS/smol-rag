from __future__ import annotations

import json
from typing import Any, TypeVar

import httpx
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

T = TypeVar("T", bound=BaseModel)

_DEFAULT_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"


def _is_retryable_http(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {408, 409, 429, 500, 502, 503, 504}
    return False


def _model_path(model: str) -> str:
    return model if model.startswith("models/") else f"models/{model}"


class GoogleChatProvider:
    """Async Google Gemini REST provider with structured JSON output support."""

    def __init__(self, config: RoleModelConfig, client: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self.model_id = f"google:{config.model}"
        self.base_url = (config.get_base_url() or _DEFAULT_GEMINI_URL).rstrip("/")
        self.api_key = config.get_api_key()
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(timeout=config.timeout_seconds)

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise ProviderError("GEMINI_API_KEY (or GOOGLE_API_KEY) is required for the google provider.")
        return {
            "x-goog-api-key": self.api_key,
            "content-type": "application/json",
        }

    @staticmethod
    def _format_body(
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        extra_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "system":
                system_parts.append({"text": msg.content})
            else:
                role = "model" if msg.role == "assistant" else "user"
                contents.append({"role": role, "parts": [{"text": msg.content}]})

        gen_cfg: dict[str, Any] = dict(extra_params or {})
        if temperature is not None:
            gen_cfg["temperature"] = temperature
        if max_tokens is not None:
            gen_cfg["maxOutputTokens"] = max_tokens
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        body: dict[str, Any] = {"contents": contents}
        if system_parts:
            body["systemInstruction"] = {"parts": system_parts}
        if gen_cfg:
            body["generationConfig"] = gen_cfg
        return body

    @staticmethod
    def _parse_usage(data: dict[str, Any]) -> TokenUsage:
        meta = data.get("usageMetadata") or {}
        return TokenUsage(
            input_tokens=int(meta.get("promptTokenCount", 0)),
            output_tokens=int(meta.get("candidatesTokenCount", 0)),
            cached_tokens=int(meta.get("cachedContentTokenCount", 0)),
        )

    async def _post_generate(self, body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/{_model_path(self.config.model)}:generateContent"

        async def _call():
            resp = await self.client.post(url, headers=self._headers(), json=body)
            resp.raise_for_status()
            return resp.json()

        try:
            return await retry_async(
                _call,
                max_retries=self.config.max_retries,
                should_retry=_is_retryable_http,
            )
        except Exception as exc:
            raise ProviderError(f"Google Gemini request failed ({self.model_id}): {exc}") from exc

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_cache: bool = True,
    ) -> ChatResponse:
        del use_cache
        body = self._format_body(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_params=self.config.extra_params,
        )
        data = await self._post_generate(body)
        candidates = data.get("candidates") or []
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        text = "".join(p.get("text", "") for p in parts)
        return ChatResponse(content=text, usage=self._parse_usage(data), model_id=self.model_id)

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
        schema_prompt = (
            "Respond with valid JSON conforming strictly to this schema:\n"
            f"{json.dumps(schema.model_json_schema(), indent=2)}"
        )
        augmented = list(messages)
        if augmented and augmented[0].role == "system":
            augmented[0] = ChatMessage(
                role="system",
                content=f"{augmented[0].content}\n\n{schema_prompt}",
            )
        else:
            augmented.insert(0, ChatMessage(role="system", content=schema_prompt))

        body = self._format_body(
            augmented,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
            extra_params=self.config.extra_params,
        )
        data = await self._post_generate(body)
        candidates = data.get("candidates") or []
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        raw_text = "".join(p.get("text", "") for p in parts)
        usage = self._parse_usage(data)
        try:
            return validate_json_to_model(raw_text, schema), usage
        except (json.JSONDecodeError, ValidationError):
            return await complete_structured_with_repair(
                lambda msgs: self.complete(msgs, temperature=temperature, max_tokens=max_tokens),
                messages,
                schema,
            )

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()


class GoogleEmbeddingProvider:
    """Async Google Gemini embedding provider with asymmetric query/document task types."""

    def __init__(self, config: EmbeddingConfig, client: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self.model_id = f"google:{config.model}"
        self.dimensions: int | None = config.dimensions
        self.base_url = (config.get_base_url() or _DEFAULT_GEMINI_URL).rstrip("/")
        self.api_key = config.get_api_key()
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(timeout=config.timeout_seconds)

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise ProviderError("GEMINI_API_KEY (or GOOGLE_API_KEY) is required for google embeddings.")
        return {
            "x-goog-api-key": self.api_key,
            "content-type": "application/json",
        }

    async def _batch_embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []
        model_ref = _model_path(self.config.model)
        url = f"{self.base_url}/{model_ref}:batchEmbedContents"
        batch_limit = min(self.config.batch_size, 100)
        vectors: list[list[float]] = []

        for i in range(0, len(texts), batch_limit):
            chunk = texts[i : i + batch_limit]
            requests_payload = []
            for text in chunk:
                req: dict[str, Any] = {
                    "model": model_ref,
                    "content": {"parts": [{"text": text if text.strip() else " "}]},
                    "taskType": task_type,
                }
                if self.config.dimensions is not None:
                    req["outputDimensionality"] = self.config.dimensions
                requests_payload.append(req)

            async def _call(body=requests_payload):
                resp = await self.client.post(
                    url,
                    headers=self._headers(),
                    json={"requests": body},
                )
                resp.raise_for_status()
                return resp.json()

            try:
                data = await retry_async(
                    _call,
                    max_retries=self.config.max_retries,
                    should_retry=_is_retryable_http,
                )
            except Exception as exc:
                raise ProviderError(f"Google embedding failed ({self.model_id}): {exc}") from exc

            for emb in data.get("embeddings", []):
                vec = list(emb.get("values", []))
                if vec and self.dimensions is None:
                    self.dimensions = len(vec)
                vectors.append(vec)
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self._batch_embed([text], task_type="RETRIEVAL_QUERY")
        return vectors[0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._batch_embed(texts, task_type="RETRIEVAL_DOCUMENT")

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
        if self._owns_client:
            await self.client.aclose()
