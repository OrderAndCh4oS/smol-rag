from __future__ import annotations

from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from smol_rag.config import RoleModelConfig
from smol_rag.models import TokenUsage
from smol_rag.providers.base import (
    ChatMessage,
    ChatResponse,
    ProviderError,
    complete_structured_with_repair,
    retry_async,
)

T = TypeVar("T", bound=BaseModel)

_DEFAULT_ANTHROPIC_URL = "https://api.anthropic.com"
_ANTHROPIC_VERSION = "2023-06-01"


def _is_retryable_http(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {408, 409, 429, 500, 502, 503, 504, 529}
    return False


class AnthropicChatProvider:
    """Async Anthropic Messages API provider with prompt caching & tool-based structured outputs."""

    def __init__(self, config: RoleModelConfig, client: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self.model_id = f"anthropic:{config.model}"
        self.base_url = (config.get_base_url() or _DEFAULT_ANTHROPIC_URL).rstrip("/")
        self.api_key = config.get_api_key()
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(timeout=config.timeout_seconds)

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise ProviderError("ANTHROPIC_API_KEY is required for the anthropic provider.")
        return {
            "x-api-key": self.api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
            "content-type": "application/json",
        }

    @staticmethod
    def _format_messages(messages: list[ChatMessage]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        system_blocks: list[dict[str, Any]] = []
        convo: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "system":
                block: dict[str, Any] = {"type": "text", "text": msg.content}
                if msg.cache_control:
                    block["cache_control"] = {"type": "ephemeral"}
                system_blocks.append(block)
            else:
                convo.append({"role": msg.role, "content": msg.content})
        return system_blocks, convo

    @staticmethod
    def _parse_usage(data: dict[str, Any]) -> TokenUsage:
        usage = data.get("usage") or {}
        return TokenUsage(
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            cached_tokens=int(usage.get("cache_read_input_tokens", 0)),
        )

    async def _post_messages(self, body: dict[str, Any]) -> dict[str, Any]:
        async def _call():
            resp = await self.client.post(
                f"{self.base_url}/v1/messages",
                headers=self._headers(),
                json=body,
            )
            resp.raise_for_status()
            return resp.json()

        try:
            return await retry_async(
                _call,
                max_retries=self.config.max_retries,
                should_retry=_is_retryable_http,
            )
        except Exception as exc:
            raise ProviderError(f"Anthropic request failed ({self.model_id}): {exc}") from exc

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_cache: bool = True,
    ) -> ChatResponse:
        del use_cache
        system_blocks, convo = self._format_messages(messages)
        body: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": max_tokens or int(self.config.extra_params.get("max_tokens", 4096)),
            "messages": convo,
        }
        if system_blocks:
            body["system"] = system_blocks
        if temperature is not None:
            body["temperature"] = temperature
        for k, v in self.config.extra_params.items():
            if k != "max_tokens":
                body[k] = v

        data = await self._post_messages(body)
        text_parts = [
            block.get("text", "")
            for block in data.get("content", [])
            if block.get("type") == "text"
        ]
        return ChatResponse(
            content="\n".join(part for part in text_parts if part),
            usage=self._parse_usage(data),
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
        system_blocks, convo = self._format_messages(messages)
        tool_name = f"emit_{schema.__name__.lower()}"
        body: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": max_tokens or int(self.config.extra_params.get("max_tokens", 4096)),
            "messages": convo,
            "tools": [
                {
                    "name": tool_name,
                    "description": f"Return structured data matching {schema.__name__}.",
                    "input_schema": schema.model_json_schema(),
                }
            ],
            "tool_choice": {"type": "tool", "name": tool_name},
        }
        if system_blocks:
            body["system"] = system_blocks
        if temperature is not None:
            body["temperature"] = temperature

        data = await self._post_messages(body)
        usage = self._parse_usage(data)
        for block in data.get("content", []):
            if block.get("type") == "tool_use" and block.get("name") == tool_name:
                try:
                    return schema.model_validate(block.get("input", {})), usage
                except ValidationError:
                    break

        return await complete_structured_with_repair(
            lambda msgs: self.complete(msgs, temperature=temperature, max_tokens=max_tokens),
            messages,
            schema,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()
