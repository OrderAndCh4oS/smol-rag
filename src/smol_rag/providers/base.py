from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from typing import Any, Literal, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, Field, ValidationError

from smol_rag.models import TokenUsage

T = TypeVar("T", bound=BaseModel)


class ProviderError(RuntimeError):
    """Raised when an upstream LLM, embedding, or rerank provider call fails."""


class StructuredOutputError(ProviderError):
    """Raised when a model fails to produce output matching the target Pydantic schema."""


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str
    cache_control: bool = False


class ChatResponse(BaseModel):
    content: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model_id: str = ""
    cached: bool = False


class RankedItem(BaseModel):
    index: int
    score: float


@runtime_checkable
class ChatProvider(Protocol):
    model_id: str

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_cache: bool = True,
    ) -> ChatResponse: ...

    async def complete_structured(
        self,
        messages: list[ChatMessage],
        schema: type[T],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_cache: bool = True,
    ) -> tuple[T, TokenUsage]: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    model_id: str
    dimensions: int | None

    async def embed_query(self, text: str) -> list[float]: ...

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_document_groups(self, groups: list[list[str]]) -> list[list[list[float]]]: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class RerankProvider(Protocol):
    model_id: str

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[RankedItem]: ...

    async def aclose(self) -> None: ...


def extract_json_payload(text: str) -> str:
    """Extract the most likely JSON object/array substring from a raw LLM reply."""
    stripped = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", stripped, re.IGNORECASE)
    if fence_match:
        stripped = fence_match.group(1).strip()

    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        return stripped

    obj_match = re.search(r"\{[\s\S]*\}", stripped)
    if obj_match:
        return obj_match.group(0)
    arr_match = re.search(r"\[[\s\S]*\]", stripped)
    if arr_match:
        return arr_match.group(0)
    return stripped


def validate_json_to_model(raw_text: str, schema: type[T]) -> T:
    """Parse raw model text as JSON (tolerating trailing text/fences) and validate against a Pydantic schema."""
    payload = extract_json_payload(raw_text)
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        # Handle trailing commentary or extra JSON objects cleanly via raw_decode.
        decoder = json.JSONDecoder()
        start = payload.find("{")
        if start == -1:
            start = payload.find("[")
        if start == -1:
            raise
        data, _ = decoder.raw_decode(payload, start)
    return schema.model_validate(data)


async def complete_structured_with_repair(
    complete_fn: Callable[[list[ChatMessage]], Awaitable[ChatResponse]],
    messages: list[ChatMessage],
    schema: type[T],
) -> tuple[T, TokenUsage]:
    """
    Request JSON conforming to *schema* and perform a single automatic repair retry
    if the model produces invalid JSON or schema validation errors.
    """
    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    instruction = (
        "Respond ONLY with valid JSON matching this JSON Schema (no markdown fences or extra commentary):\n"
        f"{schema_json}"
    )

    augmented = list(messages)
    if augmented and augmented[0].role == "system":
        augmented[0] = ChatMessage(
            role="system",
            content=f"{augmented[0].content}\n\n{instruction}",
            cache_control=augmented[0].cache_control,
        )
    else:
        augmented.insert(0, ChatMessage(role="system", content=instruction))

    first_resp = await complete_fn(augmented)
    total_usage = first_resp.usage
    try:
        parsed = validate_json_to_model(first_resp.content, schema)
        return parsed, total_usage
    except (json.JSONDecodeError, ValidationError) as err:
        repair_messages = [
            *augmented,
            ChatMessage(role="assistant", content=first_resp.content),
            ChatMessage(
                role="user",
                content=(
                    f"Your previous output failed JSON/schema validation with error:\n{err}\n\n"
                    "Return ONLY corrected JSON that strictly satisfies the schema."
                ),
            ),
        ]
        second_resp = await complete_fn(repair_messages)
        total_usage = total_usage + second_resp.usage
        try:
            parsed = validate_json_to_model(second_resp.content, schema)
            return parsed, total_usage
        except (json.JSONDecodeError, ValidationError) as second_err:
            raise StructuredOutputError(
                f"Failed to validate structured output for {schema.__name__} after repair: {second_err}"
            ) from second_err


async def retry_async(
    fn: Callable[[], Awaitable[Any]],
    *,
    max_retries: int = 3,
    base_delay: float = 0.5,
    retryable_exceptions: tuple[type[BaseException], ...] = (Exception,),
    should_retry: Callable[[BaseException], bool] | None = None,
) -> Any:
    """Run an async callable with bounded exponential backoff."""
    attempt = 0
    while True:
        try:
            return await fn()
        except retryable_exceptions as exc:
            attempt += 1
            if attempt > max_retries or (should_retry is not None and not should_retry(exc)):
                raise
            await asyncio.sleep(base_delay * (2 ** (attempt - 1)))
