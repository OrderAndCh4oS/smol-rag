from __future__ import annotations

import math
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

_ENCODER = None
_ENCODER_FAILED = False


def _get_encoder():
    global _ENCODER, _ENCODER_FAILED
    if _ENCODER is not None or _ENCODER_FAILED:
        return _ENCODER
    try:
        import tiktoken

        _ENCODER = tiktoken.get_encoding("o200k_base")
    except Exception:
        # Offline or air-gapped environment without cached BPE file; use heuristic fallback.
        _ENCODER_FAILED = True
        _ENCODER = None
    return _ENCODER


def count_tokens(text: str) -> int:
    """Estimate token count safely across all model families and special-token strings."""
    if not text:
        return 0
    encoder = _get_encoder()
    if encoder is not None:
        try:
            return len(encoder.encode(text, disallowed_special=()))
        except Exception:
            pass
    # Conservative ~3.6 chars/token heuristic (handles code/JSON/YAML safely across tokenizers).
    return max(1, math.ceil(len(text) / 3.6))


def truncate_text_by_tokens(text: str, max_tokens: int) -> str:
    """Truncate a single text string cleanly to at most max_tokens."""
    if max_tokens <= 0 or not text:
        return ""
    if count_tokens(text) <= max_tokens:
        return text
    encoder = _get_encoder()
    if encoder is not None:
        try:
            tokens = encoder.encode(text, disallowed_special=())
            return encoder.decode(tokens[:max_tokens])
        except Exception:
            pass
    approx_chars = int(max_tokens * 3.5)
    return text[:approx_chars]


def truncate_list_by_tokens(
    items: list[T],
    get_text: Callable[[T], str],
    max_tokens: int,
    *,
    keep_at_least_one: bool = False,
) -> list[T]:
    """Keep leading items whose cumulative token count fits within max_tokens."""
    if max_tokens <= 0 or not items:
        return []
    kept: list[T] = []
    total = 0
    for item in items:
        item_tokens = count_tokens(get_text(item))
        if total + item_tokens > max_tokens:
            if not kept and keep_at_least_one:
                kept.append(item)
            break
        kept.append(item)
        total += item_tokens
    return kept
