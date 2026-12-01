from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from smol_rag.models import QueryMode
from smol_rag.providers.base import ChatMessage
from smol_rag.rag import SmolRag


class _JudgeVerdict(BaseModel):
    accurate: bool
    reason: str = ""


async def judge_answer(
    rag: SmolRag,
    *,
    query: str,
    response: str,
    reference: str,
    votes: int = 1,
) -> tuple[bool, list[str]]:
    """Structured-output LLM judge (no fragile 'yes'/'no' string checks or ZeroDivisionError)."""
    messages = [
        ChatMessage(
            role="system",
            content=(
                "You are a strict RAG evaluator. Determine whether <response> accurately answers <query> "
                "in a way that is faithful to and supported by <reference>. "
                "Set accurate=true only if the core factual claims match <reference> without contradicting it."
            ),
        ),
        ChatMessage(
            role="user",
            content=(
                f"<query>\n{query}\n</query>\n\n"
                f"<response>\n{response}\n</response>\n\n"
                f"<reference>\n{reference}\n</reference>"
            ),
        ),
    ]
    tasks = [
        rag.providers.fast.complete_structured(messages, _JudgeVerdict, temperature=0.0, use_cache=False)
        for _ in range(max(1, votes))
    ]
    verdicts = await asyncio.gather(*tasks, return_exceptions=True)

    positives = 0
    valid = 0
    reasons: list[str] = []
    for v in verdicts:
        if isinstance(v, Exception):
            reasons.append(f"judge_error: {v}")
            continue
        parsed, _ = v
        valid += 1
        if parsed.accurate:
            positives += 1
        if parsed.reason:
            reasons.append(parsed.reason)

    if valid == 0:
        return False, reasons
    return (positives / valid) > 0.5, reasons


async def evaluate_dataset(
    rag: SmolRag,
    dataset_path: Path | str,
    *,
    modes: list[QueryMode] | None = None,
    limit: int | None = None,
    votes: int = 1,
    concurrency: int = 4,
) -> dict[str, Any]:
    """Benchmark one or more query modes side-by-side on accuracy, latency, and token usage."""
    raw = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    rows = raw[:limit] if limit is not None else raw
    selected_modes: list[QueryMode] = modes or ["vector", "hybrid_kg", "mix"]

    if not rows:
        return {"dataset_size": 0, "modes": {}}

    sem = asyncio.Semaphore(max(1, concurrency))
    summary: dict[str, Any] = {"dataset_size": len(rows), "modes": {}}

    for mode in selected_modes:
        async def _eval_row(row: dict[str, Any], target_mode: QueryMode = mode) -> dict[str, Any]:
            async with sem:
                q_res = await rag.query(row["query"], mode=target_mode, use_cache=False)
                reference = row.get("pull_quote") or row.get("response") or ""
                ok, reasons = await judge_answer(
                    rag,
                    query=row["query"],
                    response=q_res.answer,
                    reference=reference,
                    votes=votes,
                )
                return {
                    "query": row["query"],
                    "accurate": ok,
                    "mode_used": q_res.mode_used,
                    "latency_ms": q_res.latency_ms,
                    "input_tokens": q_res.usage.input_tokens,
                    "output_tokens": q_res.usage.output_tokens,
                    "citations": len(q_res.citations),
                    "reasons": reasons,
                }

        details = await asyncio.gather(*(_eval_row(row) for row in rows))
        total = len(details)
        acc = sum(1 for d in details if d["accurate"]) / total
        avg_lat = sum(d["latency_ms"] for d in details) / total
        total_in = sum(d["input_tokens"] for d in details)
        total_out = sum(d["output_tokens"] for d in details)
        summary["modes"][mode] = {
            "accuracy": round(acc, 4),
            "avg_latency_ms": round(avg_lat, 2),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "items": details,
        }

    return summary
