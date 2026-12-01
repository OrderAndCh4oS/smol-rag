from __future__ import annotations

import asyncio
import json
from pathlib import Path

from pydantic import BaseModel, Field

from smol_rag.ingestion.pipeline import discover_files
from smol_rag.providers.base import ChatMessage
from smol_rag.rag import SmolRag
from smol_rag.tokens import truncate_text_by_tokens


class _GeneratedPair(BaseModel):
    pull_quote: str
    query: str
    response: str


class _DocEvalPairs(BaseModel):
    pairs: list[_GeneratedPair] = Field(default_factory=list)


async def generate_eval_dataset(
    rag: SmolRag,
    docs_dir: Path | str,
    output_path: Path | str,
    *,
    pairs_per_doc: int = 5,
    concurrency: int = 4,
) -> list[dict[str, str]]:
    """Generate a structured evaluation Q&A dataset from Markdown and OpenAPI docs."""
    files = discover_files(Path(docs_dir))
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _gen(rel_path: str, abs_path: Path) -> list[dict[str, str]]:
        async with sem:
            text = truncate_text_by_tokens(abs_path.read_text(encoding="utf-8"), 4000)
            messages = [
                ChatMessage(
                    role="system",
                    content=(
                        f"Generate up to {pairs_per_doc} realistic technical evaluation Q&A pairs from this document. "
                        "Each item must include an exact pull_quote from the source, a developer question that cannot "
                        "be answered without reading the doc (including code/API details when present), and a concise expected response."
                    ),
                ),
                ChatMessage(role="user", content=f"Source: {rel_path}\n\n{text}"),
            ]
            parsed, _ = await rag.providers.fast.complete_structured(messages, _DocEvalPairs, temperature=0.2)
            return [
                {
                    "source_path": rel_path,
                    "pull_quote": p.pull_quote,
                    "query": p.query,
                    "response": p.response,
                }
                for p in parsed.pairs
            ]

    nested = await asyncio.gather(*(_gen(rel, p) for rel, p in files))
    flat = [item for sublist in nested for item in sublist]
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(flat, indent=2), encoding="utf-8")
    return flat
