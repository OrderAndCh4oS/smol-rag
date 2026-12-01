from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

from smol_rag.prompts import build_route_query_messages
from smol_rag.providers.base import ChatProvider

ResolvedMode = Literal["vector", "local_kg", "global_kg", "hybrid_kg", "mix", "openapi"]

_API_PATTERN = re.compile(
    r"(\b(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s+/|\bopenapi\b|\bswagger\b|\bendpoint\b|\bstatus\s+code\b|\brequest\s+body\b|\bresponse\s+schema\b|/(?:api|v[0-9]+)/[A-Za-z0-9_{}/-]+)",
    re.IGNORECASE,
)
_GLOBAL_PATTERN = re.compile(
    r"\b(overview|architecture|compare|across all|all components|high[- ]level|how do .* connect|relationship between|summarize everything)\b",
    re.IGNORECASE,
)
_MULTI_PART_PATTERN = re.compile(r"\b(and also|as well as|step[- ]by[- ]step|end[- ]to[- ]end|retry|authenticate.*and)\b", re.IGNORECASE)


class RouteDecision(BaseModel):
    mode: ResolvedMode
    use_complex_model: bool = False
    reason: str = ""


class QueryRouter:
    """
    Adaptive query router (GraphRAG-Bench / 2026 best practice):
    Routes simple lookups to fast single-shot hybrid search, API spec queries to OpenAPI hydration,
    and genuinely multi-hop / cross-document queries to KG or gated parallel mix retrieval.
    """

    def __init__(self, fast_chat: ChatProvider | None = None, *, use_llm_router: bool = False) -> None:
        self.fast_chat = fast_chat
        self.use_llm_router = use_llm_router

    async def route(self, query: str, *, has_openapi: bool, has_kg: bool) -> RouteDecision:
        q = query.strip()
        looks_api = bool(_API_PATTERN.search(q))
        looks_global = bool(_GLOBAL_PATTERN.search(q))
        looks_multi = bool(_MULTI_PART_PATTERN.search(q))

        if has_openapi and looks_api:
            if looks_multi or looks_global:
                return RouteDecision(
                    mode="mix",
                    use_complex_model=True,
                    reason="Combines OpenAPI specification details with multi-step guide context.",
                )
            return RouteDecision(
                mode="openapi",
                use_complex_model=False,
                reason="Targets OpenAPI endpoints, parameters, or schemas.",
            )

        if has_kg and looks_global:
            return RouteDecision(
                mode="hybrid_kg",
                use_complex_model=looks_multi,
                reason="Broad architectural or relational query suited to KG retrieval.",
            )

        if self.use_llm_router and self.fast_chat is not None and (has_kg or has_openapi):
            try:
                decision, _ = await self.fast_chat.complete_structured(
                    build_route_query_messages(q, has_openapi=has_openapi, has_kg=has_kg),
                    RouteDecision,
                    temperature=0.0,
                )
                return decision
            except Exception:
                pass

        if has_kg and looks_multi:
            return RouteDecision(
                mode="mix",
                use_complex_model=True,
                reason="Multi-part query benefits from combined vector + KG retrieval.",
            )

        return RouteDecision(
            mode="vector",
            use_complex_model=False,
            reason="Direct lookup routed to fast Hybrid BM25 + Vector + Rerank.",
        )
