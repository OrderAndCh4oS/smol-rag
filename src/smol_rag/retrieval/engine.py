from __future__ import annotations

import asyncio
import time
from typing import Any

from pydantic import BaseModel, Field

from smol_rag.config import Settings
from smol_rag.models import Citation, QueryMode, QueryResult, TokenUsage
from smol_rag.prompts import build_keyword_extraction_messages, build_rag_system_prompt
from smol_rag.providers import ProviderRegistry
from smol_rag.providers.base import ChatMessage
from smol_rag.retrieval.context import build_context_bundle
from smol_rag.retrieval.fusion import blend_scores, reciprocal_rank_fusion
from smol_rag.retrieval.graph_search import (
    hydrate_openapi_operations,
    prune_relational_paths,
    run_dual_node_ppr,
)
from smol_rag.retrieval.router import QueryRouter
from smol_rag.storage.sqlite_store import SqliteStore


class _QueryKeywords(BaseModel):
    high_level_keywords: list[str] = Field(default_factory=list)
    low_level_keywords: list[str] = Field(default_factory=list)


class RetrievalEngine:
    """
    Hybrid + Knowledge Graph + OpenAPI Retrieval Engine:
    - Hybrid Dense + SQLite FTS5 BM25 with Reciprocal Rank Fusion (RRF)
    - Model-agnostic Reranker
    - Parent-Child hydration (full prose + unbroken code blocks)
    - HippoRAG 2 Dual-Node PPR + PathRAG path pruning
    - Deterministic OpenAPI $ref + auth + server hydration + Markdown cross-link pulling
    - Adaptive Query Router with optional complex-model escalation
    """

    def __init__(
        self,
        settings: Settings,
        store: SqliteStore,
        providers: ProviderRegistry,
        *,
        router: QueryRouter | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.providers = providers
        self.router = router or QueryRouter(fast_chat=providers.fast)

    async def _hybrid_parent_search(
        self,
        query: str,
        *,
        top_k_parents: int | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        cfg = self.settings.retrieval
        query_vec = await self.providers.embedding.embed_query(query)

        vec_hits, bm25_hits = await asyncio.gather(
            self.store.search_child_vectors(
                query_vec,
                top_k=cfg.vector_top_k,
                min_score=cfg.min_vector_score,
            ),
            self.store.search_bm25(query, top_k=cfg.bm25_top_k),
        )

        # Fallback: if strict min_vector_score filtered everything out and BM25 is empty, relax threshold slightly.
        if not vec_hits and not bm25_hits:
            vec_hits = await self.store.search_child_vectors(query_vec, top_k=min(5, cfg.vector_top_k), min_score=0.05)

        fused = reciprocal_rank_fusion([vec_hits, bm25_hits], k=cfg.rrf_k)
        if not fused:
            return [], {}

        candidate_ids = [cid for cid, _ in fused[: max(cfg.rerank_top_n * 2, 16)]]
        children_map = await self.store.get_children_by_ids(candidate_ids)
        ordered_children = [children_map[cid] for cid in candidate_ids if cid in children_map]
        if not ordered_children:
            return [], {}

        reranked = await self.providers.reranker.rerank(
            query,
            [c.search_text for c in ordered_children],
            top_n=min(cfg.rerank_top_n, len(ordered_children)),
        )

        # Aggregate child scores into deduplicated Parent Section rankings (Small-to-Big).
        parent_scores: dict[str, float] = {}
        rrf_lookup = dict(fused)
        for item in reranked:
            child = ordered_children[item.index]
            combined = float(item.score) + 0.25 * float(rrf_lookup.get(child.child_id, 0.0))
            prev = parent_scores.get(child.parent_id, -1.0)
            if combined > prev:
                parent_scores[child.parent_id] = combined

        limit = top_k_parents or cfg.final_parent_top_k
        top_parent_ids = [
            pid for pid, _ in sorted(parent_scores.items(), key=lambda x: x[1], reverse=True)[:limit]
        ]
        parents_map = await self.store.get_parents_by_ids(top_parent_ids)
        ordered_parents = [parents_map[pid] for pid in top_parent_ids if pid in parents_map]
        return ordered_parents, parent_scores

    async def _extract_keywords(self, query: str) -> tuple[list[str], list[str], TokenUsage]:
        try:
            parsed, usage = await self.providers.fast.complete_structured(
                build_keyword_extraction_messages(query),
                _QueryKeywords,
                temperature=0.0,
            )
            hl = [k.strip() for k in parsed.high_level_keywords if k.strip()]
            ll = [k.strip() for k in parsed.low_level_keywords if k.strip()]
            return hl, ll, usage
        except Exception:
            return [query], [query], TokenUsage()

    async def _embed_keywords_multi(self, keywords: list[str], fallback_query: str) -> list[list[float]]:
        """
        Embed BOTH the combined keyword phrase AND individual keywords (fixing v1's silent
        dropping of keywords[1:]!). Returns a list of query vectors for RRF fusion.
        """
        clean = [k.strip() for k in keywords if k.strip()]
        if not clean:
            return [await self.providers.embedding.embed_query(fallback_query)]
        phrases = [", ".join(clean)]
        if len(clean) > 1:
            phrases.extend(clean[:6])
        return await asyncio.gather(*(self.providers.embedding.embed_query(p) for p in phrases))

    async def _local_kg_retrieve(
        self,
        query: str,
        low_level_keywords: list[str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
        cfg = self.settings.retrieval
        vecs = await self._embed_keywords_multi(low_level_keywords, query)

        # Search node vectors for every keyword phrase and fuse via RRF.
        ranked_lists = await asyncio.gather(
            *(self.store.search_node_vectors(v, top_k=20, min_score=cfg.min_vector_score * 0.75) for v in vecs)
        )
        fused_nodes = reciprocal_rank_fusion(list(ranked_lists), k=cfg.rrf_k)
        if not fused_nodes:
            return [], [], []

        seed_weights = dict(fused_nodes[:12])
        ppr_scores = run_dual_node_ppr(self.store.graph, seed_weights, alpha=cfg.ppr_alpha)

        # Blend semantic similarity with Dual-Node PPR score (never discard vector relevance!).
        blended = blend_scores(seed_weights, ppr_scores, primary_weight=0.6)
        top_node_ids = [
            nid
            for nid, _ in sorted(blended.items(), key=lambda x: x[1], reverse=True)
            if self.store.graph.has_node(nid)
            and self.store.graph.nodes[nid].get("node_type") not in {"section", "document", "stub"}
        ][:15]

        entities = [
            {
                "node_id": nid,
                "display_name": self.store.graph.nodes[nid].get("display_name", nid),
                "node_type": self.store.graph.nodes[nid].get("node_type", "entity"),
                "description": self.store.graph.nodes[nid].get("description", ""),
                "score": round(blended.get(nid, 0.0), 4),
            }
            for nid in top_node_ids
        ]

        paths = prune_relational_paths(
            self.store.graph,
            seed_node_ids=top_node_ids[:8],
            ppr_scores=ppr_scores,
            max_paths=cfg.max_kg_paths,
        )

        # Collect top section parent_ids ranked by Dual-Node PPR!
        parent_candidates: dict[str, float] = {}
        for nid, score in ppr_scores.items():
            if not self.store.graph.has_node(nid):
                continue
            attrs = self.store.graph.nodes[nid]
            if attrs.get("node_type") == "section":
                parent_candidates[nid] = max(parent_candidates.get(nid, 0.0), score)
            for pid in attrs.get("parent_ids", []):
                if pid:
                    parent_candidates[pid] = max(parent_candidates.get(pid, 0.0), score * 0.9)

        top_parent_ids = [
            pid for pid, _ in sorted(parent_candidates.items(), key=lambda x: x[1], reverse=True)[: cfg.final_parent_top_k]
        ]
        return entities, paths, top_parent_ids

    async def _global_kg_retrieve(
        self,
        query: str,
        high_level_keywords: list[str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
        cfg = self.settings.retrieval
        vecs = await self._embed_keywords_multi(high_level_keywords, query)

        ranked_lists = await asyncio.gather(
            *(self.store.search_edge_vectors(v, top_k=20, min_score=cfg.min_vector_score * 0.75) for v in vecs)
        )
        fused_edges = reciprocal_rank_fusion(list(ranked_lists), k=cfg.rrf_k)
        if not fused_edges:
            return [], [], []

        edge_ids = [eid for eid, _ in fused_edges[:20]]
        edges_map = await self.store.get_edges_by_ids(edge_ids)
        vec_score_map = dict(fused_edges)
        weight_map = {eid: float(edges_map[eid]["weight"]) for eid in edge_ids if eid in edges_map}

        blended_edges = blend_scores(vec_score_map, weight_map, primary_weight=0.7)
        top_edge_ids = [
            eid for eid, _ in sorted(blended_edges.items(), key=lambda x: x[1], reverse=True)[: cfg.max_kg_paths]
            if eid in edges_map
        ]

        graph = self.store.graph
        paths: list[dict[str, Any]] = []
        entity_ids: list[str] = []
        parent_ids: list[str] = []
        for eid in top_edge_ids:
            ed = edges_map[eid]
            src_id, tgt_id = ed["source_id"], ed["target_id"]
            src_name = graph.nodes[src_id].get("display_name", src_id) if graph.has_node(src_id) else src_id
            tgt_name = graph.nodes[tgt_id].get("display_name", tgt_id) if graph.has_node(tgt_id) else tgt_id
            paths.append(
                {
                    "path": f"{src_name} -[{ed['relation_type']}]-> {tgt_name}",
                    "description": ed["description"],
                    "score": round(blended_edges.get(eid, 0.0), 4),
                    "node_ids": [src_id, tgt_id],
                }
            )
            for nid in (src_id, tgt_id):
                if (
                    nid not in entity_ids
                    and graph.has_node(nid)
                    and graph.nodes[nid].get("node_type") not in {"section", "document", "stub"}
                ):
                    entity_ids.append(nid)
            for pid in ed.get("parent_ids", []):
                if pid and pid not in parent_ids:
                    parent_ids.append(pid)

        entities = [
            {
                "node_id": nid,
                "display_name": graph.nodes[nid].get("display_name", nid),
                "node_type": graph.nodes[nid].get("node_type", "entity"),
                "description": graph.nodes[nid].get("description", ""),
                "score": 1.0,
            }
            for nid in entity_ids[:12]
        ]
        return entities, paths, parent_ids[: cfg.final_parent_top_k]

    def _collect_openapi_op_ids(
        self,
        parents: list[dict[str, Any]],
        entities: list[dict[str, Any]],
    ) -> list[str]:
        op_ids: list[str] = []
        graph = self.store.graph
        for p in parents:
            meta = p.get("metadata") or {}
            op_nid = meta.get("operation_node_id")
            if op_nid and op_nid not in op_ids:
                op_ids.append(op_nid)
            # Follow Markdown Section -[:DOCUMENTS_OPERATION]-> Operation cross-links!
            pid = p["parent_id"]
            if graph.has_node(pid):
                for _, tgt, edata in graph.out_edges(pid, data=True):
                    if edata.get("relation_type") == "DOCUMENTS_OPERATION" and tgt not in op_ids:
                        op_ids.append(tgt)
        for ent in entities:
            if ent.get("node_type") == "openapi_operation" and ent["node_id"] not in op_ids:
                op_ids.append(ent["node_id"])
        return op_ids

    async def query(
        self,
        text: str,
        *,
        mode: QueryMode = "auto",
        use_cache: bool | None = None,
    ) -> QueryResult:
        start = time.perf_counter()
        cfg = self.settings.retrieval
        effective_cache = cfg.enable_query_cache if use_cache is None else use_cache
        total_usage = TokenUsage()

        has_openapi = bool(await self.store.get_nodes_by_type("openapi_operation"))
        has_kg = self.store.graph.number_of_edges() > 0

        use_complex = False
        if mode == "auto":
            decision = await self.router.route(text, has_openapi=has_openapi, has_kg=has_kg)
            resolved_mode = decision.mode
            use_complex = decision.use_complex_model
        else:
            resolved_mode = mode

        parents: list[dict[str, Any]] = []
        parent_scores: dict[str, float] = {}
        entities: list[dict[str, Any]] = []
        paths: list[dict[str, Any]] = []
        hydrated_openapi: list[dict[str, Any]] = []
        hydrated_op_labels: list[str] = []

        if resolved_mode == "vector":
            parents, parent_scores = await self._hybrid_parent_search(text)
            op_ids = self._collect_openapi_op_ids(parents, [])
            if op_ids:
                hydrated_openapi, hydrated_op_labels, linked_md_ids = await hydrate_openapi_operations(
                    self.store,
                    op_ids[:3],
                    max_tokens=cfg.max_openapi_hydration_tokens,
                    max_ref_depth=self.settings.ingestion.max_openapi_ref_depth,
                )
                if linked_md_ids:
                    extra = await self.store.get_parents_by_ids(linked_md_ids[:2])
                    for pid, p in extra.items():
                        if pid not in parent_scores:
                            parents.append(p)
                            parent_scores[pid] = 0.5

        elif resolved_mode == "openapi":
            # Tier-1 Discovery (Hybrid BM25+Vector + OpenAPI node search in parallel)
            query_vec = await self.providers.embedding.embed_query(text)
            (hybrid_parents, parent_scores), node_hits = await asyncio.gather(
                self._hybrid_parent_search(text),
                self.store.search_node_vectors(query_vec, top_k=15, min_score=cfg.min_vector_score * 0.5),
            )
            op_ids = self._collect_openapi_op_ids(hybrid_parents, [])
            for nid, _ in node_hits:
                if (
                    self.store.graph.has_node(nid)
                    and self.store.graph.nodes[nid].get("node_type") == "openapi_operation"
                    and nid not in op_ids
                ):
                    op_ids.append(nid)

            # Tier-2 Deterministic $ref + Auth + Linked Guide Hydration!
            hydrated_openapi, hydrated_op_labels, linked_md_ids = await hydrate_openapi_operations(
                self.store,
                op_ids[:4],
                max_tokens=cfg.max_openapi_hydration_tokens,
                max_ref_depth=self.settings.ingestion.max_openapi_ref_depth,
            )
            linked_map = await self.store.get_parents_by_ids(linked_md_ids[:3])
            seen_pids = {p["parent_id"] for p in hydrated_openapi}
            parents = [linked_map[pid] for pid in linked_md_ids if pid in linked_map and pid not in seen_pids]
            for p in hybrid_parents:
                if p["parent_id"] not in seen_pids and all(x["parent_id"] != p["parent_id"] for x in parents):
                    parents.append(p)

        elif resolved_mode in {"local_kg", "global_kg", "hybrid_kg", "mix"}:
            hl_kw, ll_kw, kw_usage = await self._extract_keywords(text)
            total_usage = total_usage + kw_usage

            tasks: list[Any] = []
            task_labels: list[str] = []
            if resolved_mode in {"local_kg", "hybrid_kg", "mix"}:
                tasks.append(self._local_kg_retrieve(text, ll_kw))
                task_labels.append("local")
            if resolved_mode in {"global_kg", "hybrid_kg", "mix"}:
                tasks.append(self._global_kg_retrieve(text, hl_kw))
                task_labels.append("global")
            if resolved_mode == "mix":
                tasks.append(self._hybrid_parent_search(text))
                task_labels.append("vector")

            results = await asyncio.gather(*tasks)

            kg_parent_ids: list[str] = []
            seen_entity_ids: set[str] = set()
            seen_path_strs: set[str] = set()

            for label, res in zip(task_labels, results, strict=True):
                if label == "vector":
                    vec_parents, vec_scores = res
                    parents.extend(vec_parents)
                    parent_scores.update(vec_scores)
                else:
                    ents, rpaths, pids = res
                    for e in ents:
                        if e["node_id"] not in seen_entity_ids:
                            seen_entity_ids.add(e["node_id"])
                            entities.append(e)
                    for p in rpaths:
                        if p["path"] not in seen_path_strs:
                            seen_path_strs.add(p["path"])
                            paths.append(p)
                    for pid in pids:
                        if pid not in kg_parent_ids:
                            kg_parent_ids.append(pid)

            kg_parents_map = await self.store.get_parents_by_ids(kg_parent_ids)
            existing_pids = {p["parent_id"] for p in parents}
            for rank, pid in enumerate(kg_parent_ids):
                if pid in kg_parents_map and pid not in existing_pids:
                    parents.append(kg_parents_map[pid])
                    existing_pids.add(pid)
                    parent_scores[pid] = max(parent_scores.get(pid, 0.0), 0.5 / (rank + 1))

            # Auto-hydrate any referenced OpenAPI operations discovered across Vector or KG!
            op_ids = self._collect_openapi_op_ids(parents, entities)
            if op_ids:
                hydrated_openapi, hydrated_op_labels, linked_md_ids = await hydrate_openapi_operations(
                    self.store,
                    op_ids[:3],
                    max_tokens=cfg.max_openapi_hydration_tokens,
                    max_ref_depth=self.settings.ingestion.max_openapi_ref_depth,
                )
                if linked_md_ids:
                    linked_map = await self.store.get_parents_by_ids(linked_md_ids[:2])
                    for pid, p in linked_map.items():
                        if pid not in existing_pids:
                            parents.append(p)
                            existing_pids.add(pid)
                            parent_scores[pid] = 0.6

        context = build_context_bundle(
            parents[: cfg.final_parent_top_k],
            hydrated_openapi_sections=hydrated_openapi,
            entities=entities,
            paths=paths,
            max_tokens=cfg.max_context_tokens,
        )

        # Build deduplicated Citations for transparency & debugging.
        citations: list[Citation] = []
        seen_cite: set[str] = set()
        for sec in [*hydrated_openapi, *parents[: cfg.final_parent_top_k]]:
            pid = sec["parent_id"]
            if pid in seen_cite:
                continue
            seen_cite.add(pid)
            citations.append(
                Citation(
                    source_path=sec["relative_path"],
                    doc_type=sec["doc_type"],
                    section_path=sec["section_path"],
                    parent_id=pid,
                    score=round(float(parent_scores.get(pid, 1.0)), 4),
                    snippet=sec["content"][:240].replace("\n", " ").strip(),
                    metadata=sec.get("metadata") or {},
                )
            )

        if not context.strip():
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return QueryResult(
                answer="I could not find any supporting information in the indexed documents to answer this question.",
                mode_used=resolved_mode,
                citations=[],
                usage=total_usage,
                latency_ms=elapsed_ms,
                cached=False,
            )

        system_prompt = build_rag_system_prompt(context, language=cfg.language)
        synth_provider = self.providers.complex if use_complex else self.providers.synthesis
        chat_resp = await synth_provider.complete(
            [
                ChatMessage(role="system", content=system_prompt, cache_control=True),
                ChatMessage(role="user", content=text),
            ],
            use_cache=effective_cache,
        )
        total_usage = total_usage + chat_resp.usage
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        return QueryResult(
            answer=chat_resp.content,
            mode_used=resolved_mode,
            citations=citations,
            entities=entities,
            relationships=paths,
            hydrated_operations=hydrated_op_labels,
            usage=total_usage,
            latency_ms=elapsed_ms,
            cached=chat_resp.cached,
        )
