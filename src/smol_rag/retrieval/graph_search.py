from __future__ import annotations

from collections import deque
from typing import Any

import networkx as nx

from smol_rag.storage.sqlite_store import SqliteStore
from smol_rag.tokens import count_tokens


def run_dual_node_ppr(
    graph: nx.DiGraph,
    seed_weights: dict[str, float],
    *,
    alpha: float = 0.85,
) -> dict[str, float]:
    """
    HippoRAG 2–style Personalized PageRank over the dual-node graph (entities/operations + sections).
    Uses an undirected weighted view so signal flows cleanly both from sections->entities and entities->sections.
    """
    if graph.number_of_nodes() == 0 or not seed_weights:
        return {}

    valid_seeds = {nid: max(0.0, float(w)) for nid, w in seed_weights.items() if graph.has_node(nid) and w > 0}
    total = sum(valid_seeds.values())
    if total <= 0.0:
        return {}
    personalization = {nid: w / total for nid, w in valid_seeds.items()}

    undirected = graph.to_undirected()
    try:
        scores = nx.pagerank(undirected, alpha=alpha, personalization=personalization, weight="weight")
        return {str(k): float(v) for k, v in scores.items()}
    except Exception:
        return personalization


def prune_relational_paths(
    graph: nx.DiGraph,
    seed_node_ids: list[str],
    ppr_scores: dict[str, float],
    *,
    max_paths: int = 12,
    max_hops: int = 3,
) -> list[dict[str, Any]]:
    """
    PathRAG-inspired relational path pruning:
    Extracts concise, high-signal multi-hop chains between seed nodes and top PPR neighbors
    instead of dumping noisy 1-hop neighborhood tables into the LLM prompt.
    """
    if graph.number_of_nodes() == 0 or not seed_node_ids:
        return []

    undirected = graph.to_undirected()
    valid_seeds = [nid for nid in seed_node_ids if undirected.has_node(nid)][:8]
    if not valid_seeds:
        return []

    candidate_paths: list[tuple[float, list[str]]] = []
    seen_sigs: set[tuple[str, ...]] = set()

    # 1. Shortest connecting paths between pairs of seed nodes (multi-hop bridges).
    for i, src in enumerate(valid_seeds):
        for tgt in valid_seeds[i + 1 :]:
            try:
                path = nx.shortest_path(undirected, source=src, target=tgt)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
            if 2 <= len(path) <= max_hops + 1:
                sig = tuple(path)
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    score = sum(ppr_scores.get(n, 0.0) for n in path) / len(path)
                    candidate_paths.append((score * 1.3, path))

    # 2. High-PPR 1-hop edges from top seeds (excluding structural HAS_SECTION / NEXT_SECTION clutter).
    ignored_rels = {"HAS_SECTION", "NEXT_SECTION"}
    for src in valid_seeds:
        for nbr in undirected.neighbors(src):
            edge_data = graph.get_edge_data(src, nbr) or graph.get_edge_data(nbr, src) or {}
            if edge_data.get("relation_type") in ignored_rels:
                continue
            sig = tuple(sorted((src, nbr)))
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            edge_weight = float(edge_data.get("weight", 1.0))
            score = (ppr_scores.get(src, 0.0) + ppr_scores.get(nbr, 0.0)) * (1.0 + 0.1 * min(edge_weight, 10.0))
            candidate_paths.append((score, [src, nbr]))

    candidate_paths.sort(key=lambda item: item[0], reverse=True)

    rendered: list[dict[str, Any]] = []
    for score, path in candidate_paths[:max_paths]:
        steps: list[str] = []
        edge_descriptions: list[str] = []
        for u, v in zip(path, path[1:], strict=False):
            u_name = graph.nodes[u].get("display_name", u)
            v_name = graph.nodes[v].get("display_name", v)
            if graph.has_edge(u, v):
                edata = graph.edges[u, v]
                rel = edata.get("relation_type", "RELATED_TO")
                steps.append(f"{u_name} -[{rel}]-> {v_name}")
            elif graph.has_edge(v, u):
                edata = graph.edges[v, u]
                rel = edata.get("relation_type", "RELATED_TO")
                steps.append(f"{u_name} <-[{rel}]- {v_name}")
            else:
                edata = {}
                steps.append(f"{u_name} -- {v_name}")
            desc = str(edata.get("description") or "").strip()
            if desc:
                edge_descriptions.append(desc)

        rendered.append(
            {
                "path": " | ".join(steps),
                "description": "; ".join(dict.fromkeys(edge_descriptions)),
                "score": round(score, 5),
                "node_ids": path,
            }
        )
    return rendered


async def hydrate_openapi_operations(
    store: SqliteStore,
    operation_node_ids: list[str],
    *,
    max_tokens: int = 2500,
    max_ref_depth: int = 4,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """
    Deterministic Tier-2 OpenAPI hydration:
    Starting from matched OpenAPI operation nodes, traverses:
      - REQUIRES_AUTH -> SecurityScheme
      - ACCEPTS_BODY / RETURNS -> Schema
      - Schema -> REFS_SCHEMA / COMPOSES_SCHEMA -> Nested Schema (cycle-safe BFS)
      - Incoming DOCUMENTS_OPERATION <- Linked Markdown Guide Sections
    Returns (hydrated_parent_sections, hydrated_operation_labels, linked_markdown_parent_ids).
    """
    graph = store.graph
    valid_ops = [
        nid
        for nid in dict.fromkeys(operation_node_ids)
        if graph.has_node(nid) and graph.nodes[nid].get("node_type") == "openapi_operation"
    ]
    if not valid_ops:
        return [], [], []

    op_labels: list[str] = []
    ordered_parent_ids: list[str] = []
    linked_md_parent_ids: list[str] = []
    seen_parents: set[str] = set()

    def _add_node_parents(nid: str) -> None:
        for pid in graph.nodes[nid].get("parent_ids", []):
            if pid and pid not in seen_parents:
                seen_parents.add(pid)
                ordered_parent_ids.append(pid)

    # Queue for cycle-safe BFS over schema $ref chains: (node_id, depth).
    schema_queue: deque[tuple[str, int]] = deque()
    visited_schemas: set[str] = set()
    auth_node_ids: list[str] = []

    _REL_PRIORITY = {"ACCEPTS_BODY": 0, "RETURNS": 1, "REQUIRES_AUTH": 2}

    for op_nid in valid_ops:
        op_labels.append(str(graph.nodes[op_nid].get("display_name", op_nid)))
        _add_node_parents(op_nid)

        out_edges = sorted(
            graph.out_edges(op_nid, data=True),
            key=lambda item: (
                _REL_PRIORITY.get(item[2].get("relation_type", ""), 9),
                str((item[2].get("metadata") or {}).get("status_code", "")),
                item[1],
            ),
        )
        for _, target_nid, edata in out_edges:
            rel = edata.get("relation_type", "")
            if rel == "REQUIRES_AUTH":
                if target_nid not in auth_node_ids:
                    auth_node_ids.append(target_nid)
            elif rel in {"ACCEPTS_BODY", "RETURNS"} and target_nid not in visited_schemas:
                visited_schemas.add(target_nid)
                schema_queue.append((target_nid, 0))

        # Incoming cross-links from Markdown guide/code sections!
        for src_nid, _, edata in sorted(graph.in_edges(op_nid, data=True), key=lambda x: x[0]):
            if edata.get("relation_type") == "DOCUMENTS_OPERATION" and src_nid not in linked_md_parent_ids:
                linked_md_parent_ids.append(src_nid)

    # BFS expand transitive schema $refs up to max_ref_depth (deterministically ordered).
    while schema_queue:
        sch_nid, depth = schema_queue.popleft()
        _add_node_parents(sch_nid)
        if depth >= max_ref_depth:
            continue
        for _, next_sch, edata in sorted(graph.out_edges(sch_nid, data=True), key=lambda x: x[1]):
            if edata.get("relation_type") in {"REFS_SCHEMA", "COMPOSES_SCHEMA"} and next_sch not in visited_schemas:
                visited_schemas.add(next_sch)
                schema_queue.append((next_sch, depth + 1))

    # Attach security/spec overview parents after core request/response schemas.
    for auth_nid in auth_node_ids:
        _add_node_parents(auth_nid)

    parents_map = await store.get_parents_by_ids(ordered_parent_ids)
    hydrated: list[dict[str, Any]] = []
    used_tokens = 0
    for pid in ordered_parent_ids:
        parent = parents_map.get(pid)
        if not parent:
            continue
        ptoks = count_tokens(parent["content"])
        if hydrated and used_tokens + ptoks > max_tokens:
            break
        hydrated.append(parent)
        used_tokens += ptoks

    return hydrated, op_labels, linked_md_parent_ids
