from __future__ import annotations

from pydantic import BaseModel, Field

from smol_rag.ingestion.ids import canonicalize_name, edge_id_for, node_id_for
from smol_rag.models import (
    KgEdgeContribution,
    KgNodeContribution,
    ParentSection,
    TokenUsage,
)
from smol_rag.providers.base import ChatMessage, ChatProvider
from smol_rag.tokens import truncate_text_by_tokens


class ExtractedEntity(BaseModel):
    name: str
    category: str = "concept"
    description: str


class ExtractedRelationship(BaseModel):
    source: str
    target: str
    relation_type: str = "RELATED_TO"
    description: str
    keywords: list[str] = Field(default_factory=list)
    weight: float = Field(default=1.0, ge=0.1, le=10.0)


class ExtractedGraph(BaseModel):
    entities: list[ExtractedEntity] = Field(default_factory=list)
    relationships: list[ExtractedRelationship] = Field(default_factory=list)


async def extract_llm_kg_for_section(
    section: ParentSection,
    chat: ChatProvider,
    *,
    entity_types: list[str],
    relative_path: str,
) -> tuple[list[KgNodeContribution], list[KgEdgeContribution], TokenUsage]:
    """
    Extract entities and relationships from a section using Pydantic Structured Outputs
    with canonical entity resolution (eliminating duplicate-casing and ghost-node bugs).
    """
    text = truncate_text_by_tokens(section.content, 2000)
    if not text.strip():
        return [], [], TokenUsage()

    messages = [
        ChatMessage(
            role="system",
            content=(
                "Extract key technical entities and clear relationships from the provided documentation section. "
                f"Preferred entity categories: {', '.join(entity_types)}. "
                "Use concise, canonical entity names. Every relationship's source and target MUST match "
                "an entity name from the entities list. Only extract facts explicitly stated in the text."
            ),
        ),
        ChatMessage(
            role="user",
            content=f"Source: {relative_path} | Section: {section.section_path}\n\n{text}",
        ),
    ]

    extracted, usage = await chat.complete_structured(messages, ExtractedGraph, temperature=0.0)

    nodes: list[KgNodeContribution] = []
    edges: list[KgEdgeContribution] = []
    canon_to_node_id: dict[str, str] = {}

    for ent in extracted.entities:
        canon = canonicalize_name(ent.name)
        if len(canon) < 2:
            continue
        nid = node_id_for("entity", canon)
        canon_to_node_id[canon] = nid
        nodes.append(
            KgNodeContribution(
                node_id=nid,
                canonical_name=canon,
                display_name=ent.name.strip(),
                node_type="entity",
                description=ent.description.strip(),
                doc_id=section.doc_id,
                parent_id=section.parent_id,
                metadata={"category": ent.category.strip().lower()},
            )
        )
        # Link the dual-node ParentSection to every entity extracted from it!
        edges.append(
            KgEdgeContribution(
                edge_id=edge_id_for(section.parent_id, nid, "MENTIONS_ENTITY"),
                source_id=section.parent_id,
                target_id=nid,
                relation_type="MENTIONS_ENTITY",
                description=f"Section '{section.section_path}' describes {ent.name.strip()}",
                keywords=f"{ent.category.strip().lower()}, {ent.name.strip()}",
                weight=1.0,
                doc_id=section.doc_id,
                parent_id=section.parent_id,
            )
        )

    for rel in extracted.relationships:
        src_canon = canonicalize_name(rel.source)
        tgt_canon = canonicalize_name(rel.target)
        if not src_canon or not tgt_canon or src_canon == tgt_canon:
            continue

        # Never create ghost nodes: ensure both endpoints have typed entity contributions.
        if src_canon not in canon_to_node_id:
            src_nid = node_id_for("entity", src_canon)
            canon_to_node_id[src_canon] = src_nid
            nodes.append(
                KgNodeContribution(
                    node_id=src_nid,
                    canonical_name=src_canon,
                    display_name=rel.source.strip(),
                    node_type="entity",
                    description=rel.description.strip(),
                    doc_id=section.doc_id,
                    parent_id=section.parent_id,
                    metadata={"category": "concept"},
                )
            )
        if tgt_canon not in canon_to_node_id:
            tgt_nid = node_id_for("entity", tgt_canon)
            canon_to_node_id[tgt_canon] = tgt_nid
            nodes.append(
                KgNodeContribution(
                    node_id=tgt_nid,
                    canonical_name=tgt_canon,
                    display_name=rel.target.strip(),
                    node_type="entity",
                    description=rel.description.strip(),
                    doc_id=section.doc_id,
                    parent_id=section.parent_id,
                    metadata={"category": "concept"},
                )
            )

        src_nid = canon_to_node_id[src_canon]
        tgt_nid = canon_to_node_id[tgt_canon]
        rel_type = canonicalize_name(rel.relation_type).upper().replace(" ", "_") or "RELATED_TO"
        edges.append(
            KgEdgeContribution(
                edge_id=edge_id_for(src_nid, tgt_nid, rel_type),
                source_id=src_nid,
                target_id=tgt_nid,
                relation_type=rel_type,
                description=rel.description.strip(),
                keywords=", ".join(k.strip() for k in rel.keywords if k.strip()),
                weight=float(rel.weight),
                doc_id=section.doc_id,
                parent_id=section.parent_id,
            )
        )

    return nodes, edges, usage
