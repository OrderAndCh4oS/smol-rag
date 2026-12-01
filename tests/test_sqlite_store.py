from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from smol_rag.models import (
    ChildChunk,
    DocumentRecord,
    KgEdgeContribution,
    KgNodeContribution,
    ParentSection,
)
from smol_rag.storage.sqlite_store import EmbeddingMismatchError, SqliteStore


@pytest.mark.asyncio
async def test_embedding_fingerprint_detects_model_and_dimension_drift(tmp_path: Path):
    store = SqliteStore(tmp_path / "fp.db")
    await store.ensure_embedding_fingerprint("openai_compat:text-embedding-3-small", 1536)
    # Matching fingerprint succeeds.
    await store.ensure_embedding_fingerprint("openai_compat:text-embedding-3-small", 1536)

    with pytest.raises(EmbeddingMismatchError, match="embedding model"):
        await store.ensure_embedding_fingerprint("google:gemini-embedding-001", 1536)

    with pytest.raises(EmbeddingMismatchError, match="dim embeddings"):
        await store.ensure_embedding_fingerprint("openai_compat:text-embedding-3-small", 768)

    await store.aclose()


@pytest.mark.asyncio
async def test_exact_kg_contribution_recomputation_on_shared_delete(tmp_path: Path):
    """
    Regression test: deleting doc_a must remove doc_a's description and weight from shared KG
    nodes/edges while preserving doc_b's exact contribution — and deleting doc_b cleans up completely.
    """
    store = SqliteStore(tmp_path / "kg.db")

    def _make_doc(doc_id: str, path: str, desc: str, weight: float):
        doc = DocumentRecord(doc_id=doc_id, relative_path=path, content_hash=doc_id, doc_type="markdown", title=path)
        parent = ParentSection(
            parent_id=f"p_{doc_id}",
            doc_id=doc_id,
            order_index=0,
            section_path=path,
            content=desc,
            token_count=10,
        )
        child = ChildChunk(
            child_id=f"c_{doc_id}",
            parent_id=parent.parent_id,
            doc_id=doc_id,
            chunk_kind="prose",
            breadcrumb=path,
            search_text=desc,
            token_count=10,
        )
        node_a = KgNodeContribution(
            node_id="node_shared",
            canonical_name="shared_service",
            display_name="SharedService",
            node_type="entity",
            description=desc,
            doc_id=doc_id,
            parent_id=parent.parent_id,
        )
        node_b = KgNodeContribution(
            node_id="node_peer",
            canonical_name="peer_db",
            display_name="PeerDB",
            node_type="entity",
            description="Peer storage",
            doc_id=doc_id,
            parent_id=parent.parent_id,
        )
        edge = KgEdgeContribution(
            edge_id="edge_shared",
            source_id="node_shared",
            target_id="node_peer",
            relation_type="USES",
            description=desc,
            keywords="db",
            weight=weight,
            doc_id=doc_id,
            parent_id=parent.parent_id,
        )
        return doc, [parent], [child], {child.child_id: [1.0, 0.0, 0.0, 0.0]}, [node_a, node_b], [edge]

    await store.upsert_document(*_make_doc("doc_a", "a.md", "From doc A", 3.0))
    await store.upsert_document(*_make_doc("doc_b", "b.md", "From doc B", 2.0))

    assert "From doc A" in store.graph.nodes["node_shared"]["description"]
    assert "From doc B" in store.graph.nodes["node_shared"]["description"]
    assert store.graph.edges["node_shared", "node_peer"]["weight"] == pytest.approx(5.0)

    # Delete doc_a -> doc_a's description and weight MUST vanish cleanly!
    assert await store.delete_document_by_path("a.md") is True
    assert "From doc A" not in store.graph.nodes["node_shared"]["description"]
    assert "From doc B" in store.graph.nodes["node_shared"]["description"]
    assert store.graph.edges["node_shared", "node_peer"]["weight"] == pytest.approx(2.0)

    # Delete doc_b -> shared node & edge completely removed!
    assert await store.delete_document_by_path("b.md") is True
    assert not store.graph.has_node("node_shared")
    assert store.graph.number_of_edges() == 0
    await store.aclose()


@pytest.mark.asyncio
async def test_fts5_bm25_handles_code_symbols_and_api_paths(tmp_path: Path):
    store = SqliteStore(tmp_path / "fts.db")
    doc = DocumentRecord(doc_id="d1", relative_path="guide.md", content_hash="h1", doc_type="markdown", title="Guide")
    parent = ParentSection(
        parent_id="p1",
        doc_id="d1",
        order_index=0,
        section_path="API",
        content="Call POST /v2/invoices with async_upsert_entity_node",
        token_count=15,
    )
    child = ChildChunk(
        child_id="c1",
        parent_id="p1",
        doc_id="d1",
        chunk_kind="code",
        breadcrumb="Guide | API",
        search_text="Call POST /v2/invoices with async_upsert_entity_node and Idempotency-Key",
        token_count=15,
    )
    await store.upsert_document(doc, [parent], [child], {"c1": [1.0, 0.0]}, [], [])

    # Query containing punctuation/special FTS5 characters must never raise OperationalError.
    hits = await store.search_bm25('How to call "POST /v2/invoices" with async_upsert_entity_node? (urgent!)')
    assert hits and hits[0][0] == "c1"
    await store.aclose()


@pytest.mark.asyncio
async def test_lru_cache_bounded_eviction_and_graphml_export(tmp_path: Path):
    store = SqliteStore(tmp_path / "lru.db", max_cache_entries=100)
    await asyncio.gather(*(store.cache_set("chat", f"k_{i}", {"v": i}) for i in range(125)))
    stats = await store.get_stats()
    assert stats["cache_entries"] <= 100

    graph_out = await store.export_graphml(tmp_path / "exports" / "kg.graphml")
    assert graph_out.exists()
    await store.aclose()
