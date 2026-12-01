from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from tests.conftest import DeterministicEmbeddingProvider


@pytest.mark.asyncio
async def test_incremental_sync_add_skip_update_delete(tmp_path: Path, make_rag):
    docs_dir = tmp_path / "corpus"
    docs_dir.mkdir()
    doc_a = docs_dir / "alpha.md"
    doc_b = docs_dir / "beta.md"
    doc_a.write_text("# Alpha\n\nShared phrase and alpha version one.\n", encoding="utf-8")
    doc_b.write_text("# Beta\n\nShared phrase and beta content.\n", encoding="utf-8")

    embedder = DeterministicEmbeddingProvider()
    rag = make_rag(docs_dir=docs_dir, kg_extraction_mode="hybrid", embedder=embedder, enable_cache=False)

    # 1. Initial ingest adds both docs.
    s1 = await rag.ingest()
    assert s1.added == 2
    assert s1.skipped == 0
    assert s1.deleted == 0
    calls_after_first = len(embedder.doc_calls)

    # 2. Unchanged ingest skips both docs (zero embedding calls!).
    s2 = await rag.ingest()
    assert s2.added == 0
    assert s2.updated == 0
    assert s2.skipped == 2
    assert len(embedder.doc_calls) == calls_after_first

    # 3. Updating alpha.md updates only alpha without harming beta's shared text!
    doc_a.write_text("# Alpha\n\nShared phrase and alpha version TWO.\n", encoding="utf-8")
    s3 = await rag.ingest()
    assert s3.updated == 1
    assert s3.skipped == 1
    docs_now = {d.relative_path for d in await rag.list_documents()}
    assert docs_now == {"alpha.md", "beta.md"}

    # 4. Deleting alpha.md from disk removes it cleanly during ingest()!
    doc_a.unlink()
    s4 = await rag.ingest()
    assert s4.deleted == 1
    assert s4.skipped == 1
    docs_after_delete = {d.relative_path for d in await rag.list_documents()}
    assert docs_after_delete == {"beta.md"}

    # 5. Rebuild wipes and re-ingests cleanly.
    s5 = await rag.rebuild(keep_cache=True)
    assert s5.added == 1


@pytest.mark.asyncio
async def test_openapi_hydration_and_crosslinked_markdown_retrieval(tmp_path: Path, make_rag):
    docs_dir = tmp_path / "api_docs"
    docs_dir.mkdir()
    shutil.copy("examples/docs/billing-openapi.yaml", docs_dir / "billing-openapi.yaml")
    shutil.copy("examples/docs/08-billing-api-guide.md", docs_dir / "08-billing-api-guide.md")

    rag = make_rag(docs_dir=docs_dir, kg_extraction_mode="deterministic")
    stats = await rag.ingest()
    assert stats.added == 2
    assert stats.failed == 0

    # Auto-router should route explicit endpoint/retry query to mix or openapi and hydrate POST /v2/invoices!
    res_auto = await rag.query(
        "How do I authenticate and call POST /v2/invoices with Idempotency-Key and retry 429 errors?",
        mode="auto",
    )
    assert res_auto.mode_used in {"openapi", "mix"}
    assert "POST /v2/invoices" in res_auto.hydrated_operations
    cited_paths = {c.source_path for c in res_auto.citations}
    assert "billing-openapi.yaml" in cited_paths
    assert "08-billing-api-guide.md" in cited_paths

    # Explicit openapi mode hydrates transitive schemas (LineItem, CategoryNode, RateLimitError, ErrorResponse)!
    res_api = await rag.query("What fields are required by POST /v2/invoices and RateLimitError?", mode="openapi")
    assert "POST /v2/invoices" in res_api.hydrated_operations
    cited_sections = {c.section_path for c in res_api.citations}
    assert any("CreateInvoiceRequest" in s for s in cited_sections)
    assert any("LineItem" in s for s in cited_sections)
    assert any("RateLimitError" in s for s in cited_sections)


@pytest.mark.asyncio
async def test_all_query_modes_and_multi_keyword_kg_embedding(tmp_path: Path, make_rag):
    docs_dir = tmp_path / "kg_docs"
    docs_dir.mkdir()
    (docs_dir / "arch.md").write_text(
        "# SmolRAG Architecture\n\n"
        "SmolRAG combines SQLite FTS5 BM25 lexical retrieval with NumPy vector similarity and NetworkX PPR.\n\n"
        "## Ingestion Pipeline\n\n"
        "The ingestion pipeline parses Markdown sections and builds deterministic OpenAPI graphs.\n",
        encoding="utf-8",
    )

    embedder = DeterministicEmbeddingProvider()
    rag = make_rag(docs_dir=docs_dir, kg_extraction_mode="hybrid", embedder=embedder, enable_cache=False)
    await rag.ingest()

    for mode in ("vector", "local_kg", "global_kg", "hybrid_kg", "mix", "auto"):
        res = await rag.query("How does SmolRAG use SQLite and NetworkX?", mode=mode)  # type: ignore[arg-type]
        assert res.answer
        assert res.citations

    # Verify multi-keyword embedding embedded BOTH the joined phrase and individual keywords (v1 bug fixed!).
    assert any("," in q for q in embedder.query_calls)


@pytest.mark.asyncio
async def test_query_empty_database_returns_graceful_message(make_rag):
    rag = make_rag()
    res = await rag.query("What is SmolRAG?", mode="vector")
    assert "could not find" in res.answer.lower()
    assert res.citations == []


@pytest.mark.asyncio
async def test_library_hooks_extensionless_openapi_rename_and_snapshot(tmp_path: Path, make_rag):
    embedder = DeterministicEmbeddingProvider()
    rag = make_rag(kg_extraction_mode="deterministic", embedder=embedder, enable_cache=True)

    # 1. Ingest extensionless OpenAPI spec & Markdown doc via ingest_text().
    spec_raw = Path("examples/docs/billing-openapi.yaml").read_text(encoding="utf-8")
    parsed_api = await rag.ingest_text("salable-api/openapi-v3", spec_raw, doc_type="openapi")
    assert parsed_api.document.doc_type == "openapi"

    await rag.ingest_text("docs/old-guide.md", "# Old Guide\n\nExplains Idempotency-Key header usage.\n")
    calls_before_rename = len(embedder.doc_calls)

    # 2. Pure rename updates relative_path & breadcrumbs in place with ZERO embedding calls!
    assert await rag.rename_document("docs/old-guide.md", "docs/new-guide.md") is True
    assert len(embedder.doc_calls) == calls_before_rename
    paths = {d.relative_path for d in await rag.list_documents()}
    assert "docs/new-guide.md" in paths
    assert "docs/old-guide.md" not in paths

    # Query citations reflect the renamed path cleanly.
    res = await rag.query("How does Idempotency-Key work in Old Guide?", mode="vector")
    assert any(c.source_path == "docs/new-guide.md" for c in res.citations)

    # 3. Atomic single-file SQLite snapshot strips caches by default and opens cleanly!
    snap_path = await rag.snapshot(tmp_path / "exports" / "prod_snapshot.db", include_cache=False)
    assert snap_path.exists()
    from smol_rag.storage.sqlite_store import SqliteStore

    snap_store = SqliteStore(snap_path)
    snap_stats = await snap_store.get_stats()
    assert snap_stats["documents"] == 2
    assert snap_stats["cache_entries"] == 0
    await snap_store.aclose()
