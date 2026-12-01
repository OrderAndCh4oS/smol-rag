from __future__ import annotations

from pathlib import Path

from smol_rag.config import IngestionConfig
from smol_rag.ingestion.code_split import split_code_structurally
from smol_rag.ingestion.crosslink import build_markdown_openapi_crosslinks
from smol_rag.ingestion.markdown import parse_markdown_document
from smol_rag.ingestion.openapi import load_openapi_dict, parse_openapi_document
from smol_rag.storage.sqlite_store import SqliteStore


def test_markdown_keeps_prose_bound_to_code_and_no_tiny_heading_fragments():
    md = """---
title: Auth Guide
---

# Auth Guide

## OAuth Setup

### Token Refresh

Before refreshing, make sure `CLIENT_SECRET` is configured and never log refresh tokens.

```python
import httpx

async def refresh_token(client: httpx.AsyncClient, token: str) -> str:
    resp = await client.post("/oauth/token", json={"refresh_token": token})
    resp.raise_for_status()
    return resp.json()["access_token"]
```

Always cache the new token until `expires_in - 30` seconds.
"""
    parsed = parse_markdown_document("auth.md", md, IngestionConfig())
    # Heading-only ancestors (# Auth Guide, ## OAuth Setup) must be merged forward, not tiny isolated chunks!
    assert len(parsed.parents) == 1
    parent = parsed.parents[0]
    assert "CLIENT_SECRET" in parent.content
    assert "async def refresh_token" in parent.content
    assert "expires_in - 30" in parent.content
    assert "Auth Guide > OAuth Setup > Token Refresh" in parent.section_path

    # Code child carries both breadcrumb and leading prose context!
    code_children = [c for c in parsed.children if c.chunk_kind == "code"]
    assert len(code_children) == 1
    assert "CLIENT_SECRET" in code_children[0].search_text
    assert "refresh_token" in code_children[0].metadata["symbols"]

    # Deterministic symbol & section nodes emitted without any LLM call!
    node_types = {n.node_type for n in parsed.node_contributions}
    assert {"document", "section", "symbol"}.issubset(node_types)


def test_cast_code_splitter_preserves_imports_and_class_header_on_long_python_code():
    methods = "\n\n".join(
        f"    async def method_{i}(self, payload: dict) -> dict:\n"
        f"        \"\"\"Handle step {i} of invoice reconciliation.\"\"\"\n"
        f"        result = {{'step': {i}, 'status': 'ok', 'detail': payload.get('id')}}\n"
        f"        return result"
        for i in range(18)
    )
    long_python = f"import asyncio\nimport httpx\n\nclass BillingService:\n{methods}\n"

    segments = split_code_structurally(long_python, language="python", max_tokens=180)
    assert len(segments) >= 3
    for seg in segments:
        assert "import asyncio" in seg.code
        assert "import httpx" in seg.code
        assert "class BillingService:" in seg.code


def test_example_markdown_corpus_chunk_quality():
    docs_dir = Path("examples/docs")
    md_files = sorted(docs_dir.glob("*.md"))
    assert len(md_files) >= 8

    import re

    total_parents = 0
    for f in md_files:
        parsed = parse_markdown_document(f.name, f.read_text(encoding="utf-8"), IngestionConfig())
        total_parents += len(parsed.parents)
        # No broken v1-style glued headings like "# Title## Overview".
        for p in parsed.parents:
            assert not re.search(r"[A-Za-z0-9.]#{2,6}\s+[A-Z]", p.content)
    # Cohesive parent section count across the v2 example corpus (no tiny heading fragments).
    assert 20 <= total_parents <= 150


def test_openapi_deterministic_graph_handles_refs_cycles_and_security_inheritance():
    spec_path = Path("examples/docs/billing-openapi.yaml")
    raw = spec_path.read_text(encoding="utf-8")
    spec = load_openapi_dict(raw, spec_path.name)
    assert spec is not None

    parsed = parse_openapi_document(spec_path.name, raw, spec, IngestionConfig())
    assert parsed.document.doc_type == "openapi"

    nodes_by_type: dict[str, list] = {}
    for n in parsed.node_contributions:
        nodes_by_type.setdefault(n.node_type, []).append(n)

    op_names = {n.display_name for n in nodes_by_type["openapi_operation"]}
    assert {"GET /health", "POST /v2/invoices", "GET /v2/invoices/{invoice_id}"} == op_names

    schema_names = {n.display_name for n in nodes_by_type["openapi_schema"]}
    assert {"CreateInvoiceRequest", "LineItem", "CategoryNode", "Invoice", "ErrorResponse", "RateLimitError"}.issubset(
        schema_names
    )

    # Verify global BearerAuth inherited by POST /v2/invoices, but NOT by public GET /health (security: [])!
    op_id_map = {n.display_name: n.node_id for n in nodes_by_type["openapi_operation"]}
    auth_edges = [e for e in parsed.edge_contributions if e.relation_type == "REQUIRES_AUTH"]
    auth_sources = {e.source_id for e in auth_edges}
    assert op_id_map["POST /v2/invoices"] in auth_sources
    assert op_id_map["GET /v2/invoices/{invoice_id}"] in auth_sources
    assert op_id_map["GET /health"] not in auth_sources

    # Verify allOf composition edge RateLimitError -> ErrorResponse & circular CategoryNode didn't hang!
    schema_id_map = {n.display_name: n.node_id for n in nodes_by_type["openapi_schema"]}
    composes = [
        (e.source_id, e.target_id)
        for e in parsed.edge_contributions
        if e.relation_type == "COMPOSES_SCHEMA"
    ]
    assert (schema_id_map["RateLimitError"], schema_id_map["ErrorResponse"]) in composes

    # Verify merged $ref parameter Idempotency-Key appears in POST /v2/invoices Operation Card!
    post_cards = [
        c for c in parsed.children if c.chunk_kind == "openapi_operation" and c.metadata.get("operation_id") == "createInvoice"
    ]
    assert len(post_cards) == 1
    assert "Idempotency-Key" in post_cards[0].search_text
    assert "CreateInvoiceRequest" in post_cards[0].search_text
    assert "RateLimitError" in post_cards[0].search_text


async def test_markdown_openapi_crosslinking(tmp_path: Path):
    store = SqliteStore(tmp_path / "xlink.db")
    cfg = IngestionConfig()

    spec_raw = Path("examples/docs/billing-openapi.yaml").read_text(encoding="utf-8")
    spec = load_openapi_dict(spec_raw, "billing-openapi.yaml")
    assert spec is not None
    p_api = parse_openapi_document("billing-openapi.yaml", spec_raw, spec, cfg)

    md_raw = Path("examples/docs/08-billing-api-guide.md").read_text(encoding="utf-8")
    p_md = parse_markdown_document("08-billing-api-guide.md", md_raw, cfg)

    await store.upsert_document(p_api.document, p_api.parents, p_api.children, {}, p_api.node_contributions, p_api.edge_contributions)
    await store.upsert_document(p_md.document, p_md.parents, p_md.children, {}, p_md.node_contributions, p_md.edge_contributions)

    xlinks = await build_markdown_openapi_crosslinks(store)
    rel_types = {e.relation_type for e in xlinks}
    assert "DOCUMENTS_OPERATION" in rel_types
    assert "MENTIONS_SCHEMA" in rel_types

    # Verify POST /v2/invoices is linked from the Markdown integration guide!
    op_nodes = {n["display_name"]: n["node_id"] for n in await store.get_nodes_by_type("openapi_operation")}
    linked_targets = {e.target_id for e in xlinks if e.relation_type == "DOCUMENTS_OPERATION"}
    assert op_nodes["POST /v2/invoices"] in linked_targets
    await store.aclose()


def test_markdown_title_ignores_hash_comments_inside_code_blocks():
    md = """**Title: Custom Guide**

### Intro

```python
# Process documents in batches
def batch_run():
    pass
```
"""
    parsed = parse_markdown_document("11-performance-considerations.md", md, IngestionConfig())
    assert parsed.document.title != "Process documents in batches"
    assert parsed.document.title == "11 performance considerations"


def test_openapi_content_sniffing_works_for_extensionless_logical_paths():
    raw = Path("examples/docs/billing-openapi.yaml").read_text(encoding="utf-8")
    spec = load_openapi_dict(raw, "salable-api/openapi-v3")
    assert spec is not None
    assert spec["info"]["title"] == "Acme Billing API"
