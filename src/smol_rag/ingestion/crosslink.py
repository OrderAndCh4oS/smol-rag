from __future__ import annotations

import re
from typing import Any

from smol_rag.ingestion.ids import edge_id_for
from smol_rag.models import KgEdgeContribution
from smol_rag.storage.sqlite_store import SqliteStore


def _compile_path_template_regex(path_template: str) -> re.Pattern[str]:
    """Turn `/v2/invoices/{invoice_id}/pay` into a regex matching both the template and concrete IDs."""
    parts = re.split(r"(\{[^}]+\})", path_template)
    regex_parts = []
    for part in parts:
        if part.startswith("{") and part.endswith("}"):
            regex_parts.append(r"(?:\{[^/}]+\}|[A-Za-z0-9_.:-]+)")
        else:
            regex_parts.append(re.escape(part))
    return re.compile(r"(?<![A-Za-z0-9_/-])" + "".join(regex_parts) + r"(?![A-Za-z0-9_/-])")


async def build_markdown_openapi_crosslinks(store: SqliteStore) -> list[KgEdgeContribution]:
    """
    Deterministically link Markdown sections & code blocks to OpenAPI operations and schemas
    inside the unified knowledge graph (zero LLM cost).
    """
    operations = await store.get_nodes_by_type("openapi_operation")
    schemas = await store.get_nodes_by_type("openapi_schema")
    if not operations and not schemas:
        return []

    md_parents = await store.get_all_parents_by_doc_type("markdown")
    if not md_parents:
        return []

    op_matchers: list[tuple[dict[str, Any], re.Pattern[str], re.Pattern[str] | None, re.Pattern[str] | None]] = []
    for op in operations:
        meta = op.get("metadata") or {}
        method = str(meta.get("method") or "").upper()
        path = str(meta.get("path") or "")
        op_id = str(meta.get("operation_id") or "")
        if not path or path == "/":
            continue
        path_re = _compile_path_template_regex(path)
        method_path_re = (
            re.compile(rf"\b{re.escape(method)}\s+" + path_re.pattern, re.IGNORECASE)
            if method
            else None
        )
        op_id_re = re.compile(rf"\b{re.escape(op_id)}\b") if len(op_id) >= 4 else None
        op_matchers.append((op, path_re, method_path_re, op_id_re))

    schema_matchers: list[tuple[dict[str, Any], re.Pattern[str]]] = []
    for sch in schemas:
        name = str((sch.get("metadata") or {}).get("schema_name") or sch.get("display_name") or "")
        # Avoid false positives on short generic names like "Id" or "Error".
        if len(name) >= 5:
            schema_matchers.append((sch, re.compile(rf"\b{re.escape(name)}\b")))

    contributions: list[KgEdgeContribution] = []
    seen_edges: set[tuple[str, str]] = set()

    for parent in md_parents:
        parent_id = parent["parent_id"]
        doc_id = parent["doc_id"]
        content = parent["content"]
        section_path = parent["section_path"]

        for op, path_re, method_path_re, op_id_re in op_matchers:
            matched_strong = bool(
                (method_path_re and method_path_re.search(content))
                or (op_id_re and op_id_re.search(content))
            )
            matched_path = matched_strong or bool(path_re.search(content))
            if not matched_path:
                continue
            eid = edge_id_for(parent_id, op["node_id"], "DOCUMENTS_OPERATION")
            if (eid, doc_id) in seen_edges:
                continue
            seen_edges.add((eid, doc_id))
            contributions.append(
                KgEdgeContribution(
                    edge_id=eid,
                    source_id=parent_id,
                    target_id=op["node_id"],
                    relation_type="DOCUMENTS_OPERATION",
                    description=f"Markdown section '{section_path}' documents or calls {op['display_name']}",
                    keywords=f"documentation, example, {op['display_name']}",
                    weight=2.5 if matched_strong else 1.5,
                    doc_id=doc_id,
                    parent_id=parent_id,
                )
            )

        for sch, sch_re in schema_matchers:
            if not sch_re.search(content):
                continue
            eid = edge_id_for(parent_id, sch["node_id"], "MENTIONS_SCHEMA")
            if (eid, doc_id) in seen_edges:
                continue
            seen_edges.add((eid, doc_id))
            contributions.append(
                KgEdgeContribution(
                    edge_id=eid,
                    source_id=parent_id,
                    target_id=sch["node_id"],
                    relation_type="MENTIONS_SCHEMA",
                    description=f"Markdown section '{section_path}' references schema {sch['display_name']}",
                    keywords=f"schema, {sch['display_name']}",
                    weight=1.5,
                    doc_id=doc_id,
                    parent_id=parent_id,
                )
            )

    return contributions
