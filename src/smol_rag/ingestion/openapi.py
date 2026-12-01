from __future__ import annotations

import json
from typing import Any

import yaml

from smol_rag.config import IngestionConfig
from smol_rag.ingestion.ids import canonicalize_name, edge_id_for, node_id_for, sha256_id
from smol_rag.models import (
    ChildChunk,
    DocumentRecord,
    KgEdgeContribution,
    KgNodeContribution,
    ParentSection,
    ParsedDocument,
)
from smol_rag.tokens import count_tokens

_HTTP_METHODS = {"get", "post", "put", "patch", "delete", "options", "head", "trace"}


def load_openapi_dict(
    raw_text: str,
    relative_path: str,
    *,
    force_openapi: bool = False,
) -> dict[str, Any] | None:
    """
    Detect and parse an OpenAPI 3.x or Swagger 2.0 specification (YAML or JSON).
    Supports extensionless logical paths (e.g. `salable-api/openapi-v3`) via content sniffing or force_openapi=True.
    """
    lower = relative_path.lower()
    has_spec_ext = lower.endswith((".yaml", ".yml", ".json"))
    head = raw_text[:1024]
    looks_like_spec = any(
        marker in head for marker in ("openapi:", '"openapi"', "'openapi'", "swagger:", '"swagger"', "'swagger'")
    )
    if not (force_openapi or has_spec_ext or looks_like_spec):
        return None
    stripped = raw_text.lstrip()
    try:
        data = json.loads(raw_text) if (lower.endswith(".json") or stripped.startswith("{")) else yaml.safe_load(raw_text)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if ("openapi" in data or "swagger" in data) and ("paths" in data or "components" in data or "webhooks" in data):
        return data
    return None


def _lookup_json_pointer(root: dict[str, Any], ref: str) -> Any | None:
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return None
    parts = [p.replace("~1", "/").replace("~0", "~") for p in ref[2:].split("/")]
    cur: Any = root
    for part in parts:
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _schema_name_from_ref(ref: str) -> str | None:
    if not isinstance(ref, str):
        return None
    for prefix in ("#/components/schemas/", "#/definitions/"):
        if ref.startswith(prefix):
            return ref[len(prefix) :]
    return None


def _collect_schema_refs(obj: Any, out: set[str] | None = None) -> set[str]:
    found = out if out is not None else set()
    if isinstance(obj, dict):
        ref = obj.get("$ref")
        if isinstance(ref, str):
            name = _schema_name_from_ref(ref)
            if name:
                found.add(name)
        for v in obj.values():
            _collect_schema_refs(v, found)
    elif isinstance(obj, list):
        for item in obj:
            _collect_schema_refs(item, found)
    return found


def _resolve_inline(
    obj: Any,
    root: dict[str, Any],
    *,
    max_depth: int = 3,
    seen: frozenset[str] = frozenset(),
) -> Any:
    """Safely expand $ref pointers up to max_depth with circular-reference protection."""
    if max_depth <= 0:
        if isinstance(obj, dict) and "$ref" in obj:
            return {"$ref": obj["$ref"]}
        return obj

    if isinstance(obj, dict):
        if "$ref" in obj and isinstance(obj["$ref"], str):
            ref = obj["$ref"]
            if ref in seen:
                return {"$circular_ref": ref}
            target = _lookup_json_pointer(root, ref)
            if target is None:
                return obj
            resolved = _resolve_inline(target, root, max_depth=max_depth - 1, seen=seen | {ref})
            # Preserve sibling keywords (OpenAPI 3.1 allows description/summary alongside $ref).
            siblings = {k: v for k, v in obj.items() if k != "$ref"}
            if siblings and isinstance(resolved, dict):
                return {**resolved, **siblings}
            return resolved
        return {k: _resolve_inline(v, root, max_depth=max_depth, seen=seen) for k, v in obj.items()}

    if isinstance(obj, list):
        return [_resolve_inline(item, root, max_depth=max_depth, seen=seen) for item in obj]

    return obj


def _extract_servers(spec: dict[str, Any], path_item: dict[str, Any], op: dict[str, Any]) -> list[str]:
    for container in (op, path_item, spec):
        servers = container.get("servers")
        if isinstance(servers, list) and servers:
            return [str(s.get("url", "")) for s in servers if isinstance(s, dict) and s.get("url")]
    # Swagger 2.0 fallback
    host = spec.get("host")
    if host:
        schemes = spec.get("schemes") or ["https"]
        base_path = spec.get("basePath") or ""
        return [f"{schemes[0]}://{host}{base_path}"]
    return []


def _extract_effective_security(spec: dict[str, Any], op: dict[str, Any]) -> list[dict[str, list[str]]]:
    # Operation-level security overrides root security (including explicit `security: []` for public routes!).
    if "security" in op and isinstance(op["security"], list):
        return [item for item in op["security"] if isinstance(item, dict)]
    root_sec = spec.get("security")
    if isinstance(root_sec, list):
        return [item for item in root_sec if isinstance(item, dict)]
    return []


def _get_schemas_dict(spec: dict[str, Any]) -> dict[str, Any]:
    components = spec.get("components")
    if isinstance(components, dict) and isinstance(components.get("schemas"), dict):
        return components["schemas"]
    if isinstance(spec.get("definitions"), dict):
        return spec["definitions"]
    return {}


def _get_security_schemes(spec: dict[str, Any]) -> dict[str, Any]:
    components = spec.get("components")
    if isinstance(components, dict) and isinstance(components.get("securitySchemes"), dict):
        return components["securitySchemes"]
    if isinstance(spec.get("securityDefinitions"), dict):
        return spec["securityDefinitions"]
    return {}


def _merge_parameters(
    spec: dict[str, Any],
    path_item: dict[str, Any],
    op: dict[str, Any],
) -> list[dict[str, Any]]:
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for raw_param in list(path_item.get("parameters") or []) + list(op.get("parameters") or []):
        resolved = _resolve_inline(raw_param, spec, max_depth=2)
        if isinstance(resolved, dict) and resolved.get("name"):
            key = (str(resolved.get("name")), str(resolved.get("in", "query")))
            merged[key] = resolved
    return list(merged.values())


def _extract_property_summary(schema: Any, root: dict[str, Any]) -> list[str]:
    """Return human-readable field summaries (`field: type [required]`) for search cards."""
    resolved = _resolve_inline(schema, root, max_depth=2)
    if not isinstance(resolved, dict):
        return []
    props: dict[str, Any] = {}
    required: set[str] = set(resolved.get("required") or [])

    if isinstance(resolved.get("properties"), dict):
        props.update(resolved["properties"])
    for sub in resolved.get("allOf") or []:
        if isinstance(sub, dict):
            if isinstance(sub.get("properties"), dict):
                props.update(sub["properties"])
            required.update(sub.get("required") or [])

    lines: list[str] = []
    for prop_name, prop_def in list(props.items())[:30]:
        if isinstance(prop_def, dict):
            ptype = prop_def.get("type") or _schema_name_from_ref(str(prop_def.get("$ref", ""))) or "object"
            enum_vals = prop_def.get("enum")
            enum_str = f" enum={enum_vals[:6]}" if isinstance(enum_vals, list) else ""
            req_str = " (required)" if prop_name in required else ""
            lines.append(f"{prop_name}: {ptype}{enum_str}{req_str}")
    return lines


def parse_openapi_document(
    relative_path: str,
    raw_text: str,
    spec: dict[str, Any],
    config: IngestionConfig,
) -> ParsedDocument:
    """
    Deterministically compile an OpenAPI 3.x / Swagger 2.0 specification into:
    - Operation-level, Schema-level, and Spec-Overview Parent sections (preserving global auth/servers/tags)
    - High-signal Operation Cards & Schema Cards as Child chunks for Dense + BM25 discovery
    - Exact Typed Knowledge Graph (Spec, Tag, SecurityScheme, Operation, Schema + $ref edges) with ZERO LLM cost.
    """
    content_hash = sha256_id("hash", raw_text, length=32)
    doc_id = sha256_id("doc", relative_path, content_hash)

    info = spec.get("info") if isinstance(spec.get("info"), dict) else {}
    api_title = str(info.get("title") or relative_path)
    api_version = str(info.get("version") or "")
    api_desc = str(info.get("description") or "").strip()
    spec_version = str(spec.get("openapi") or spec.get("swagger") or "3.0")

    root_servers = _extract_servers(spec, {}, {})
    security_schemes = _get_security_schemes(spec)
    schemas_dict = _get_schemas_dict(spec)
    tags_meta = {
        str(t["name"]): str(t.get("description") or "").strip()
        for t in (spec.get("tags") or [])
        if isinstance(t, dict) and t.get("name")
    }

    document = DocumentRecord(
        doc_id=doc_id,
        relative_path=relative_path,
        content_hash=content_hash,
        doc_type="openapi",
        title=f"{api_title} ({api_version})".strip() if api_version else api_title,
        metadata={
            "openapi_version": spec_version,
            "api_title": api_title,
            "api_version": api_version,
            "servers": root_servers,
        },
    )

    parents: list[ParentSection] = []
    children: list[ChildChunk] = []
    nodes: list[KgNodeContribution] = []
    edges: list[KgEdgeContribution] = []

    spec_node_id = node_id_for("openapi_spec", canonicalize_name(f"{relative_path}::{api_title}"))

    # 1. Spec Overview Parent + Child + Spec/Security/Tag nodes
    order_index = 0
    overview_parent_id = sha256_id("parent", doc_id, "overview")
    paths_dict = spec.get("paths") if isinstance(spec.get("paths"), dict) else {}

    endpoint_index_lines: list[str] = []
    for path_str, path_item in paths_dict.items():
        if not isinstance(path_item, dict):
            continue
        for method, op in path_item.items():
            if method.lower() in _HTTP_METHODS and isinstance(op, dict):
                summary = str(op.get("summary") or op.get("operationId") or "").strip()
                endpoint_index_lines.append(f"- `{method.upper()} {path_str}` — {summary}")

    overview_parts = [
        f"# OpenAPI Specification: {api_title} {api_version}".strip(),
        f"Source: `{relative_path}` | Spec Version: `{spec_version}`",
    ]
    if api_desc:
        overview_parts.append(api_desc)
    if root_servers:
        overview_parts.append("## Servers\n" + "\n".join(f"- `{s}`" for s in root_servers))
    if security_schemes:
        overview_parts.append(
            "## Security Schemes\n```yaml\n" + yaml.safe_dump(security_schemes, sort_keys=False).strip() + "\n```"
        )
    if tags_meta:
        overview_parts.append(
            "## Tags\n" + "\n".join(f"- **{name}**: {desc}" for name, desc in tags_meta.items())
        )
    if endpoint_index_lines:
        overview_parts.append("## Endpoints\n" + "\n".join(endpoint_index_lines))

    overview_content = "\n\n".join(overview_parts)
    parents.append(
        ParentSection(
            parent_id=overview_parent_id,
            doc_id=doc_id,
            order_index=order_index,
            section_path=f"{api_title} > Overview",
            content=overview_content,
            token_count=count_tokens(overview_content),
            metadata={"openapi_kind": "overview", "servers": root_servers},
        )
    )
    overview_breadcrumb = f"OpenAPI: {api_title} ({relative_path}) | Overview"
    children.append(
        ChildChunk(
            child_id=sha256_id("child", overview_parent_id, "overview"),
            parent_id=overview_parent_id,
            doc_id=doc_id,
            chunk_kind="openapi_overview",
            breadcrumb=overview_breadcrumb,
            search_text=f"[{overview_breadcrumb}]\n\n{overview_content[:4000]}",
            token_count=count_tokens(overview_content[:4000]),
            metadata={"openapi_kind": "overview"},
        )
    )
    order_index += 1

    nodes.append(
        KgNodeContribution(
            node_id=spec_node_id,
            canonical_name=canonicalize_name(f"{relative_path}::{api_title}"),
            display_name=api_title,
            node_type="openapi_spec",
            description=api_desc or f"OpenAPI specification {api_title} ({api_version})",
            doc_id=doc_id,
            parent_id=overview_parent_id,
            metadata={"servers": root_servers, "version": api_version, "relative_path": relative_path},
        )
    )

    sec_node_ids: dict[str, str] = {}
    for scheme_name, scheme_def in security_schemes.items():
        s_nid = node_id_for("openapi_security", canonicalize_name(f"{relative_path}::{scheme_name}"))
        sec_node_ids[scheme_name] = s_nid
        scheme_yaml = yaml.safe_dump({scheme_name: scheme_def}, sort_keys=False).strip()
        nodes.append(
            KgNodeContribution(
                node_id=s_nid,
                canonical_name=canonicalize_name(f"{relative_path}::{scheme_name}"),
                display_name=scheme_name,
                node_type="openapi_security",
                description=f"Security scheme {scheme_name}: {scheme_yaml}",
                doc_id=doc_id,
                parent_id=overview_parent_id,
                metadata={"scheme": scheme_def, "relative_path": relative_path},
            )
        )
        edges.append(
            KgEdgeContribution(
                edge_id=edge_id_for(spec_node_id, s_nid, "DEFINES_AUTH"),
                source_id=spec_node_id,
                target_id=s_nid,
                relation_type="DEFINES_AUTH",
                description=f"{api_title} defines authentication scheme {scheme_name}",
                keywords=f"auth, security, {scheme_name}",
                weight=1.0,
                doc_id=doc_id,
                parent_id=overview_parent_id,
            )
        )

    tag_node_ids: dict[str, str] = {}

    def _ensure_tag_node(tag_name: str, parent_ref: str) -> str:
        if tag_name in tag_node_ids:
            return tag_node_ids[tag_name]
        t_nid = node_id_for("openapi_tag", canonicalize_name(f"{relative_path}::{tag_name}"))
        tag_node_ids[tag_name] = t_nid
        nodes.append(
            KgNodeContribution(
                node_id=t_nid,
                canonical_name=canonicalize_name(f"{relative_path}::{tag_name}"),
                display_name=tag_name,
                node_type="openapi_tag",
                description=tags_meta.get(tag_name) or f"API tag/domain '{tag_name}' in {api_title}",
                doc_id=doc_id,
                parent_id=parent_ref,
                metadata={"relative_path": relative_path},
            )
        )
        edges.append(
            KgEdgeContribution(
                edge_id=edge_id_for(spec_node_id, t_nid, "HAS_TAG"),
                source_id=spec_node_id,
                target_id=t_nid,
                relation_type="HAS_TAG",
                description=f"{api_title} groups endpoints under tag {tag_name}",
                keywords=f"tag, domain, {tag_name}",
                weight=1.0,
                doc_id=doc_id,
                parent_id=parent_ref,
            )
        )
        return t_nid

    # 2. Schema Units & Schema -> Schema $ref Graph
    schema_node_ids: dict[str, str] = {}
    for schema_name, schema_def in schemas_dict.items():
        if not isinstance(schema_def, dict):
            continue
        s_parent_id = sha256_id("parent", doc_id, "schema", schema_name)
        s_node_id = node_id_for("openapi_schema", canonicalize_name(f"{relative_path}::{schema_name}"))
        schema_node_ids[schema_name] = s_node_id

        direct_refs = sorted(_collect_schema_refs(schema_def) - {schema_name})
        prop_lines = _extract_property_summary(schema_def, spec)
        s_desc = str(schema_def.get("description") or "").strip()

        schema_yaml = yaml.safe_dump({schema_name: schema_def}, sort_keys=False).strip()
        parent_parts = [
            f"# OpenAPI Schema: `{schema_name}`",
            f"API: {api_title} ({relative_path})",
        ]
        if s_desc:
            parent_parts.append(s_desc)
        if direct_refs:
            parent_parts.append(f"References schemas: {', '.join(f'`{r}`' for r in direct_refs)}")
        parent_parts.append(f"```yaml\n{schema_yaml}\n```")
        parent_content = "\n\n".join(parent_parts)

        parents.append(
            ParentSection(
                parent_id=s_parent_id,
                doc_id=doc_id,
                order_index=order_index,
                section_path=f"{api_title} > Schemas > {schema_name}",
                content=parent_content,
                token_count=count_tokens(parent_content),
                metadata={
                    "openapi_kind": "schema",
                    "schema_name": schema_name,
                    "refs": direct_refs,
                },
            )
        )
        order_index += 1

        breadcrumb = f"OpenAPI: {api_title} ({relative_path}) | Schema: {schema_name}"
        card_lines = [
            f"[{breadcrumb}]",
            f"Schema `{schema_name}`: {s_desc}" if s_desc else f"Schema `{schema_name}`",
        ]
        if prop_lines:
            card_lines.append("Fields: " + "; ".join(prop_lines))
        if direct_refs:
            card_lines.append("Referenced schemas: " + ", ".join(direct_refs))
        card_text = "\n".join(card_lines)

        children.append(
            ChildChunk(
                child_id=sha256_id("child", s_parent_id, "schema"),
                parent_id=s_parent_id,
                doc_id=doc_id,
                chunk_kind="openapi_schema",
                breadcrumb=breadcrumb,
                search_text=card_text,
                token_count=count_tokens(card_text),
                metadata={"openapi_kind": "schema", "schema_name": schema_name},
            )
        )

        nodes.append(
            KgNodeContribution(
                node_id=s_node_id,
                canonical_name=canonicalize_name(schema_name),
                display_name=schema_name,
                node_type="openapi_schema",
                description=s_desc or ("; ".join(prop_lines[:8]) if prop_lines else f"OpenAPI schema {schema_name}"),
                doc_id=doc_id,
                parent_id=s_parent_id,
                metadata={
                    "schema_name": schema_name,
                    "relative_path": relative_path,
                    "api_title": api_title,
                    "refs": direct_refs,
                },
            )
        )

    # Wire Schema -> Schema $ref / composition edges after all schema IDs are registered.
    for schema_name, schema_def in schemas_dict.items():
        if not isinstance(schema_def, dict) or schema_name not in schema_node_ids:
            continue
        src_nid = schema_node_ids[schema_name]
        s_parent_id = sha256_id("parent", doc_id, "schema", schema_name)
        composition_refs: set[str] = set()
        for comp_key in ("allOf", "oneOf", "anyOf"):
            if comp_key in schema_def:
                composition_refs.update(_collect_schema_refs(schema_def[comp_key]))
        all_refs = _collect_schema_refs(schema_def) - {schema_name}
        for ref_name in sorted(all_refs):
            tgt_nid = schema_node_ids.get(ref_name)
            if not tgt_nid:
                continue
            rel_type = "COMPOSES_SCHEMA" if ref_name in composition_refs else "REFS_SCHEMA"
            edges.append(
                KgEdgeContribution(
                    edge_id=edge_id_for(src_nid, tgt_nid, rel_type),
                    source_id=src_nid,
                    target_id=tgt_nid,
                    relation_type=rel_type,
                    description=f"Schema {schema_name} references schema {ref_name}",
                    keywords=f"schema, ref, {schema_name}, {ref_name}",
                    weight=1.5,
                    doc_id=doc_id,
                    parent_id=s_parent_id,
                )
            )

    # 3. Operation Units (1 Parent + 1 Operation Card Child + Exact Typed KG Edges)
    for path_str, path_item in paths_dict.items():
        if not isinstance(path_item, dict):
            continue
        for method_raw, op in path_item.items():
            method_lower = method_raw.lower()
            if method_lower not in _HTTP_METHODS or not isinstance(op, dict):
                continue

            method = method_raw.upper()
            op_label = f"{method} {path_str}"
            op_id_str = str(op.get("operationId") or "").strip()
            summary = str(op.get("summary") or "").strip()
            desc = str(op.get("description") or "").strip()
            deprecated = bool(op.get("deprecated", False))
            op_tags = [str(t) for t in (op.get("tags") or [])]
            servers = _extract_servers(spec, path_item, op)
            effective_sec = _extract_effective_security(spec, op)
            params = _merge_parameters(spec, path_item, op)

            op_parent_id = sha256_id("parent", doc_id, "op", method, path_str)
            op_node_id = node_id_for("openapi_operation", canonicalize_name(f"{relative_path}::{op_label}"))

            # Request body resolution & schema links.
            # Only dereference a top-level requestBody $ref before collecting schema refs so we keep
            # direct top-level schema names (e.g. CreateInvoiceRequest) intact!
            raw_req_body = op.get("requestBody")
            if isinstance(raw_req_body, dict) and "$ref" in raw_req_body:
                req_body = _lookup_json_pointer(spec, str(raw_req_body["$ref"])) or raw_req_body
            else:
                req_body = raw_req_body
            req_schema_refs: set[str] = set()
            req_props: list[str] = []
            if isinstance(req_body, dict):
                req_schema_refs.update(_collect_schema_refs(req_body))
                content_map = req_body.get("content") or {}
                if isinstance(content_map, dict):
                    for media_def in content_map.values():
                        if isinstance(media_def, dict) and media_def.get("schema"):
                            req_props.extend(_extract_property_summary(media_def["schema"], spec))
            # Swagger 2.0 body parameter support.
            for p in params:
                if p.get("in") == "body" and p.get("schema"):
                    req_schema_refs.update(_collect_schema_refs(p["schema"]))
                    req_props.extend(_extract_property_summary(p["schema"], spec))

            # Responses & schema links (preserve direct response schema names before expanding).
            responses_raw = op.get("responses") if isinstance(op.get("responses"), dict) else {}
            resp_schema_refs: dict[str, set[str]] = {}
            resp_summaries: list[str] = []
            for status_code, resp_obj in responses_raw.items():
                if isinstance(resp_obj, dict) and "$ref" in resp_obj:
                    resolved_resp = _lookup_json_pointer(spec, str(resp_obj["$ref"])) or resp_obj
                else:
                    resolved_resp = resp_obj
                if not isinstance(resolved_resp, dict):
                    continue
                r_desc = str(resolved_resp.get("description") or "").strip()
                refs = _collect_schema_refs(resolved_resp)
                resp_schema_refs[str(status_code)] = refs
                ref_note = f" -> {', '.join(sorted(refs))}" if refs else ""
                resp_summaries.append(f"{status_code}: {r_desc}{ref_note}".strip())

            # Build full self-contained Operation Parent content (with 1-level resolved inline view + auth/servers).
            op_sections = [
                f"# {op_label}" + (f" (`{op_id_str}`)" if op_id_str else ""),
                f"API: {api_title} {api_version} | Source: `{relative_path}`"
                + (" | **DEPRECATED**" if deprecated else ""),
            ]
            if servers:
                op_sections.append(f"**Base URL(s):** {', '.join(f'`{s}`' for s in servers)}")
            if op_tags:
                tag_notes = [
                    f"`{t}` ({tags_meta[t]})" if tags_meta.get(t) else f"`{t}`"
                    for t in op_tags
                ]
                op_sections.append(f"**Tags:** {', '.join(tag_notes)}")
            if summary:
                op_sections.append(f"**Summary:** {summary}")
            if desc and desc != summary:
                op_sections.append(desc)
            if effective_sec:
                sec_desc = ", ".join(
                    f"`{name}` (scopes: {', '.join(scopes)})" if scopes else f"`{name}`"
                    for req in effective_sec
                    for name, scopes in req.items()
                )
                op_sections.append(f"**Authentication:** {sec_desc}")
            elif "security" in op and op["security"] == []:
                op_sections.append("**Authentication:** None (public endpoint)")

            if params:
                op_sections.append(
                    "## Parameters\n```yaml\n" + yaml.safe_dump(params, sort_keys=False).strip() + "\n```"
                )
            if req_body:
                # Keep schema $refs compact here; Tier-2 graph hydration fetches deduplicated Schema sections cleanly!
                op_sections.append(
                    "## Request Body\n```yaml\n" + yaml.safe_dump(req_body, sort_keys=False).strip() + "\n```"
                )
            if responses_raw:
                compact_resps = {
                    str(code): (
                        _lookup_json_pointer(spec, str(obj["$ref"])) or obj
                        if isinstance(obj, dict) and "$ref" in obj
                        else obj
                    )
                    for code, obj in responses_raw.items()
                }
                op_sections.append(
                    "## Responses\n```yaml\n" + yaml.safe_dump(compact_resps, sort_keys=False).strip() + "\n```"
                )

            parent_content = "\n\n".join(op_sections)
            section_path = f"{api_title} > {op_tags[0]} > {op_label}" if op_tags else f"{api_title} > {op_label}"

            parents.append(
                ParentSection(
                    parent_id=op_parent_id,
                    doc_id=doc_id,
                    order_index=order_index,
                    section_path=section_path,
                    content=parent_content,
                    token_count=count_tokens(parent_content),
                    metadata={
                        "openapi_kind": "operation",
                        "method": method,
                        "path": path_str,
                        "operation_id": op_id_str,
                        "tags": op_tags,
                        "servers": servers,
                        "deprecated": deprecated,
                        "operation_node_id": op_node_id,
                    },
                )
            )
            order_index += 1

            # Build crisp natural-language + structured Operation Card for Dense + BM25 search!
            breadcrumb = f"OpenAPI: {api_title} ({relative_path}) | {op_label}" + (
                f" | operationId: {op_id_str}" if op_id_str else ""
            )
            param_names = [f"{p['name']} ({p.get('in', 'query')})" for p in params]
            auth_names = [name for req in effective_sec for name in req]
            card_lines = [f"[{breadcrumb}]"]
            if summary:
                card_lines.append(f"Summary: {summary}")
            if desc and desc != summary:
                card_lines.append(f"Description: {desc[:600]}")
            if op_tags:
                card_lines.append("Tags: " + ", ".join(op_tags))
            if auth_names:
                card_lines.append("Auth: " + ", ".join(auth_names))
            if param_names:
                card_lines.append("Parameters: " + ", ".join(param_names))
            if req_schema_refs:
                card_lines.append("Request schemas: " + ", ".join(sorted(req_schema_refs)))
            if req_props:
                card_lines.append("Request fields: " + "; ".join(req_props[:20]))
            if resp_summaries:
                card_lines.append("Responses: " + " | ".join(resp_summaries))
            card_text = "\n".join(card_lines)

            children.append(
                ChildChunk(
                    child_id=sha256_id("child", op_parent_id, "op_card"),
                    parent_id=op_parent_id,
                    doc_id=doc_id,
                    chunk_kind="openapi_operation",
                    breadcrumb=breadcrumb,
                    search_text=card_text,
                    token_count=count_tokens(card_text),
                    metadata={
                        "openapi_kind": "operation",
                        "method": method,
                        "path": path_str,
                        "operation_id": op_id_str,
                        "operation_node_id": op_node_id,
                    },
                )
            )

            # Emit Operation KG Node & exact typed edges!
            nodes.append(
                KgNodeContribution(
                    node_id=op_node_id,
                    canonical_name=canonicalize_name(op_label),
                    display_name=op_label,
                    node_type="openapi_operation",
                    description=f"{op_label} ({op_id_str}): {summary or desc[:200]}".strip(),
                    doc_id=doc_id,
                    parent_id=op_parent_id,
                    metadata={
                        "method": method,
                        "path": path_str,
                        "operation_id": op_id_str,
                        "tags": op_tags,
                        "servers": servers,
                        "relative_path": relative_path,
                        "api_title": api_title,
                    },
                )
            )

            edges.append(
                KgEdgeContribution(
                    edge_id=edge_id_for(spec_node_id, op_node_id, "HAS_OPERATION"),
                    source_id=spec_node_id,
                    target_id=op_node_id,
                    relation_type="HAS_OPERATION",
                    description=f"{api_title} exposes endpoint {op_label}",
                    keywords=f"endpoint, {method}, {path_str}, {op_id_str}",
                    weight=1.0,
                    doc_id=doc_id,
                    parent_id=op_parent_id,
                )
            )

            for tag_name in op_tags:
                t_nid = _ensure_tag_node(tag_name, overview_parent_id)
                edges.append(
                    KgEdgeContribution(
                        edge_id=edge_id_for(op_node_id, t_nid, "IN_TAG"),
                        source_id=op_node_id,
                        target_id=t_nid,
                        relation_type="IN_TAG",
                        description=f"{op_label} belongs to domain tag {tag_name}",
                        keywords=f"tag, {tag_name}",
                        weight=1.0,
                        doc_id=doc_id,
                        parent_id=op_parent_id,
                    )
                )

            for req in effective_sec:
                for scheme_name, scopes in req.items():
                    s_nid = sec_node_ids.get(scheme_name)
                    if s_nid:
                        edges.append(
                            KgEdgeContribution(
                                edge_id=edge_id_for(op_node_id, s_nid, "REQUIRES_AUTH"),
                                source_id=op_node_id,
                                target_id=s_nid,
                                relation_type="REQUIRES_AUTH",
                                description=f"{op_label} requires auth scheme {scheme_name}",
                                keywords=f"auth, security, {scheme_name}",
                                weight=2.0,
                                doc_id=doc_id,
                                parent_id=op_parent_id,
                                metadata={"scopes": scopes},
                            )
                        )

            for ref_name in sorted(req_schema_refs):
                s_nid = schema_node_ids.get(ref_name)
                if s_nid:
                    edges.append(
                        KgEdgeContribution(
                            edge_id=edge_id_for(op_node_id, s_nid, "ACCEPTS_BODY"),
                            source_id=op_node_id,
                            target_id=s_nid,
                            relation_type="ACCEPTS_BODY",
                            description=f"{op_label} accepts request body schema {ref_name}",
                            keywords=f"request, body, schema, {ref_name}",
                            weight=2.0,
                            doc_id=doc_id,
                            parent_id=op_parent_id,
                        )
                    )

            for status_code, refs in resp_schema_refs.items():
                for ref_name in sorted(refs):
                    s_nid = schema_node_ids.get(ref_name)
                    if s_nid:
                        edges.append(
                            KgEdgeContribution(
                                edge_id=edge_id_for(op_node_id, s_nid, f"RETURNS_{status_code}"),
                                source_id=op_node_id,
                                target_id=s_nid,
                                relation_type="RETURNS",
                                description=f"{op_label} returns HTTP {status_code} with schema {ref_name}",
                                keywords=f"response, {status_code}, schema, {ref_name}",
                                weight=2.0,
                                doc_id=doc_id,
                                parent_id=op_parent_id,
                                metadata={"status_code": status_code},
                            )
                        )

    return ParsedDocument(
        document=document,
        parents=parents,
        children=children,
        node_contributions=nodes,
        edge_contributions=edges,
    )
