from __future__ import annotations

from typing import Any

from smol_rag.tokens import count_tokens, truncate_text_by_tokens


def build_context_bundle(
    parent_sections: list[dict[str, Any]],
    *,
    hydrated_openapi_sections: list[dict[str, Any]] | None = None,
    entities: list[dict[str, Any]] | None = None,
    paths: list[dict[str, Any]] | None = None,
    max_tokens: int = 6000,
) -> str:
    """
    Assemble clean, deduplicated, token-budgeted context for the synthesis LLM:
    1. Hydrated OpenAPI operation & transitive schema definitions (never cut mid-field!)
    2. Full unbroken Markdown/doc Parent sections (prose + code blocks together)
    3. Compact pruned KG relational paths & entities (replacing bloated CSV dumps)
    """
    blocks: list[str] = []
    used_tokens = 0
    seen_parent_ids: set[str] = set()

    def _try_add(block: str) -> bool:
        nonlocal used_tokens
        toks = count_tokens(block)
        if blocks and used_tokens + toks > max_tokens:
            return False
        if not blocks and toks > max_tokens:
            blocks.append(truncate_text_by_tokens(block, max_tokens))
            used_tokens = max_tokens
            return True
        blocks.append(block)
        used_tokens += toks
        return True

    if hydrated_openapi_sections:
        for sec in hydrated_openapi_sections:
            pid = sec["parent_id"]
            if pid in seen_parent_ids:
                continue
            seen_parent_ids.add(pid)
            header = f"### [OpenAPI Spec: {sec['relative_path']} § {sec['section_path']}]"
            if not _try_add(f"{header}\n{sec['content']}"):
                break

    for sec in parent_sections:
        pid = sec["parent_id"]
        if pid in seen_parent_ids:
            continue
        seen_parent_ids.add(pid)
        header = f"### [{sec['relative_path']} § {sec['section_path']}]"
        if not _try_add(f"{header}\n{sec['content']}"):
            break

    if paths:
        path_lines = ["### Knowledge Graph Paths"]
        for p in paths:
            line = f"- {p['path']}"
            if p.get("description"):
                line += f" — {p['description']}"
            path_lines.append(line)
        _try_add("\n".join(path_lines))

    if entities:
        ent_lines = ["### Key Entities"]
        for e in entities[:15]:
            desc = str(e.get("description") or "").strip()
            etype = e.get("node_type", "entity")
            ent_lines.append(f"- **{e['display_name']}** (`{etype}`): {desc}")
        _try_add("\n".join(ent_lines))

    return "\n\n---\n\n".join(blocks)
