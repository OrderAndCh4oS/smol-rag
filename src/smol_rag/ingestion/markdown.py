from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

import yaml
from markdown_it import MarkdownIt

from smol_rag.config import IngestionConfig
from smol_rag.ingestion.code_split import extract_code_symbols, split_code_structurally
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

_MD_PARSER = MarkdownIt("commonmark")
_FRONTMATTER_RE = re.compile(r"^---\s*\n([\s\S]*?)\n---\s*\n?")
_MD_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)\)")


@dataclass
class _Block:
    kind: str  # "prose" | "code"
    text: str
    language: str = ""
    raw_code: str = ""


@dataclass
class _Section:
    heading_path: list[str]
    blocks: list[_Block] = field(default_factory=list)


def _strip_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text
    try:
        meta = yaml.safe_load(match.group(1))
        if not isinstance(meta, dict):
            meta = {}
    except Exception:
        meta = {}
    return meta, raw_text[match.end() :]


def _parse_markdown_sections(body: str, doc_title: str) -> list[_Section]:
    """
    Parse Markdown via CommonMark AST so fenced code blocks are NEVER split or misparsed as headings.
    Preserves exact heading breadcrumbs (# -> ## -> ###) and keeps prose & code blocks in order.
    """
    tokens = _MD_PARSER.parse(body)
    lines = body.splitlines()

    heading_stack: list[tuple[int, str]] = [(0, doc_title)]
    sections: list[_Section] = []
    current_section: _Section | None = None

    def _current_path() -> list[str]:
        return [title for _, title in heading_stack]

    def _ensure_section() -> _Section:
        nonlocal current_section
        if current_section is None:
            current_section = _Section(heading_path=_current_path())
            sections.append(current_section)
        return current_section

    i = 0
    while i < len(tokens):
        tok = tokens[i]

        if tok.type == "heading_open":
            level = int(tok.tag[1]) if len(tok.tag) == 2 and tok.tag[1].isdigit() else 1
            heading_text = ""
            if i + 1 < len(tokens) and tokens[i + 1].type == "inline":
                heading_text = tokens[i + 1].content.strip()
            # Pop deeper or equal headings.
            while len(heading_stack) > 1 and heading_stack[-1][0] >= level:
                heading_stack.pop()
            if heading_text:
                heading_stack.append((level, heading_text))

            # Start a new section with the heading preserved as its opening line.
            prefix = "#" * level
            current_section = _Section(
                heading_path=_current_path(),
                blocks=[_Block(kind="prose", text=f"{prefix} {heading_text}")],
            )
            sections.append(current_section)
            i += 3  # heading_open, inline, heading_close
            continue

        if tok.type == "fence":
            lang = tok.info.strip().split()[0] if tok.info and tok.info.strip() else ""
            raw_code = tok.content.rstrip("\n")
            fence_mark = tok.markup or "```"
            rendered = f"{fence_mark}{lang}\n{raw_code}\n{fence_mark}"
            _ensure_section().blocks.append(
                _Block(kind="code", text=rendered, language=lang, raw_code=raw_code)
            )
            i += 1
            continue

        if tok.type == "code_block":
            raw_code = tok.content.rstrip("\n")
            rendered = f"```\n{raw_code}\n```"
            _ensure_section().blocks.append(
                _Block(kind="code", text=rendered, language="", raw_code=raw_code)
            )
            i += 1
            continue

        # Top-level non-code blocks (paragraphs, lists, blockquotes, tables, html blocks).
        if tok.level == 0 and tok.map is not None:
            start_line, end_line = tok.map
            snippet = "\n".join(lines[start_line:end_line]).strip()
            if snippet:
                _ensure_section().blocks.append(_Block(kind="prose", text=snippet))
            # Advance past matching close token if nested.
            if tok.nesting == 1:
                depth = 1
                i += 1
                while i < len(tokens) and depth > 0:
                    depth += tokens[i].nesting
                    i += 1
                continue

        i += 1

    # Merge heading-only sections (e.g. "## Section" immediately followed by "### Subsection")
    # forward into the next section so no orphan heading-only chunks ever exist!
    merged: list[_Section] = []
    pending_heading_blocks: list[_Block] = []
    for sec in sections:
        if len(sec.blocks) == 1 and sec.blocks[0].kind == "prose" and sec.blocks[0].text.startswith("#"):
            pending_heading_blocks.extend(sec.blocks)
            continue
        if pending_heading_blocks:
            sec.blocks = [*pending_heading_blocks, *sec.blocks]
            pending_heading_blocks = []
        if sec.blocks:
            merged.append(sec)

    if pending_heading_blocks:
        if merged:
            merged[-1].blocks.extend(pending_heading_blocks)
        else:
            merged.append(_Section(heading_path=[doc_title], blocks=pending_heading_blocks))

    return merged


def _split_prose_by_tokens(text: str, max_tokens: int) -> list[str]:
    """Split an oversized prose block cleanly at paragraph -> sentence -> word boundaries."""
    if count_tokens(text) <= max_tokens:
        return [text]
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    buf_toks = 0

    for para in paragraphs:
        ptoks = count_tokens(para)
        if ptoks > max_tokens:
            if buf:
                chunks.append("\n\n".join(buf))
                buf = []
                buf_toks = 0
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
            s_buf: list[str] = []
            s_toks = 0
            for sent in sentences:
                st = count_tokens(sent)
                if s_buf and s_toks + st > max_tokens:
                    chunks.append(" ".join(s_buf))
                    s_buf = [sent]
                    s_toks = st
                else:
                    s_buf.append(sent)
                    s_toks += st
            if s_buf:
                chunks.append(" ".join(s_buf))
            continue

        if buf and buf_toks + ptoks > max_tokens:
            chunks.append("\n\n".join(buf))
            buf = [para]
            buf_toks = ptoks
        else:
            buf.append(para)
            buf_toks += ptoks

    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def _pack_section_into_parents(section: _Section, parent_max_tokens: int) -> list[list[_Block]]:
    """
    Pack a section's blocks into Parent chunks while keeping every code block bound to
    its immediately preceding explanatory paragraph whenever possible.
    """
    if not section.blocks:
        return []

    full_text = "\n\n".join(b.text for b in section.blocks)
    if count_tokens(full_text) <= parent_max_tokens:
        return [section.blocks]

    # Group (preceding_prose?, code_block) pairs as atomic units so lead-in prose never detaches from code.
    units: list[list[_Block]] = []
    idx = 0
    while idx < len(section.blocks):
        blk = section.blocks[idx]
        if (
            blk.kind == "prose"
            and idx + 1 < len(section.blocks)
            and section.blocks[idx + 1].kind == "code"
            and not blk.text.startswith("#")
        ):
            units.append([blk, section.blocks[idx + 1]])
            idx += 2
        else:
            units.append([blk])
            idx += 1

    heading_block = section.blocks[0] if section.blocks[0].kind == "prose" and section.blocks[0].text.startswith("#") else None
    groups: list[list[_Block]] = []
    current: list[_Block] = []
    current_toks = 0

    for unit in units:
        unit_text = "\n\n".join(b.text for b in unit)
        utoks = count_tokens(unit_text)
        if current and current_toks + utoks > parent_max_tokens:
            groups.append(current)
            # Repeat the section heading on continuation parents so surrounding context stays explicit.
            current = [heading_block] if heading_block is not None and unit[0] is not heading_block else []
            current_toks = count_tokens(heading_block.text) if current else 0
        current.extend(unit)
        current_toks += utoks

    if current:
        groups.append(current)
    return groups


def _extract_internal_links(text: str, current_rel_path: str) -> list[str]:
    targets: list[str] = []
    base_dir = PurePosixPath(current_rel_path).parent
    for _, href in _MD_LINK_RE.findall(text):
        if href.startswith(("http://", "https://", "mailto:", "#")):
            continue
        path_only = href.split("#", 1)[0].strip()
        if not path_only:
            continue
        resolved = PurePosixPath(base_dir / path_only)
        # Normalize '..' segments cleanly.
        parts: list[str] = []
        for part in resolved.parts:
            if part == ".":
                continue
            if part == ".." and parts:
                parts.pop()
            elif part != "..":
                parts.append(part)
        if parts:
            targets.append("/".join(parts))
    return list(dict.fromkeys(targets))


def _extract_ast_h1_title(body: str) -> str:
    """Extract the first Markdown H1 from the CommonMark AST (ignores `#` comments in code blocks!)."""
    tokens = _MD_PARSER.parse(body)
    for i, tok in enumerate(tokens):
        if tok.type == "heading_open" and tok.tag == "h1" and i + 1 < len(tokens) and tokens[i + 1].type == "inline":
            return tokens[i + 1].content.strip()
    return ""


def parse_markdown_document(
    relative_path: str,
    raw_text: str,
    config: IngestionConfig,
    *,
    doc_type: str = "markdown",
) -> ParsedDocument:
    """
    Parse a Markdown (or plain-text) document into:
    - Parent sections (full unbroken context: heading + explanatory prose + intact code blocks)
    - Contextualized Child chunks (prose + cAST-split code blocks with leading context & symbols)
    - Deterministic structural KG nodes & edges (sections, sequence edges, links, code symbols)
    """
    content_hash = sha256_id("hash", raw_text, length=32)
    doc_id = sha256_id("doc", relative_path, content_hash)

    frontmatter, body = _strip_frontmatter(raw_text) if doc_type == "markdown" else ({}, raw_text)
    fallback_title = PurePosixPath(relative_path).stem.replace("-", " ").replace("_", " ").strip()
    doc_title = str(frontmatter.get("title") or "").strip()

    if not doc_title and doc_type == "markdown":
        doc_title = _extract_ast_h1_title(body) or fallback_title
    if not doc_title:
        doc_title = fallback_title or relative_path

    document = DocumentRecord(
        doc_id=doc_id,
        relative_path=relative_path,
        content_hash=content_hash,
        doc_type="markdown" if doc_type == "markdown" else "text",
        title=doc_title,
        metadata={"frontmatter": frontmatter},
    )

    sections = (
        _parse_markdown_sections(body, doc_title)
        if doc_type == "markdown"
        else [_Section(heading_path=[doc_title], blocks=[_Block(kind="prose", text=body.strip())])]
        if body.strip()
        else []
    )

    parents: list[ParentSection] = []
    children: list[ChildChunk] = []
    nodes: list[KgNodeContribution] = []
    edges: list[KgEdgeContribution] = []

    # Document root node for cross-document links.
    doc_node_id = node_id_for("document", canonicalize_name(relative_path))
    nodes.append(
        KgNodeContribution(
            node_id=doc_node_id,
            canonical_name=canonicalize_name(relative_path),
            display_name=doc_title,
            node_type="document",
            description=str(frontmatter.get("description") or f"Documentation file {relative_path}"),
            doc_id=doc_id,
            parent_id=None,
            metadata={"relative_path": relative_path, "doc_type": document.doc_type},
        )
    )

    order_index = 0
    for sec in sections:
        section_path = " > ".join(dict.fromkeys(sec.heading_path))
        parent_groups = _pack_section_into_parents(sec, config.parent_max_tokens)

        for group_idx, blocks in enumerate(parent_groups):
            parent_content = "\n\n".join(b.text for b in blocks).strip()
            if not parent_content:
                continue

            label_path = (
                f"{section_path} (part {group_idx + 1})" if len(parent_groups) > 1 else section_path
            )
            parent_id = sha256_id("parent", doc_id, str(order_index), label_path)
            code_langs = list(dict.fromkeys(b.language for b in blocks if b.kind == "code" and b.language))
            all_symbols: list[str] = []
            for b in blocks:
                if b.kind == "code":
                    all_symbols.extend(extract_code_symbols(b.raw_code, b.language))
            all_symbols = list(dict.fromkeys(all_symbols))

            parent = ParentSection(
                parent_id=parent_id,
                doc_id=doc_id,
                order_index=order_index,
                section_path=label_path,
                content=parent_content,
                token_count=count_tokens(parent_content),
                metadata={
                    "has_code": any(b.kind == "code" for b in blocks),
                    "code_languages": code_langs,
                    "symbols": all_symbols,
                },
            )
            parents.append(parent)

            # Dual-node HippoRAG 2: add each ParentSection as a graph node!
            nodes.append(
                KgNodeContribution(
                    node_id=parent_id,
                    canonical_name=canonicalize_name(f"{relative_path}::{label_path}"),
                    display_name=label_path,
                    node_type="section",
                    description=f"Section '{label_path}' in {relative_path}",
                    doc_id=doc_id,
                    parent_id=parent_id,
                    metadata={"relative_path": relative_path, "has_code": parent.metadata["has_code"]},
                )
            )
            edges.append(
                KgEdgeContribution(
                    edge_id=edge_id_for(doc_node_id, parent_id, "HAS_SECTION"),
                    source_id=doc_node_id,
                    target_id=parent_id,
                    relation_type="HAS_SECTION",
                    description=f"{doc_title} contains section {label_path}",
                    keywords="section, structure",
                    weight=1.0,
                    doc_id=doc_id,
                    parent_id=parent_id,
                )
            )

            # Build fine-grained, contextualized Child chunks pointing to this ParentSection.
            child_idx = 0
            last_prose_context = ""
            prose_buffer: list[str] = []
            prose_toks = 0

            def _flush_prose(cur_parent_id: str = parent_id, cur_label: str = label_path) -> None:
                nonlocal prose_buffer, prose_toks, child_idx
                if not prose_buffer:
                    return
                joined = "\n\n".join(prose_buffer).strip()
                prose_buffer = []
                prose_toks = 0
                for piece in _split_prose_by_tokens(joined, config.child_max_tokens):
                    breadcrumb = f"Document: {doc_title} ({relative_path}) | Section: {cur_label}"
                    search_text = f"[{breadcrumb}]\n\n{piece}"
                    children.append(
                        ChildChunk(
                            child_id=sha256_id("child", cur_parent_id, "prose", str(child_idx)),
                            parent_id=cur_parent_id,
                            doc_id=doc_id,
                            chunk_kind="prose",
                            breadcrumb=breadcrumb,
                            search_text=search_text,
                            token_count=count_tokens(search_text),
                            metadata={"section_path": cur_label},
                        )
                    )
                    child_idx += 1

            for blk in blocks:
                if blk.kind == "prose":
                    if not blk.text.startswith("#"):
                        last_prose_context = blk.text.strip().splitlines()[-1][:280]
                    btoks = count_tokens(blk.text)
                    if prose_buffer and prose_toks + btoks > config.child_max_tokens:
                        _flush_prose()
                    prose_buffer.append(blk.text)
                    prose_toks += btoks
                elif blk.kind == "code":
                    _flush_prose()
                    segments = split_code_structurally(
                        blk.raw_code, language=blk.language, max_tokens=config.code_max_tokens
                    )
                    for seg_idx, seg in enumerate(segments):
                        lang_label = blk.language or "code"
                        sym_str = f" | Symbols: {', '.join(seg.symbols[:10])}" if seg.symbols else ""
                        lead_str = f"\nContext: {last_prose_context}" if last_prose_context else ""
                        breadcrumb = (
                            f"Document: {doc_title} ({relative_path}) | Section: {label_path} "
                            f"| Code ({lang_label}){sym_str}"
                        )
                        search_text = f"[{breadcrumb}]{lead_str}\n```{lang_label}\n{seg.code}\n```"
                        children.append(
                            ChildChunk(
                                child_id=sha256_id("child", parent_id, "code", str(child_idx), str(seg_idx)),
                                parent_id=parent_id,
                                doc_id=doc_id,
                                chunk_kind="code",
                                breadcrumb=breadcrumb,
                                search_text=search_text,
                                token_count=count_tokens(search_text),
                                metadata={
                                    "language": lang_label,
                                    "symbols": seg.symbols,
                                    "section_path": label_path,
                                },
                            )
                        )
                        child_idx += 1

            _flush_prose()

            # Deterministic KG nodes & edges for code symbols defined/used in this section.
            for sym in all_symbols:
                canon = canonicalize_name(sym)
                if len(canon) < 3:
                    continue
                sym_node_id = node_id_for("symbol", canon)
                nodes.append(
                    KgNodeContribution(
                        node_id=sym_node_id,
                        canonical_name=canon,
                        display_name=sym,
                        node_type="symbol",
                        description=f"Code symbol '{sym}' referenced in {label_path} ({relative_path})",
                        doc_id=doc_id,
                        parent_id=parent_id,
                        metadata={"languages": code_langs},
                    )
                )
                edges.append(
                    KgEdgeContribution(
                        edge_id=edge_id_for(parent_id, sym_node_id, "CONTAINS_SYMBOL"),
                        source_id=parent_id,
                        target_id=sym_node_id,
                        relation_type="CONTAINS_SYMBOL",
                        description=f"Section '{label_path}' contains code referencing symbol {sym}",
                        keywords=f"code, symbol, {sym}",
                        weight=1.0,
                        doc_id=doc_id,
                        parent_id=parent_id,
                    )
                )

            # Deterministic Markdown cross-document links.
            for target_rel in _extract_internal_links(parent_content, relative_path):
                target_doc_node = node_id_for("document", canonicalize_name(target_rel))
                edges.append(
                    KgEdgeContribution(
                        edge_id=edge_id_for(parent_id, target_doc_node, "LINKS_TO"),
                        source_id=parent_id,
                        target_id=target_doc_node,
                        relation_type="LINKS_TO",
                        description=f"Section '{label_path}' links to {target_rel}",
                        keywords=f"link, reference, {target_rel}",
                        weight=1.2,
                        doc_id=doc_id,
                        parent_id=parent_id,
                    )
                )

            order_index += 1

    # Wire sequential prev/next parent links + NEXT_SECTION edges for multi-step tutorials.
    for idx, parent in enumerate(parents):
        if idx > 0:
            parent.prev_parent_id = parents[idx - 1].parent_id
        if idx + 1 < len(parents):
            next_parent = parents[idx + 1]
            parent.next_parent_id = next_parent.parent_id
            edges.append(
                KgEdgeContribution(
                    edge_id=edge_id_for(parent.parent_id, next_parent.parent_id, "NEXT_SECTION"),
                    source_id=parent.parent_id,
                    target_id=next_parent.parent_id,
                    relation_type="NEXT_SECTION",
                    description=f"Section '{parent.section_path}' is followed by '{next_parent.section_path}'",
                    keywords="sequence, next section",
                    weight=0.5,
                    doc_id=doc_id,
                    parent_id=parent.parent_id,
                )
            )

    return ParsedDocument(
        document=document,
        parents=parents,
        children=children,
        node_contributions=nodes,
        edge_contributions=edges,
    )
