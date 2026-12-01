from __future__ import annotations

import asyncio
import time
from pathlib import Path

from smol_rag.config import Settings
from smol_rag.ingestion.crosslink import build_markdown_openapi_crosslinks
from smol_rag.ingestion.extractor import extract_llm_kg_for_section
from smol_rag.ingestion.ids import sha256_id
from smol_rag.ingestion.markdown import parse_markdown_document
from smol_rag.ingestion.openapi import load_openapi_dict, parse_openapi_document
from smol_rag.logging import logger
from smol_rag.models import DocType, IngestStats, ParsedDocument
from smol_rag.providers import ProviderRegistry
from smol_rag.providers.base import ChatMessage
from smol_rag.storage.sqlite_store import SqliteStore
from smol_rag.tokens import truncate_text_by_tokens

SUPPORTED_EXTENSIONS = {".md", ".mdx", ".txt", ".rst", ".yaml", ".yml", ".json"}


def discover_files(docs_dir: Path) -> list[tuple[str, Path]]:
    """Return sorted (posix_relative_path, absolute_path) pairs under docs_dir."""
    if not docs_dir.exists():
        return []
    found: list[tuple[str, Path]] = []
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file():
            continue
        if any(part.startswith(".") for part in path.relative_to(docs_dir).parts):
            continue
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            rel = path.relative_to(docs_dir).as_posix()
            found.append((rel, path))
    return found


class IngestionPipeline:
    """Async incremental ingestion pipeline with add/update/delete reconciliation."""

    def __init__(
        self,
        settings: Settings,
        store: SqliteStore,
        providers: ProviderRegistry,
    ) -> None:
        self.settings = settings
        self.store = store
        self.providers = providers

    async def _add_contextual_summaries(self, parsed: ParsedDocument, full_text: str) -> None:
        """Optional Anthropic-style contextual preface generation (opt-in via config)."""
        doc_excerpt = truncate_text_by_tokens(full_text, 4000)
        sem = asyncio.Semaphore(self.settings.ingestion.concurrency)

        async def _summarize(child) -> None:
            async with sem:
                messages = [
                    ChatMessage(
                        role="system",
                        content=(
                            "Write a single concise sentence situating the excerpt within the broader document. "
                            "Preserve key entity names, API endpoints, preconditions, or caveats."
                        ),
                        cache_control=True,
                    ),
                    ChatMessage(
                        role="user",
                        content=f"<document>\n{doc_excerpt}\n</document>\n\n<excerpt>\n{child.search_text}\n</excerpt>",
                    ),
                ]
                try:
                    resp = await self.providers.fast.complete(messages, temperature=0.0, max_tokens=120)
                    summary = resp.content.strip()
                    if summary:
                        child.search_text = f"Context Summary: {summary}\n\n{child.search_text}"
                        child.metadata["contextual_summary"] = summary
                except Exception as exc:
                    logger.warning("Contextual summary skipped for %s: %s", child.child_id, exc)

        await asyncio.gather(*(_summarize(c) for c in parsed.children))

    async def _run_selective_kg_extraction(self, parsed: ParsedDocument) -> None:
        mode = self.settings.ingestion.kg_extraction_mode
        if mode == "deterministic":
            return
        # OpenAPI specs already produce a 100% deterministic typed KG — never waste LLM tokens on them.
        if parsed.document.doc_type == "openapi":
            return

        sem = asyncio.Semaphore(self.settings.ingestion.concurrency)

        async def _extract(parent) -> tuple[list, list]:
            # In hybrid mode, skip very short sections (<30 tokens) that lack extractable relations.
            if mode == "hybrid" and parent.token_count < 30:
                return [], []
            async with sem:
                try:
                    n, e, _ = await extract_llm_kg_for_section(
                        parent,
                        self.providers.fast,
                        entity_types=self.settings.ingestion.entity_types,
                        relative_path=parsed.document.relative_path,
                    )
                    return n, e
                except Exception as exc:
                    logger.warning(
                        "LLM KG extraction failed for %s (%s): %s",
                        parsed.document.relative_path,
                        parent.section_path,
                        exc,
                    )
                    return [], []

        results = await asyncio.gather(*(_extract(p) for p in parsed.parents))
        for n_list, e_list in results:
            parsed.node_contributions.extend(n_list)
            parsed.edge_contributions.extend(e_list)

    async def _embed_and_commit(self, parsed: ParsedDocument) -> None:
        # 1. Deduplicate node/edge embed texts cleanly (guaranteed 1:1 index alignment!).
        child_ids = [c.child_id for c in parsed.children]
        child_texts = [c.search_text for c in parsed.children]

        embeddable_nodes: dict[str, str] = {}
        for nc in parsed.node_contributions:
            # Skip structural section nodes from node vector index (children already cover passages).
            if nc.node_type == "section":
                continue
            embeddable_nodes[nc.node_id] = f"{nc.display_name} ({nc.node_type}): {nc.description}"

        structural_edge_types = {
            "HAS_SECTION",
            "NEXT_SECTION",
            "MENTIONS_ENTITY",
            "CONTAINS_SYMBOL",
            "HAS_OPERATION",
            "HAS_TAG",
            "IN_TAG",
            "DEFINES_AUTH",
        }
        embeddable_edges: dict[str, str] = {}
        for ec in parsed.edge_contributions:
            if ec.relation_type in structural_edge_types:
                continue
            embeddable_edges[ec.edge_id] = f"{ec.relation_type} {ec.keywords}: {ec.description}"

        node_ids = list(embeddable_nodes.keys())
        node_texts = [embeddable_nodes[nid] for nid in node_ids]
        edge_ids = list(embeddable_edges.keys())
        edge_texts = [embeddable_edges[eid] for eid in edge_ids]

        all_texts = child_texts + node_texts + edge_texts
        all_vectors = await self.providers.embedding.embed_documents(all_texts) if all_texts else []

        if all_vectors:
            await self.store.ensure_embedding_fingerprint(
                self.providers.embedding.model_id,
                len(all_vectors[0]),
            )

        c_end = len(child_ids)
        n_end = c_end + len(node_ids)
        child_embeddings = dict(zip(child_ids, all_vectors[:c_end], strict=True))
        node_embeddings = dict(zip(node_ids, all_vectors[c_end:n_end], strict=True))
        edge_embeddings = dict(zip(edge_ids, all_vectors[n_end:], strict=True))

        await self.store.upsert_document(
            document=parsed.document,
            parents=parsed.parents,
            children=parsed.children,
            child_embeddings=child_embeddings,
            node_contributions=parsed.node_contributions,
            edge_contributions=parsed.edge_contributions,
            node_embeddings=node_embeddings,
            edge_embeddings=edge_embeddings,
        )

    async def ingest_text(
        self,
        relative_path: str,
        raw_text: str,
        *,
        doc_type: DocType | None = None,
    ) -> ParsedDocument:
        """Parse, enrich, embed, and atomically commit a single document."""
        openapi_spec = (
            load_openapi_dict(raw_text, relative_path, force_openapi=(doc_type == "openapi"))
            if doc_type in (None, "openapi")
            else None
        )
        if openapi_spec is not None:
            parsed = parse_openapi_document(relative_path, raw_text, openapi_spec, self.settings.ingestion)
        elif doc_type == "markdown" or (doc_type is None and relative_path.lower().endswith((".md", ".mdx"))):
            parsed = parse_markdown_document(
                relative_path, raw_text, self.settings.ingestion, doc_type="markdown"
            )
        else:
            parsed = parse_markdown_document(
                relative_path, raw_text, self.settings.ingestion, doc_type="text"
            )

        if self.settings.ingestion.contextual_summaries and parsed.children:
            await self._add_contextual_summaries(parsed, raw_text)

        await self._run_selective_kg_extraction(parsed)
        await self._embed_and_commit(parsed)
        return parsed

    async def ingest_directory(self, docs_dir: Path | str | None = None) -> IngestStats:
        """
        Synchronize docs_dir into the SQLite store:
        - Skips unchanged files (hash match)
        - Adds new files and re-indexes modified files atomically
        - Deletes removed/renamed files cleanly (recomputing shared KG contributions)
        - Rebuilds deterministic Markdown <-> OpenAPI cross-links when relevant docs change
        """
        start = time.perf_counter()
        root = Path(docs_dir) if docs_dir is not None else self.settings.docs_dir
        discovered = discover_files(root)
        discovered_paths = {rel for rel, _ in discovered}

        existing_docs = {doc.relative_path: doc for doc in await self.store.list_documents()}
        stats = IngestStats()

        # 1. Remove documents deleted from disk.
        for old_path in sorted(set(existing_docs.keys()) - discovered_paths):
            if await self.store.delete_document_by_path(old_path):
                logger.info("Removed deleted document from index: %s", old_path)
                stats.deleted += 1

        # 2. Process new or modified documents concurrently.
        sem = asyncio.Semaphore(self.settings.ingestion.concurrency)
        changed_any = stats.deleted > 0

        async def _process(rel_path: str, abs_path: Path) -> None:
            nonlocal changed_any
            async with sem:
                try:
                    raw_text = await asyncio.to_thread(abs_path.read_text, encoding="utf-8")
                    content_hash = sha256_id("hash", raw_text, length=32)
                    existing = existing_docs.get(rel_path)
                    if existing is not None and existing.content_hash == content_hash:
                        stats.skipped += 1
                        return

                    is_update = existing is not None
                    logger.info("%s document: %s", "Updating" if is_update else "Importing", rel_path)
                    await self.ingest_text(rel_path, raw_text)
                    changed_any = True
                    if is_update:
                        stats.updated += 1
                    else:
                        stats.added += 1
                except Exception as exc:
                    logger.error("Failed to ingest %s: %s", rel_path, exc)
                    stats.failed += 1
                    stats.errors.append(f"{rel_path}: {exc}")

        await asyncio.gather(*(_process(rel, abs_p) for rel, abs_p in discovered))

        # 3. Rebuild Markdown <-> OpenAPI cross-links if any document changed.
        if changed_any:
            crosslinks = await build_markdown_openapi_crosslinks(self.store)
            if crosslinks:
                texts = [f"{e.relation_type} {e.keywords}: {e.description}" for e in crosslinks]
                vecs = await self.providers.embedding.embed_documents(texts)
                emb_map = {e.edge_id: vec for e, vec in zip(crosslinks, vecs, strict=True)}
                await self.store.upsert_edge_contributions(crosslinks, emb_map)

        db_stats = await self.store.get_stats()
        stats.total_parents = db_stats["parent_sections"]
        stats.total_children = db_stats["child_chunks"]
        stats.total_nodes = db_stats["kg_nodes"]
        stats.total_edges = db_stats["kg_edges"]
        stats.duration_seconds = round(time.perf_counter() - start, 3)
        return stats
