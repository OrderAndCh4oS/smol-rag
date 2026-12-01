from __future__ import annotations

from pathlib import Path
from typing import Any

from smol_rag.config import Settings
from smol_rag.ingestion.pipeline import IngestionPipeline
from smol_rag.logging import configure_logging
from smol_rag.models import (
    DocType,
    DocumentRecord,
    IngestStats,
    ParsedDocument,
    QueryMode,
    QueryResult,
)
from smol_rag.providers import ProviderRegistry
from smol_rag.retrieval.engine import RetrievalEngine
from smol_rag.storage.sqlite_store import SqliteStore


class SmolRag:
    """
    Lightweight, model-agnostic Hybrid + Knowledge Graph RAG facade.
    Composes SqliteStore, ProviderRegistry, IngestionPipeline, and RetrievalEngine.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        store: SqliteStore | None = None,
        providers: ProviderRegistry | None = None,
    ) -> None:
        self.settings = settings or Settings.load()
        configure_logging(
            level=self.settings.storage.log_level,
            log_file=self.settings.storage.log_file,
        )
        self.store = store or SqliteStore(
            self.settings.storage.db_path,
            max_cache_entries=self.settings.storage.max_cache_entries,
        )
        self.providers = providers or ProviderRegistry.from_settings(
            self.settings,
            cache=self.store,
        )
        self.pipeline = IngestionPipeline(self.settings, self.store, self.providers)
        self.engine = RetrievalEngine(self.settings, self.store, self.providers)

    async def __aenter__(self) -> SmolRag:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    async def ingest(self, docs_dir: Path | str | None = None) -> IngestStats:
        """Incrementally synchronize docs_dir (adds, updates, deletes, and cross-links)."""
        return await self.pipeline.ingest_directory(docs_dir=docs_dir)

    async def ingest_text(
        self,
        relative_path: str,
        content: str,
        *,
        doc_type: DocType | None = None,
    ) -> ParsedDocument:
        """Ingest or update a single document from an in-memory string (supports explicit doc_type)."""
        return await self.pipeline.ingest_text(relative_path, content, doc_type=doc_type)

    async def rename_document(self, old_path: str, new_path: str) -> bool:
        """Rename/move an indexed document's path in place without re-embedding."""
        return await self.store.rename_document(old_path, new_path)

    async def delete_document(self, relative_path: str) -> bool:
        """Remove a document and recompute/prune all affected KG contributions."""
        return await self.store.delete_document_by_path(relative_path)

    async def rebuild(self, docs_dir: Path | str | None = None, *, keep_cache: bool = False) -> IngestStats:
        """Wipe indexed documents/vectors/KG and rebuild cleanly from docs_dir."""
        await self.store.wipe_index(keep_cache=keep_cache)
        return await self.ingest(docs_dir=docs_dir)

    async def query(
        self,
        text: str,
        *,
        mode: QueryMode = "auto",
        use_cache: bool | None = None,
    ) -> QueryResult:
        """Run a query using adaptive routing or an explicit retrieval mode."""
        return await self.engine.query(text, mode=mode, use_cache=use_cache)

    async def list_documents(self) -> list[DocumentRecord]:
        return await self.store.list_documents()

    async def stats(self) -> dict[str, Any]:
        return await self.store.get_stats()

    async def snapshot(self, output_path: Path | str, *, include_cache: bool = False) -> Path:
        """Export a single compacted, WAL-free SQLite snapshot file (ideal for S3 or backups)."""
        return await self.store.snapshot(output_path, include_cache=include_cache)

    async def export_graphml(self, output_path: Path | str) -> Path:
        return await self.store.export_graphml(output_path)

    async def aclose(self) -> None:
        await self.providers.aclose()
        await self.store.aclose()
