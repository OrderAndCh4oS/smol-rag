# SQLite Storage, Caching, and Snapshots

SmolRAG v2 stores every document, section, chunk, full-text index, vector embedding, knowledge graph node/edge, contribution record, and cache entry inside a **single SQLite database** (`storage.db_path`, default `data/smol_rag.db`).

## Storage Architecture

`SqliteStore` configures SQLite with:

- `journal_mode = WAL` for safe concurrent reads alongside atomic writes
- `foreign_keys = ON` so cascading deletes never leave dangling sections, chunks, or contributions
- `synchronous = NORMAL` for fast ACID commits

### Core Tables

| Table | Purpose |
|---|---|
| `index_meta` | Stores `embedding_model_id` and `embedding_dimensions` fingerprint |
| `documents` | Portable relative `source_path`, `doc_type` (`markdown` \| `openapi`), `title`, SHA-256 `content_hash`, timestamps |
| `parent_sections` | Complete unbroken Markdown sections and OpenAPI Operation/Schema cards |
| `child_chunks` | Retrieval chunks with `float32` BLOB embeddings |
| `child_chunks_fts` | SQLite FTS5 virtual table (`unicode61 tokenchars '_/-.'`) powering BM25 search |
| `kg_nodes` / `kg_edges` | Materialized canonical graph nodes and edges with `float32` embeddings |
| `kg_node_contributions` / `kg_edge_contributions` | Per-document source-of-truth contributions enabling exact incremental deletes & updates |
| `embedding_cache` | Bounded LRU cache storing cached embeddings as compact binary `float32` BLOBs (~6 KB per 1536-dim vector) |
| `llm_cache` | Bounded LRU cache for chat, structured-output, and query completions scoped by model, messages, schema, and prompt |

## Embedding Fingerprint Guard

Switching embedding models or dimensions without rebuilding an index silently ruins cosine similarity results. `SqliteStore.ensure_embedding_fingerprint()` records `(model_id, dimensions)` in `index_meta` on first write and raises `EmbeddingModelMismatchError` immediately if a later run attempts to mix incompatible vectors. Run `smol-rag rebuild` whenever you switch embedding models.

## In-Memory Vector Matrix and NetworkX Cache

At startup and after any write transaction, `SqliteStore` loads normalized `float32` NumPy matrices (for chunk, entity, and edge embeddings) and builds the in-memory `networkx.DiGraph` for sub-millisecond matrix multiplication and Personalized PageRank traversal.

## Atomic Snapshots (`VACUUM INTO`) and GraphML Export

When deploying read-only indices to containers, serverless workers, or object storage (such as S3), copying a live WAL SQLite file directly can capture an inconsistent state and wastes space on caches and free pages.

Use `rag.snapshot()` or `smol-rag snapshot` to emit a clean, compacted, single-file `.db` via SQLite's native `VACUUM INTO`:

```bash
# Compact snapshot without LLM/embedding cache tables (ideal for publishing read-only indices)
smol-rag snapshot dist/smol_rag_snapshot.db

# Include cache tables in the snapshot
smol-rag snapshot dist/smol_rag_full.db --include-cache

# Export the materialized Knowledge Graph to GraphML for Gephi / Cytoscape
smol-rag export-graph data/kg.graphml
```

```python
from smol_rag import Settings, SmolRag

async def build_and_publish_snapshot() -> None:
    async with SmolRag(Settings.load()) as rag:
        await rag.ingest()
        snapshot_path = await rag.snapshot("dist/read_only.db", include_cache=False)
        print(f"Published clean snapshot at {snapshot_path}")
```
