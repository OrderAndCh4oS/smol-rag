from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from smol_rag.models import (
    ChildChunk,
    DocumentRecord,
    KgEdgeContribution,
    KgNodeContribution,
    ParentSection,
)

SCHEMA_VERSION = "2"


class EmbeddingMismatchError(RuntimeError):
    """Raised when the configured embedding model or dimensions conflict with the stored index."""


def _vec_to_blob(vec: list[float] | np.ndarray | None) -> bytes | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    return arr.tobytes()


def _blob_to_vec(blob: bytes | None) -> np.ndarray | None:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32).copy()


def _normalize_matrix(vectors: list[np.ndarray]) -> np.ndarray:
    if not vectors:
        return np.empty((0, 0), dtype=np.float32)
    mat = np.vstack(vectors).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return mat / norms


def _normalize_query(vec: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return arr / norm


def _sanitize_fts5_query(query: str) -> str:
    """Turn arbitrary user queries (including URLs, code, punctuation) into a safe FTS5 query."""
    tokens = re.findall(r"[A-Za-z0-9_./-]+", query)
    cleaned: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        tok = tok.strip(".-/")
        if len(tok) < 2:
            continue
        low = tok.lower()
        if low in {"and", "or", "not", "near"} or low in seen:
            continue
        seen.add(low)
        # Double-quote each token so FTS5 operators/punctuation inside paths or identifiers are literal.
        escaped = tok.replace('"', '""')
        cleaned.append(f'"{escaped}"')
    if not cleaned:
        return ""
    return " OR ".join(cleaned[:24])


@dataclass
class _VectorIndex:
    ids: list[str]
    matrix: np.ndarray  # L2-normalized float32 (N, D)

    def search(self, query_vec: list[float] | np.ndarray, top_k: int, min_score: float = 0.0) -> list[tuple[str, float]]:
        if not self.ids or self.matrix.size == 0 or top_k <= 0:
            return []
        q = _normalize_query(query_vec)
        if q.shape[0] != self.matrix.shape[1]:
            raise EmbeddingMismatchError(
                f"Query vector dimension ({q.shape[0]}) does not match stored index dimension ({self.matrix.shape[1]})."
            )
        scores = self.matrix @ q
        k = min(top_k, len(self.ids))
        if k == len(self.ids):
            top_indices = np.argsort(-scores)
        else:
            part = np.argpartition(-scores, k - 1)[:k]
            top_indices = part[np.argsort(-scores[part])]
        results: list[tuple[str, float]] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score >= min_score:
                results.append((self.ids[int(idx)], score))
        return results


class SqliteStore:
    """
    Unified ACID SQLite store (WAL + FTS5 BM25 + float32 vector BLOBs + materialized KG + LRU cache)
    paired with synchronized in-memory NumPy vector matrices and NetworkX DiGraph for fast retrieval.
    """

    def __init__(self, db_path: Path | str, *, max_cache_entries: int = 10_000) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_cache_entries = max(100, max_cache_entries)
        self._lock = asyncio.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

        self._child_index = _VectorIndex([], np.empty((0, 0), dtype=np.float32))
        self._node_index = _VectorIndex([], np.empty((0, 0), dtype=np.float32))
        self._edge_index = _VectorIndex([], np.empty((0, 0), dtype=np.float32))
        self.graph: nx.DiGraph = nx.DiGraph()
        self._reload_memory_caches_sync()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            PRAGMA journal_mode=WAL;
            PRAGMA foreign_keys=ON;
            PRAGMA synchronous=NORMAL;
            PRAGMA busy_timeout=5000;

            CREATE TABLE IF NOT EXISTS index_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                relative_path TEXT UNIQUE NOT NULL,
                content_hash TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                title TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS parent_sections (
                parent_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                order_index INTEGER NOT NULL,
                section_path TEXT NOT NULL,
                content TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                prev_parent_id TEXT,
                next_parent_id TEXT,
                metadata_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_parents_doc ON parent_sections(doc_id, order_index);

            CREATE TABLE IF NOT EXISTS child_chunks (
                child_id TEXT PRIMARY KEY,
                parent_id TEXT NOT NULL REFERENCES parent_sections(parent_id) ON DELETE CASCADE,
                doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                chunk_kind TEXT NOT NULL,
                breadcrumb TEXT NOT NULL,
                search_text TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                metadata_json TEXT NOT NULL,
                embedding BLOB
            );
            CREATE INDEX IF NOT EXISTS idx_children_parent ON child_chunks(parent_id);
            CREATE INDEX IF NOT EXISTS idx_children_doc ON child_chunks(doc_id);

            CREATE VIRTUAL TABLE IF NOT EXISTS child_chunks_fts USING fts5(
                child_id UNINDEXED,
                breadcrumb,
                search_text,
                tokenize='porter unicode61 tokenchars ''_/-.'''
            );

            CREATE TABLE IF NOT EXISTS kg_node_contributions (
                node_id TEXT NOT NULL,
                doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                parent_id TEXT NOT NULL,
                canonical_name TEXT NOT NULL,
                display_name TEXT NOT NULL,
                node_type TEXT NOT NULL,
                description TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                PRIMARY KEY (node_id, doc_id, parent_id)
            );
            CREATE INDEX IF NOT EXISTS idx_kg_node_contrib_doc ON kg_node_contributions(doc_id);

            CREATE TABLE IF NOT EXISTS kg_nodes (
                node_id TEXT PRIMARY KEY,
                canonical_name TEXT NOT NULL,
                display_name TEXT NOT NULL,
                node_type TEXT NOT NULL,
                description TEXT NOT NULL,
                parent_ids_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                embedding BLOB
            );
            CREATE INDEX IF NOT EXISTS idx_kg_nodes_canonical ON kg_nodes(canonical_name);

            CREATE TABLE IF NOT EXISTS kg_edge_contributions (
                edge_id TEXT NOT NULL,
                doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                parent_id TEXT NOT NULL,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                relation_type TEXT NOT NULL,
                description TEXT NOT NULL,
                keywords TEXT NOT NULL,
                weight REAL NOT NULL,
                metadata_json TEXT NOT NULL,
                PRIMARY KEY (edge_id, doc_id, parent_id)
            );
            CREATE INDEX IF NOT EXISTS idx_kg_edge_contrib_doc ON kg_edge_contributions(doc_id);

            CREATE TABLE IF NOT EXISTS kg_edges (
                edge_id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                relation_type TEXT NOT NULL,
                description TEXT NOT NULL,
                keywords TEXT NOT NULL,
                weight REAL NOT NULL,
                parent_ids_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                embedding BLOB
            );
            CREATE INDEX IF NOT EXISTS idx_kg_edges_src ON kg_edges(source_id);
            CREATE INDEX IF NOT EXISTS idx_kg_edges_tgt ON kg_edges(target_id);

            CREATE TABLE IF NOT EXISTS llm_cache (
                namespace TEXT NOT NULL,
                cache_key TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                last_accessed_at REAL NOT NULL,
                PRIMARY KEY (namespace, cache_key)
            );
            CREATE INDEX IF NOT EXISTS idx_llm_cache_lru ON llm_cache(last_accessed_at);

            CREATE TABLE IF NOT EXISTS embedding_cache (
                cache_key TEXT PRIMARY KEY,
                vector BLOB NOT NULL,
                last_accessed_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_embedding_cache_lru ON embedding_cache(last_accessed_at);
            """
        )
        cur.execute(
            "INSERT OR IGNORE INTO index_meta(key, value) VALUES ('schema_version', ?)",
            (SCHEMA_VERSION,),
        )
        self._conn.commit()

    def _reload_memory_caches_sync(self) -> None:
        cur = self._conn.cursor()

        child_ids: list[str] = []
        child_vecs: list[np.ndarray] = []
        for row in cur.execute("SELECT child_id, embedding FROM child_chunks WHERE embedding IS NOT NULL ORDER BY child_id"):
            vec = _blob_to_vec(row["embedding"])
            if vec is not None:
                child_ids.append(row["child_id"])
                child_vecs.append(vec)
        self._child_index = _VectorIndex(child_ids, _normalize_matrix(child_vecs))

        node_ids: list[str] = []
        node_vecs: list[np.ndarray] = []
        graph = nx.DiGraph()
        for row in cur.execute(
            "SELECT node_id, canonical_name, display_name, node_type, description, parent_ids_json, metadata_json, embedding FROM kg_nodes ORDER BY node_id"
        ):
            nid = row["node_id"]
            graph.add_node(
                nid,
                canonical_name=row["canonical_name"],
                display_name=row["display_name"],
                node_type=row["node_type"],
                description=row["description"],
                parent_ids=json.loads(row["parent_ids_json"]),
                metadata=json.loads(row["metadata_json"]),
            )
            vec = _blob_to_vec(row["embedding"])
            if vec is not None:
                node_ids.append(nid)
                node_vecs.append(vec)
        self._node_index = _VectorIndex(node_ids, _normalize_matrix(node_vecs))

        edge_ids: list[str] = []
        edge_vecs: list[np.ndarray] = []
        for row in cur.execute(
            "SELECT edge_id, source_id, target_id, relation_type, description, keywords, weight, parent_ids_json, metadata_json, embedding FROM kg_edges ORDER BY edge_id"
        ):
            eid = row["edge_id"]
            src = row["source_id"]
            tgt = row["target_id"]
            # Avoid creating untyped ghost nodes when loading edges.
            if not graph.has_node(src):
                graph.add_node(
                    src,
                    canonical_name=src,
                    display_name=src,
                    node_type="stub",
                    description="",
                    parent_ids=[],
                    metadata={},
                )
            if not graph.has_node(tgt):
                graph.add_node(
                    tgt,
                    canonical_name=tgt,
                    display_name=tgt,
                    node_type="stub",
                    description="",
                    parent_ids=[],
                    metadata={},
                )
            graph.add_edge(
                src,
                tgt,
                edge_id=eid,
                relation_type=row["relation_type"],
                description=row["description"],
                keywords=row["keywords"],
                weight=float(row["weight"]),
                parent_ids=json.loads(row["parent_ids_json"]),
                metadata=json.loads(row["metadata_json"]),
            )
            vec = _blob_to_vec(row["embedding"])
            if vec is not None:
                edge_ids.append(eid)
                edge_vecs.append(vec)
        self._edge_index = _VectorIndex(edge_ids, _normalize_matrix(edge_vecs))
        self.graph = graph

    def _rematerialize_nodes_sync(
        self,
        cur: sqlite3.Cursor,
        node_ids: set[str],
        node_embeddings: dict[str, list[float]] | None = None,
    ) -> None:
        node_embeddings = node_embeddings or {}
        for nid in node_ids:
            rows = cur.execute(
                """
                SELECT canonical_name, display_name, node_type, description, parent_id, metadata_json
                FROM kg_node_contributions
                WHERE node_id = ?
                ORDER BY doc_id, parent_id
                """,
                (nid,),
            ).fetchall()
            if not rows:
                cur.execute("DELETE FROM kg_nodes WHERE node_id = ?", (nid,))
                continue

            canonical_name = rows[0]["canonical_name"]
            display_name = rows[0]["display_name"]
            node_types = list(dict.fromkeys(r["node_type"] for r in rows if r["node_type"]))
            # Prefer structured/specific types over generic fallback.
            node_type = node_types[0] if node_types else "entity"
            descriptions = list(dict.fromkeys(r["description"].strip() for r in rows if r["description"].strip()))
            merged_desc = " | ".join(descriptions[:10])
            parent_ids = list(dict.fromkeys(r["parent_id"] for r in rows if r["parent_id"]))
            merged_meta: dict[str, Any] = {}
            for r in rows:
                merged_meta.update(json.loads(r["metadata_json"]))
            if len(node_types) > 1:
                merged_meta["all_types"] = node_types

            emb_blob = _vec_to_blob(node_embeddings.get(nid))
            if emb_blob is None:
                existing = cur.execute("SELECT embedding FROM kg_nodes WHERE node_id = ?", (nid,)).fetchone()
                emb_blob = existing["embedding"] if existing else None

            cur.execute(
                """
                INSERT INTO kg_nodes(node_id, canonical_name, display_name, node_type, description, parent_ids_json, metadata_json, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    canonical_name=excluded.canonical_name,
                    display_name=excluded.display_name,
                    node_type=excluded.node_type,
                    description=excluded.description,
                    parent_ids_json=excluded.parent_ids_json,
                    metadata_json=excluded.metadata_json,
                    embedding=COALESCE(excluded.embedding, kg_nodes.embedding)
                """,
                (
                    nid,
                    canonical_name,
                    display_name,
                    node_type,
                    merged_desc,
                    json.dumps(parent_ids),
                    json.dumps(merged_meta),
                    emb_blob,
                ),
            )

    def _rematerialize_edges_sync(
        self,
        cur: sqlite3.Cursor,
        edge_ids: set[str],
        edge_embeddings: dict[str, list[float]] | None = None,
    ) -> None:
        edge_embeddings = edge_embeddings or {}
        for eid in edge_ids:
            rows = cur.execute(
                """
                SELECT source_id, target_id, relation_type, description, keywords, weight, parent_id, metadata_json
                FROM kg_edge_contributions
                WHERE edge_id = ?
                ORDER BY doc_id, parent_id
                """,
                (eid,),
            ).fetchall()
            if not rows:
                cur.execute("DELETE FROM kg_edges WHERE edge_id = ?", (eid,))
                continue

            source_id = rows[0]["source_id"]
            target_id = rows[0]["target_id"]
            relation_type = rows[0]["relation_type"]
            descriptions = list(dict.fromkeys(r["description"].strip() for r in rows if r["description"].strip()))
            keywords = list(dict.fromkeys(r["keywords"].strip() for r in rows if r["keywords"].strip()))
            total_weight = float(sum(float(r["weight"]) for r in rows))
            parent_ids = list(dict.fromkeys(r["parent_id"] for r in rows if r["parent_id"]))
            merged_meta: dict[str, Any] = {}
            for r in rows:
                merged_meta.update(json.loads(r["metadata_json"]))

            emb_blob = _vec_to_blob(edge_embeddings.get(eid))
            if emb_blob is None:
                existing = cur.execute("SELECT embedding FROM kg_edges WHERE edge_id = ?", (eid,)).fetchone()
                emb_blob = existing["embedding"] if existing else None

            cur.execute(
                """
                INSERT INTO kg_edges(edge_id, source_id, target_id, relation_type, description, keywords, weight, parent_ids_json, metadata_json, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(edge_id) DO UPDATE SET
                    source_id=excluded.source_id,
                    target_id=excluded.target_id,
                    relation_type=excluded.relation_type,
                    description=excluded.description,
                    keywords=excluded.keywords,
                    weight=excluded.weight,
                    parent_ids_json=excluded.parent_ids_json,
                    metadata_json=excluded.metadata_json,
                    embedding=COALESCE(excluded.embedding, kg_edges.embedding)
                """,
                (
                    eid,
                    source_id,
                    target_id,
                    relation_type,
                    " | ".join(descriptions[:10]),
                    ", ".join(keywords[:20]),
                    total_weight,
                    json.dumps(parent_ids),
                    json.dumps(merged_meta),
                    emb_blob,
                ),
            )

    # ------------------------------------------------------------------ #
    # Index metadata & embedding fingerprint guards
    # ------------------------------------------------------------------ #
    def _ensure_fingerprint_sync(self, model_id: str, dimensions: int) -> None:
        cur = self._conn.cursor()
        rows = dict(cur.execute("SELECT key, value FROM index_meta").fetchall())
        stored_model = rows.get("embedding_model_id")
        stored_dims = rows.get("embedding_dimensions")

        if stored_model and stored_model != model_id:
            raise EmbeddingMismatchError(
                f"Index was built with embedding model '{stored_model}', "
                f"but current config uses '{model_id}'. Run `smol-rag rebuild` to re-index."
            )
        if stored_dims and int(stored_dims) != dimensions:
            raise EmbeddingMismatchError(
                f"Index was built with {stored_dims}-dim embeddings, "
                f"but current model returns {dimensions}-dim vectors. Run `smol-rag rebuild`."
            )

        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO index_meta(key, value) VALUES ('embedding_model_id', ?)",
                (model_id,),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO index_meta(key, value) VALUES ('embedding_dimensions', ?)",
                (str(dimensions),),
            )

    async def ensure_embedding_fingerprint(self, model_id: str, dimensions: int) -> None:
        async with self._lock:
            await asyncio.to_thread(self._ensure_fingerprint_sync, model_id, dimensions)

    async def get_index_meta(self) -> dict[str, str]:
        async with self._lock:
            def _fetch() -> dict[str, str]:
                return dict(self._conn.execute("SELECT key, value FROM index_meta").fetchall())
            return await asyncio.to_thread(_fetch)

    # ------------------------------------------------------------------ #
    # Document lifecycle (ACID upsert & delete with exact KG recompute)
    # ------------------------------------------------------------------ #
    async def list_documents(self) -> list[DocumentRecord]:
        async with self._lock:
            def _fetch() -> list[DocumentRecord]:
                rows = self._conn.execute(
                    "SELECT doc_id, relative_path, content_hash, doc_type, title, metadata_json, updated_at "
                    "FROM documents ORDER BY relative_path"
                ).fetchall()
                return [
                    DocumentRecord(
                        doc_id=r["doc_id"],
                        relative_path=r["relative_path"],
                        content_hash=r["content_hash"],
                        doc_type=r["doc_type"],
                        title=r["title"],
                        metadata=json.loads(r["metadata_json"]),
                        updated_at=float(r["updated_at"]),
                    )
                    for r in rows
                ]
            return await asyncio.to_thread(_fetch)

    async def get_document_by_path(self, relative_path: str) -> DocumentRecord | None:
        async with self._lock:
            def _fetch() -> DocumentRecord | None:
                row = self._conn.execute(
                    "SELECT doc_id, relative_path, content_hash, doc_type, title, metadata_json, updated_at "
                    "FROM documents WHERE relative_path = ?",
                    (relative_path,),
                ).fetchone()
                if not row:
                    return None
                return DocumentRecord(
                    doc_id=row["doc_id"],
                    relative_path=row["relative_path"],
                    content_hash=row["content_hash"],
                    doc_type=row["doc_type"],
                    title=row["title"],
                    metadata=json.loads(row["metadata_json"]),
                    updated_at=float(row["updated_at"]),
                )
            return await asyncio.to_thread(_fetch)

    def _delete_doc_in_tx(self, cur: sqlite3.Cursor, doc_id: str) -> tuple[set[str], set[str]]:
        affected_nodes = {
            r["node_id"]
            for r in cur.execute("SELECT DISTINCT node_id FROM kg_node_contributions WHERE doc_id = ?", (doc_id,))
        }
        affected_edges = {
            r["edge_id"]
            for r in cur.execute("SELECT DISTINCT edge_id FROM kg_edge_contributions WHERE doc_id = ?", (doc_id,))
        }
        child_ids = [r["child_id"] for r in cur.execute("SELECT child_id FROM child_chunks WHERE doc_id = ?", (doc_id,))]
        if child_ids:
            cur.executemany("DELETE FROM child_chunks_fts WHERE child_id = ?", [(cid,) for cid in child_ids])
        cur.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        return affected_nodes, affected_edges

    async def upsert_document(
        self,
        document: DocumentRecord,
        parents: list[ParentSection],
        children: list[ChildChunk],
        child_embeddings: dict[str, list[float]],
        node_contributions: list[KgNodeContribution],
        edge_contributions: list[KgEdgeContribution],
        node_embeddings: dict[str, list[float]] | None = None,
        edge_embeddings: dict[str, list[float]] | None = None,
    ) -> None:
        async with self._lock:
            def _write() -> None:
                cur = self._conn.cursor()
                with self._conn:
                    affected_nodes: set[str] = set()
                    affected_edges: set[str] = set()

                    # Remove any existing version for this path OR doc_id atomically.
                    existing = cur.execute(
                        "SELECT doc_id FROM documents WHERE relative_path = ? OR doc_id = ?",
                        (document.relative_path, document.doc_id),
                    ).fetchall()
                    for row in existing:
                        n_ids, e_ids = self._delete_doc_in_tx(cur, row["doc_id"])
                        affected_nodes.update(n_ids)
                        affected_edges.update(e_ids)

                    cur.execute(
                        """
                        INSERT INTO documents(doc_id, relative_path, content_hash, doc_type, title, metadata_json, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            document.doc_id,
                            document.relative_path,
                            document.content_hash,
                            document.doc_type,
                            document.title,
                            json.dumps(document.metadata),
                            document.updated_at or time.time(),
                        ),
                    )

                    cur.executemany(
                        """
                        INSERT INTO parent_sections(parent_id, doc_id, order_index, section_path, content, token_count, prev_parent_id, next_parent_id, metadata_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                p.parent_id,
                                p.doc_id,
                                p.order_index,
                                p.section_path,
                                p.content,
                                p.token_count,
                                p.prev_parent_id,
                                p.next_parent_id,
                                json.dumps(p.metadata),
                            )
                            for p in parents
                        ],
                    )

                    cur.executemany(
                        """
                        INSERT INTO child_chunks(child_id, parent_id, doc_id, chunk_kind, breadcrumb, search_text, token_count, metadata_json, embedding)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                c.child_id,
                                c.parent_id,
                                c.doc_id,
                                c.chunk_kind,
                                c.breadcrumb,
                                c.search_text,
                                c.token_count,
                                json.dumps(c.metadata),
                                _vec_to_blob(child_embeddings.get(c.child_id)),
                            )
                            for c in children
                        ],
                    )

                    cur.executemany(
                        "INSERT INTO child_chunks_fts(child_id, breadcrumb, search_text) VALUES (?, ?, ?)",
                        [(c.child_id, c.breadcrumb, c.search_text) for c in children],
                    )

                    for nc in node_contributions:
                        affected_nodes.add(nc.node_id)
                        cur.execute(
                            """
                            INSERT OR REPLACE INTO kg_node_contributions(
                                node_id, doc_id, parent_id, canonical_name, display_name, node_type, description, metadata_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                nc.node_id,
                                nc.doc_id,
                                nc.parent_id or "",
                                nc.canonical_name,
                                nc.display_name,
                                nc.node_type,
                                nc.description,
                                json.dumps(nc.metadata),
                            ),
                        )

                    for ec in edge_contributions:
                        affected_edges.add(ec.edge_id)
                        cur.execute(
                            """
                            INSERT OR REPLACE INTO kg_edge_contributions(
                                edge_id, doc_id, parent_id, source_id, target_id, relation_type, description, keywords, weight, metadata_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                ec.edge_id,
                                ec.doc_id,
                                ec.parent_id or "",
                                ec.source_id,
                                ec.target_id,
                                ec.relation_type,
                                ec.description,
                                ec.keywords,
                                float(ec.weight),
                                json.dumps(ec.metadata),
                            ),
                        )

                    self._rematerialize_nodes_sync(cur, affected_nodes, node_embeddings)
                    self._rematerialize_edges_sync(cur, affected_edges, edge_embeddings)

                self._reload_memory_caches_sync()

            await asyncio.to_thread(_write)

    async def upsert_edge_contributions(
        self,
        edge_contributions: list[KgEdgeContribution],
        edge_embeddings: dict[str, list[float]] | None = None,
    ) -> None:
        if not edge_contributions:
            return
        async with self._lock:
            def _write() -> None:
                cur = self._conn.cursor()
                affected_edges: set[str] = set()
                with self._conn:
                    for ec in edge_contributions:
                        affected_edges.add(ec.edge_id)
                        cur.execute(
                            """
                            INSERT OR REPLACE INTO kg_edge_contributions(
                                edge_id, doc_id, parent_id, source_id, target_id, relation_type, description, keywords, weight, metadata_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                ec.edge_id,
                                ec.doc_id,
                                ec.parent_id or "",
                                ec.source_id,
                                ec.target_id,
                                ec.relation_type,
                                ec.description,
                                ec.keywords,
                                float(ec.weight),
                                json.dumps(ec.metadata),
                            ),
                        )
                    self._rematerialize_edges_sync(cur, affected_edges, edge_embeddings)
                self._reload_memory_caches_sync()

            await asyncio.to_thread(_write)

    async def rename_document(self, old_path: str, new_path: str) -> bool:
        """
        Atomically rename/move an indexed document's relative_path in place without re-embedding.
        Updates document path, child breadcrumbs & FTS5 entries, and KG node metadata.
        """
        if old_path == new_path:
            return await self.get_document_by_path(old_path) is not None

        async with self._lock:
            def _rename() -> bool:
                cur = self._conn.cursor()
                row = cur.execute(
                    "SELECT doc_id FROM documents WHERE relative_path = ?",
                    (old_path,),
                ).fetchone()
                if not row:
                    return False
                doc_id = row["doc_id"]

                with self._conn:
                    # If another document already occupies new_path, remove it first to keep path unique.
                    conflict = cur.execute(
                        "SELECT doc_id FROM documents WHERE relative_path = ? AND doc_id != ?",
                        (new_path, doc_id),
                    ).fetchone()
                    affected_nodes: set[str] = set()
                    affected_edges: set[str] = set()
                    if conflict:
                        n_ids, e_ids = self._delete_doc_in_tx(cur, conflict["doc_id"])
                        affected_nodes.update(n_ids)
                        affected_edges.update(e_ids)

                    cur.execute(
                        "UPDATE documents SET relative_path = ?, updated_at = ? WHERE doc_id = ?",
                        (new_path, time.time(), doc_id),
                    )

                    # Refresh child breadcrumbs & search text prefixes and keep FTS5 in sync.
                    child_rows = cur.execute(
                        "SELECT child_id, breadcrumb, search_text FROM child_chunks WHERE doc_id = ?",
                        (doc_id,),
                    ).fetchall()
                    for c_row in child_rows:
                        cid = c_row["child_id"]
                        new_bc = c_row["breadcrumb"].replace(f"({old_path})", f"({new_path})")
                        new_st = c_row["search_text"].replace(f"({old_path})", f"({new_path})")
                        cur.execute(
                            "UPDATE child_chunks SET breadcrumb = ?, search_text = ? WHERE child_id = ?",
                            (new_bc, new_st, cid),
                        )
                        cur.execute("DELETE FROM child_chunks_fts WHERE child_id = ?", (cid,))
                        cur.execute(
                            "INSERT INTO child_chunks_fts(child_id, breadcrumb, search_text) VALUES (?, ?, ?)",
                            (cid, new_bc, new_st),
                        )

                    # Refresh relative_path metadata on KG node contributions belonging to this doc.
                    node_rows = cur.execute(
                        "SELECT node_id, parent_id, description, metadata_json FROM kg_node_contributions WHERE doc_id = ?",
                        (doc_id,),
                    ).fetchall()
                    for n_row in node_rows:
                        meta = json.loads(n_row["metadata_json"])
                        changed = False
                        if meta.get("relative_path") == old_path:
                            meta["relative_path"] = new_path
                            changed = True
                        new_desc = n_row["description"].replace(old_path, new_path)
                        if new_desc != n_row["description"]:
                            changed = True
                        if changed:
                            affected_nodes.add(n_row["node_id"])
                            cur.execute(
                                """
                                UPDATE kg_node_contributions
                                SET description = ?, metadata_json = ?
                                WHERE node_id = ? AND doc_id = ? AND parent_id = ?
                                """,
                                (new_desc, json.dumps(meta), n_row["node_id"], doc_id, n_row["parent_id"]),
                            )

                    if affected_nodes:
                        self._rematerialize_nodes_sync(cur, affected_nodes)
                    if affected_edges:
                        self._rematerialize_edges_sync(cur, affected_edges)

                self._reload_memory_caches_sync()
                return True

            return await asyncio.to_thread(_rename)

    async def delete_document_by_path(self, relative_path: str) -> bool:
        async with self._lock:
            def _delete() -> bool:
                cur = self._conn.cursor()
                row = cur.execute(
                    "SELECT doc_id FROM documents WHERE relative_path = ?",
                    (relative_path,),
                ).fetchone()
                if not row:
                    return False
                with self._conn:
                    n_ids, e_ids = self._delete_doc_in_tx(cur, row["doc_id"])
                    self._rematerialize_nodes_sync(cur, n_ids)
                    self._rematerialize_edges_sync(cur, e_ids)
                self._reload_memory_caches_sync()
                return True

            return await asyncio.to_thread(_delete)

    async def delete_document_by_id(self, doc_id: str) -> bool:
        async with self._lock:
            def _delete() -> bool:
                cur = self._conn.cursor()
                row = cur.execute("SELECT doc_id FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
                if not row:
                    return False
                with self._conn:
                    n_ids, e_ids = self._delete_doc_in_tx(cur, doc_id)
                    self._rematerialize_nodes_sync(cur, n_ids)
                    self._rematerialize_edges_sync(cur, e_ids)
                self._reload_memory_caches_sync()
                return True

            return await asyncio.to_thread(_delete)

    # ------------------------------------------------------------------ #
    # Retrieval queries (Vector, BM25, Parent hydration, KG lookups)
    # ------------------------------------------------------------------ #
    async def search_child_vectors(
        self,
        query_vec: list[float] | np.ndarray,
        *,
        top_k: int = 20,
        min_score: float = 0.0,
    ) -> list[tuple[str, float]]:
        return self._child_index.search(query_vec, top_k=top_k, min_score=min_score)

    async def search_node_vectors(
        self,
        query_vec: list[float] | np.ndarray,
        *,
        top_k: int = 20,
        min_score: float = 0.0,
    ) -> list[tuple[str, float]]:
        return self._node_index.search(query_vec, top_k=top_k, min_score=min_score)

    async def search_edge_vectors(
        self,
        query_vec: list[float] | np.ndarray,
        *,
        top_k: int = 20,
        min_score: float = 0.0,
    ) -> list[tuple[str, float]]:
        return self._edge_index.search(query_vec, top_k=top_k, min_score=min_score)

    async def search_bm25(self, query: str, *, top_k: int = 20) -> list[tuple[str, float]]:
        fts_query = _sanitize_fts5_query(query)
        if not fts_query or top_k <= 0:
            return []
        async with self._lock:
            def _search() -> list[tuple[str, float]]:
                try:
                    rows = self._conn.execute(
                        """
                        SELECT child_id, bm25(child_chunks_fts, 2.0, 1.0) AS rank_score
                        FROM child_chunks_fts
                        WHERE child_chunks_fts MATCH ?
                        ORDER BY rank_score ASC
                        LIMIT ?
                        """,
                        (fts_query, top_k),
                    ).fetchall()
                except sqlite3.OperationalError:
                    return []
                # SQLite bm25() returns lower (more negative) values for better matches.
                return [(r["child_id"], float(-r["rank_score"])) for r in rows]

            return await asyncio.to_thread(_search)

    async def get_children_by_ids(self, child_ids: list[str]) -> dict[str, ChildChunk]:
        if not child_ids:
            return {}
        async with self._lock:
            def _fetch() -> dict[str, ChildChunk]:
                placeholders = ",".join("?" for _ in child_ids)
                rows = self._conn.execute(
                    f"""
                    SELECT child_id, parent_id, doc_id, chunk_kind, breadcrumb, search_text, token_count, metadata_json
                    FROM child_chunks
                    WHERE child_id IN ({placeholders})
                    """,
                    child_ids,
                ).fetchall()
                return {
                    r["child_id"]: ChildChunk(
                        child_id=r["child_id"],
                        parent_id=r["parent_id"],
                        doc_id=r["doc_id"],
                        chunk_kind=r["chunk_kind"],
                        breadcrumb=r["breadcrumb"],
                        search_text=r["search_text"],
                        token_count=int(r["token_count"]),
                        metadata=json.loads(r["metadata_json"]),
                    )
                    for r in rows
                }

            return await asyncio.to_thread(_fetch)

    async def get_parents_by_ids(self, parent_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not parent_ids:
            return {}
        async with self._lock:
            def _fetch() -> dict[str, dict[str, Any]]:
                placeholders = ",".join("?" for _ in parent_ids)
                rows = self._conn.execute(
                    f"""
                    SELECT p.parent_id, p.doc_id, p.order_index, p.section_path, p.content,
                           p.token_count, p.prev_parent_id, p.next_parent_id, p.metadata_json,
                           d.relative_path, d.doc_type, d.title AS doc_title
                    FROM parent_sections p
                    JOIN documents d ON d.doc_id = p.doc_id
                    WHERE p.parent_id IN ({placeholders})
                    """,
                    parent_ids,
                ).fetchall()
                return {
                    r["parent_id"]: {
                        "parent_id": r["parent_id"],
                        "doc_id": r["doc_id"],
                        "order_index": int(r["order_index"]),
                        "section_path": r["section_path"],
                        "content": r["content"],
                        "token_count": int(r["token_count"]),
                        "prev_parent_id": r["prev_parent_id"],
                        "next_parent_id": r["next_parent_id"],
                        "metadata": json.loads(r["metadata_json"]),
                        "relative_path": r["relative_path"],
                        "doc_type": r["doc_type"],
                        "doc_title": r["doc_title"],
                    }
                    for r in rows
                }

            return await asyncio.to_thread(_fetch)

    async def get_all_parents_by_doc_type(self, doc_type: str) -> list[dict[str, Any]]:
        async with self._lock:
            def _fetch() -> list[dict[str, Any]]:
                rows = self._conn.execute(
                    """
                    SELECT p.parent_id, p.doc_id, p.order_index, p.section_path, p.content,
                           p.token_count, p.metadata_json, d.relative_path, d.doc_type, d.title AS doc_title
                    FROM parent_sections p
                    JOIN documents d ON d.doc_id = p.doc_id
                    WHERE d.doc_type = ?
                    ORDER BY d.relative_path, p.order_index
                    """,
                    (doc_type,),
                ).fetchall()
                return [
                    {
                        "parent_id": r["parent_id"],
                        "doc_id": r["doc_id"],
                        "order_index": int(r["order_index"]),
                        "section_path": r["section_path"],
                        "content": r["content"],
                        "token_count": int(r["token_count"]),
                        "metadata": json.loads(r["metadata_json"]),
                        "relative_path": r["relative_path"],
                        "doc_type": r["doc_type"],
                        "doc_title": r["doc_title"],
                    }
                    for r in rows
                ]

            return await asyncio.to_thread(_fetch)

    async def get_nodes_by_type(self, node_type: str) -> list[dict[str, Any]]:
        async with self._lock:
            def _fetch() -> list[dict[str, Any]]:
                rows = self._conn.execute(
                    "SELECT node_id, canonical_name, display_name, node_type, description, parent_ids_json, metadata_json "
                    "FROM kg_nodes WHERE node_type = ?",
                    (node_type,),
                ).fetchall()
                return [
                    {
                        "node_id": r["node_id"],
                        "canonical_name": r["canonical_name"],
                        "display_name": r["display_name"],
                        "node_type": r["node_type"],
                        "description": r["description"],
                        "parent_ids": json.loads(r["parent_ids_json"]),
                        "metadata": json.loads(r["metadata_json"]),
                    }
                    for r in rows
                ]

            return await asyncio.to_thread(_fetch)

    async def get_edges_by_ids(self, edge_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not edge_ids:
            return {}
        async with self._lock:
            def _fetch() -> dict[str, dict[str, Any]]:
                placeholders = ",".join("?" for _ in edge_ids)
                rows = self._conn.execute(
                    f"""
                    SELECT edge_id, source_id, target_id, relation_type, description, keywords, weight, parent_ids_json, metadata_json
                    FROM kg_edges
                    WHERE edge_id IN ({placeholders})
                    """,
                    edge_ids,
                ).fetchall()
                return {
                    r["edge_id"]: {
                        "edge_id": r["edge_id"],
                        "source_id": r["source_id"],
                        "target_id": r["target_id"],
                        "relation_type": r["relation_type"],
                        "description": r["description"],
                        "keywords": r["keywords"],
                        "weight": float(r["weight"]),
                        "parent_ids": json.loads(r["parent_ids_json"]),
                        "metadata": json.loads(r["metadata_json"]),
                    }
                    for r in rows
                }

            return await asyncio.to_thread(_fetch)

    async def get_stats(self) -> dict[str, Any]:
        async with self._lock:
            def _fetch() -> dict[str, Any]:
                cur = self._conn.cursor()
                return {
                    "documents": cur.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
                    "parent_sections": cur.execute("SELECT COUNT(*) FROM parent_sections").fetchone()[0],
                    "child_chunks": cur.execute("SELECT COUNT(*) FROM child_chunks").fetchone()[0],
                    "kg_nodes": cur.execute("SELECT COUNT(*) FROM kg_nodes").fetchone()[0],
                    "kg_edges": cur.execute("SELECT COUNT(*) FROM kg_edges").fetchone()[0],
                    "cache_entries": (
                        cur.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]
                        + cur.execute("SELECT COUNT(*) FROM embedding_cache").fetchone()[0]
                    ),
                    "meta": dict(cur.execute("SELECT key, value FROM index_meta").fetchall()),
                }

            return await asyncio.to_thread(_fetch)

    # ------------------------------------------------------------------ #
    # Bounded LRU cache (implements CacheBackend; binary float32 for embeddings)
    # ------------------------------------------------------------------ #
    async def cache_get(self, namespace: str, key: str) -> Any | None:
        async with self._lock:
            def _get() -> Any | None:
                if namespace == "embedding":
                    row = self._conn.execute(
                        "SELECT vector FROM embedding_cache WHERE cache_key = ?",
                        (key,),
                    ).fetchone()
                    if row:
                        with self._conn:
                            self._conn.execute(
                                "UPDATE embedding_cache SET last_accessed_at = ? WHERE cache_key = ?",
                                (time.time(), key),
                            )
                        vec = _blob_to_vec(row["vector"])
                        return vec.tolist() if vec is not None else None
                    # Graceful read-fallback for any pre-existing JSON-cached embeddings.
                    legacy = self._conn.execute(
                        "SELECT payload_json FROM llm_cache WHERE namespace = 'embedding' AND cache_key = ?",
                        (key,),
                    ).fetchone()
                    if legacy:
                        return json.loads(legacy["payload_json"])
                    return None

                row = self._conn.execute(
                    "SELECT payload_json FROM llm_cache WHERE namespace = ? AND cache_key = ?",
                    (namespace, key),
                ).fetchone()
                if not row:
                    return None
                with self._conn:
                    self._conn.execute(
                        "UPDATE llm_cache SET last_accessed_at = ? WHERE namespace = ? AND cache_key = ?",
                        (time.time(), namespace, key),
                    )
                return json.loads(row["payload_json"])

            return await asyncio.to_thread(_get)

    async def cache_set(self, namespace: str, key: str, value: Any) -> None:
        async with self._lock:
            def _set() -> None:
                now = time.time()
                with self._conn:
                    if namespace == "embedding":
                        blob = _vec_to_blob(value)
                        if blob is None:
                            return
                        self._conn.execute(
                            """
                            INSERT INTO embedding_cache(cache_key, vector, last_accessed_at)
                            VALUES (?, ?, ?)
                            ON CONFLICT(cache_key) DO UPDATE SET
                                vector=excluded.vector,
                                last_accessed_at=excluded.last_accessed_at
                            """,
                            (key, blob, now),
                        )
                        count = self._conn.execute("SELECT COUNT(*) FROM embedding_cache").fetchone()[0]
                        if count > self.max_cache_entries:
                            overflow = count - self.max_cache_entries
                            self._conn.execute(
                                """
                                DELETE FROM embedding_cache
                                WHERE rowid IN (
                                    SELECT rowid FROM embedding_cache
                                    ORDER BY last_accessed_at ASC
                                    LIMIT ?
                                )
                                """,
                                (overflow,),
                            )
                        return

                    payload = json.dumps(value)
                    self._conn.execute(
                        """
                        INSERT INTO llm_cache(namespace, cache_key, payload_json, last_accessed_at)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(namespace, cache_key) DO UPDATE SET
                            payload_json=excluded.payload_json,
                            last_accessed_at=excluded.last_accessed_at
                        """,
                        (namespace, key, payload, now),
                    )
                    count = self._conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]
                    if count > self.max_cache_entries:
                        overflow = count - self.max_cache_entries
                        self._conn.execute(
                            """
                            DELETE FROM llm_cache
                            WHERE rowid IN (
                                SELECT rowid FROM llm_cache
                                ORDER BY last_accessed_at ASC
                                LIMIT ?
                            )
                            """,
                            (overflow,),
                        )

            await asyncio.to_thread(_set)

    async def clear_cache(self) -> None:
        async with self._lock:
            def _clear() -> None:
                with self._conn:
                    self._conn.execute("DELETE FROM llm_cache")
                    self._conn.execute("DELETE FROM embedding_cache")
            await asyncio.to_thread(_clear)

    async def wipe_index(self, *, keep_cache: bool = False) -> None:
        """Reset indexed documents/chunks/KG cleanly inside a transaction."""
        async with self._lock:
            def _wipe() -> None:
                with self._conn:
                    self._conn.execute("DELETE FROM child_chunks_fts")
                    self._conn.execute("DELETE FROM documents")
                    self._conn.execute("DELETE FROM kg_nodes")
                    self._conn.execute("DELETE FROM kg_edges")
                    self._conn.execute(
                        "DELETE FROM index_meta WHERE key IN ('embedding_model_id', 'embedding_dimensions')"
                    )
                    if not keep_cache:
                        self._conn.execute("DELETE FROM llm_cache")
                        self._conn.execute("DELETE FROM embedding_cache")
                self._reload_memory_caches_sync()

            await asyncio.to_thread(_wipe)

    # ------------------------------------------------------------------ #
    # Atomic single-file SQLite snapshot (for S3 / backup / read-only replicas)
    # ------------------------------------------------------------------ #
    async def snapshot(self, output_path: Path | str, *, include_cache: bool = False) -> Path:
        """
        Export a self-contained, WAL-compacted SQLite snapshot via `VACUUM INTO`.
        When include_cache=False (default), strips llm_cache & embedding_cache for compact production snapshots.
        """
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        async with self._lock:
            def _snap() -> Path:
                fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), suffix=".db.tmp")
                os.close(fd)
                os.unlink(tmp_name)  # VACUUM INTO requires the destination file not to exist yet.
                try:
                    escaped = tmp_name.replace("'", "''")
                    self._conn.execute(f"VACUUM INTO '{escaped}'")
                    if not include_cache:
                        snap_conn = sqlite3.connect(tmp_name)
                        try:
                            with snap_conn:
                                snap_conn.execute("DELETE FROM llm_cache")
                                snap_conn.execute("DELETE FROM embedding_cache")
                            snap_conn.execute("VACUUM")
                        finally:
                            snap_conn.close()
                    os.replace(tmp_name, target)
                except Exception:
                    if os.path.exists(tmp_name):
                        os.unlink(tmp_name)
                    raise
                return target

            return await asyncio.to_thread(_snap)

    # ------------------------------------------------------------------ #
    # Atomic GraphML export (for visualization tools like Gephi/ipysigma)
    # ------------------------------------------------------------------ #
    async def export_graphml(self, output_path: Path | str) -> Path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        async with self._lock:
            def _export() -> Path:
                export_g = nx.DiGraph()
                for nid, attrs in self.graph.nodes(data=True):
                    export_g.add_node(
                        nid,
                        canonical_name=str(attrs.get("canonical_name", "")),
                        display_name=str(attrs.get("display_name", "")),
                        node_type=str(attrs.get("node_type", "")),
                        description=str(attrs.get("description", "")),
                    )
                for src, tgt, attrs in self.graph.edges(data=True):
                    export_g.add_edge(
                        src,
                        tgt,
                        relation_type=str(attrs.get("relation_type", "")),
                        description=str(attrs.get("description", "")),
                        keywords=str(attrs.get("keywords", "")),
                        weight=float(attrs.get("weight", 1.0)),
                    )
                fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), suffix=".graphml.tmp")
                os.close(fd)
                try:
                    nx.write_graphml(export_g, tmp_name)
                    os.replace(tmp_name, target)
                except Exception:
                    if os.path.exists(tmp_name):
                        os.unlink(tmp_name)
                    raise
                return target

            return await asyncio.to_thread(_export)

    async def aclose(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._conn.close)
