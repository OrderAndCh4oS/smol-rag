# SmolRAG v2 Documentation

## Architecture Overview

SmolRAG v2 separates ingestion, storage, provider orchestration, and retrieval into clean, independently testable modules under `src/smol_rag/`:

```text
src/smol_rag/
├── config.py             # .env + TOML + env-var role-based Settings
├── models.py             # Pydantic models (Documents, Sections, Chunks, Citations, QueryResult)
├── tokens.py             # Model-agnostic token estimator (disallowed_special=())
├── logging.py            # Leak-free structured logging
├── prompts.py            # Grounded RAG, keyword, and routing prompts
├── rag.py                # Thin SmolRag facade (async context manager)
├── providers/
│   ├── base.py           # ChatProvider, EmbeddingProvider, RerankProvider Protocols + JSON repair
│   ├── openai_compat.py  # AsyncOpenAI (OpenAI, Ollama, vLLM, OpenRouter, DeepSeek)
│   ├── anthropic.py      # Async Claude Messages API + prompt caching + tool structured outputs
│   ├── google.py         # Async Gemini generateContent + asymmetric RETRIEVAL_QUERY/DOCUMENT embeddings
│   ├── rerank.py         # NoOpReranker, LlmReranker, HttpReranker (Voyage/Cohere/Jina/TEI)
│   └── cache.py          # Provider+model+input_type+schema scoped cache wrappers
├── storage/
│   └── sqlite_store.py   # Unified WAL SQLite + FTS5 BM25 + float32 NumPy vectors + NetworkX DiGraph + LRU cache
├── ingestion/
│   ├── code_split.py     # cAST-style structural code splitter (Tree-sitter / Python AST / JSON-YAML / fallback)
│   ├── markdown.py       # Markdown AST + Parent-Child + code symbol & link graph
│   ├── openapi.py        # Deterministic OpenAPI 3.0/3.1 & Swagger 2.0 -> Typed KG + Operation Cards
│   ├── crosslink.py      # Deterministic Markdown <-> OpenAPI cross-linking
│   ├── extractor.py      # Optional Structured-Output LLM KG extractor + canonical entity resolution
│   └── pipeline.py       # Async 3-way incremental sync (add / update / delete)
├── retrieval/
│   ├── fusion.py         # Reciprocal Rank Fusion (RRF) & normalized score blending
│   ├── graph_search.py   # HippoRAG 2 Dual-Node PPR, PathRAG path pruning, OpenAPI $ref hydration
│   ├── router.py         # Adaptive query router
│   ├── context.py        # Token-budgeted context assembly
│   └── engine.py         # Hybrid + KG + OpenAPI retrieval engine returning Citations
├── api/main.py           # FastAPI app with lifespan, /health, /documents, /ingest, /query
├── eval/                 # Structured-output dataset generator & multi-mode benchmark runner
└── cli.py                # `smol-rag` CLI
```

---

## Configuration

SmolRAG loads `.env` first, then an optional `smol_rag.toml`, then `SMOL_RAG_*` environment overrides (plus legacy `COMPLETION_MODEL` / `EMBEDDING_MODEL` for convenience).

See [smol_rag.example.toml](smol_rag.example.toml) and [.env.example](.env.example).

### Extraction Modes (`ingestion.kg_extraction_mode`)
- **`deterministic`**: Zero LLM calls during indexing. Builds the complete Markdown section/symbol/link graph, full OpenAPI typed graph, and Markdown↔OpenAPI cross-links in milliseconds.
- **`hybrid`** *(default)*: Deterministic graphs for Markdown structure and OpenAPI specs + selective Structured-Output LLM entity/relationship extraction on substantial prose sections (never wastes LLM tokens on OpenAPI YAML/JSON).
- **`full_llm`**: Runs LLM extraction on all non-OpenAPI parent sections.

---

## Query Modes

| Mode | Retrieval Strategy | Best For |
|---|---|---|
| `auto` | Adaptive router picks the optimal mode and optional escalation model | General production default |
| `vector` *(alias: `standard`)* | Hybrid Dense + SQLite FTS5 BM25 → RRF → Reranker → Parent Hydration (+ auto OpenAPI hydration if matched) | Fast localized docs & code lookups |
| `openapi` | Tier-1 Operation/Schema discovery → Tier-2 deterministic `$ref`, `securitySchemes`, `servers`, and linked Markdown guide hydration | REST API endpoints, payloads, status codes, auth |
| `local_kg` | Multi-keyword entity search → Dual-Node PPR → PathRAG path pruning + Parent Hydration | Specific entities, symbols, and local relationships |
| `global_kg` | Multi-keyword edge search → blended vector+weight ranking + Parent Hydration | Architecture overviews & broad cross-doc themes |
| `hybrid_kg` | Parallel `local_kg` + `global_kg` with full deduplication | Questions combining concrete entities and broader concepts |
| `mix` | Parallel Hybrid Vector+BM25 + `hybrid_kg` + OpenAPI Hydration | Complex multi-hop questions spanning specs, code, and prose |

---

## Programmatic Sync & Snapshot Hooks

For external orchestrators (CI pipelines, webhook workers, object-storage publishers) embedding SmolRAG as a library, `SmolRag` exposes low-level primitives alongside directory sync:

- `await rag.ingest_text(content, logical_path="repo/spec", doc_type="openapi" | "markdown" | "auto")` — ingest raw content under any logical path (including extensionless paths; `doc_type="auto"` sniffs OpenAPI/Swagger content automatically).
- `await rag.rename_document(old_path, new_path)` — move an indexed document's path in place without re-running embeddings or KG extraction.
- `await rag.delete_document(source_path)` — remove a document and recompute any shared KG entities/edges from remaining contributions.
- `await rag.snapshot(output_path, include_cache=False)` (or `smol-rag snapshot OUTPUT.db [--include-cache]`) — write a clean, compacted, single-file SQLite snapshot via `VACUUM INTO` safe to upload or distribute while the live WAL database serves reads.

---

## REST API Reference

Start the server:
```bash
smol-rag serve --host 0.0.0.0 --port 8000
# or: uvicorn smol_rag.api.main:app --host 0.0.0.0 --port 8000
```

| Endpoint | Method | Description |
|---|---|---|
| `/health` | `GET` | Health status and SQLite index statistics |
| `/documents` | `GET` | List all indexed documents with relative paths & types |
| `/ingest` | `POST` | Trigger incremental synchronization of `docs_dir` |
| `/query` | `POST` | Query with `text`, `query_type`, `include_sources`, `use_cache` |

---

## Docker

```bash
docker build -t smol-rag:v2 .
docker run -p 8000:8000 --env-file .env -v $(pwd)/data:/app/data smol-rag:v2
```

---

## Evaluation

Compare retrieval modes side-by-side on accuracy, latency, and token consumption:

```bash
smol-rag eval \
  --dataset examples/eval/evaluation_data_set.json \
  --modes vector,hybrid_kg,mix,auto \
  --limit 25 \
  --output eval_report.json
```
