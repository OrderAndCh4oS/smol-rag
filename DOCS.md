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
│   └── sqlite_store.py   # Unified WAL SQLite + FTS5 BM25 + float32 NumPy vectors + NetworkX DiGraph + binary/LRU caches + snapshots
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

`Settings.load()` resolves settings in four layers (later layers override earlier ones):

1. `.env` file (`load_dotenv(..., override=False)`)
2. Optional TOML file (`smol_rag.toml` via `--config`, `Settings.load("smol_rag.toml")`, or `SMOL_RAG_CONFIG`)
3. `SMOL_RAG_*` environment variables (plus legacy `COMPLETION_MODEL`, `EMBEDDING_MODEL`, and `LOG_LEVEL`)
4. Programmatic `overrides` dict passed to `Settings.load(overrides=...)`

See [smol_rag.example.toml](smol_rag.example.toml) and [.env.example](.env.example).

### Environment Variables

| Variable | Description | Default |
|---|---|---|
| `OPENAI_API_KEY` | API key for `openai_compat` | — |
| `ANTHROPIC_API_KEY` | API key for `anthropic` | — |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | API key for `google` | — |
| `OPENAI_BASE_URL` | Custom OpenAI-compatible base URL (Ollama, vLLM, OpenRouter, etc.) | — |
| `SMOL_RAG_CONFIG` | TOML config path auto-loaded by `smol-rag serve` / `uvicorn` | — |
| `SMOL_RAG_LLM_PROVIDER` | Default provider for LLM roles (`openai_compat` \| `anthropic` \| `google`) | `openai_compat` |
| `SMOL_RAG_FAST_MODEL` | Model for `llm_fast` (routing, keywords, selective KG extraction, eval judge) | `gpt-5-nano` |
| `SMOL_RAG_SYNTHESIS_MODEL` | Model for `llm_synthesis` (default grounded answer generation) | `gpt-5-mini` |
| `SMOL_RAG_COMPLEX_MODEL` | Optional escalation model for complex multi-hop queries | *(unset)* |
| `SMOL_RAG_EMBEDDING_PROVIDER` | Embedding provider (`openai_compat` \| `google`) | `openai_compat` |
| `SMOL_RAG_EMBEDDING_MODEL` | Embedding model name | `text-embedding-3-small` |
| `SMOL_RAG_EMBEDDING_DIMENSIONS` | Optional custom embedding output dimensions | *(auto)* |
| `SMOL_RAG_RERANK_PROVIDER` | Reranker (`none` \| `llm` \| `http`) | `none` |
| `SMOL_RAG_RERANK_MODEL` | Model name for `http` reranker | — |
| `SMOL_RAG_RERANK_BASE_URL` | Endpoint URL for `http` reranker (Voyage/Cohere/Jina/TEI) | — |
| `SMOL_RAG_DOCS_DIR` | Directory scanned by `ingest` / `rebuild` | `examples/docs` |
| `SMOL_RAG_DB_PATH` | SQLite database file path | `data/smol_rag.db` |
| `SMOL_RAG_KG_EXTRACTION_MODE` | `deterministic` \| `hybrid` \| `full_llm` | `hybrid` |
| `SMOL_RAG_LANGUAGE` | Target answer language | `en` |
| `SMOL_RAG_LOG_LEVEL` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) | `INFO` |

> **Provider-specific parameters:** Pass provider-specific options under `[llm_fast.extra_params]` or `[llm_synthesis.extra_params]` in TOML (for example `reasoning_effort = "minimal"` for OpenAI `gpt-5-*` models). SmolRAG automatically applies `reasoning_effort` defaults only to OpenAI reasoning models (`gpt-5*`, `o1*`, `o3*`, `o4*`) and never leaks them into Anthropic, Google, or local `openai_compat` models.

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

## CLI Reference

Every subcommand supports `--config path/to/smol_rag.toml` before the subcommand name:

```bash
smol-rag ingest [--docs-dir PATH]
smol-rag rebuild [--docs-dir PATH] [--keep-cache]
smol-rag query "QUESTION" [--mode auto|vector|openapi|local_kg|global_kg|hybrid_kg|mix] [--no-cache] [--json]
smol-rag stats
smol-rag export-graph OUTPUT.graphml
smol-rag snapshot OUTPUT.db [--include-cache]
smol-rag serve [--host 0.0.0.0] [--port 8000] [--reload]
smol-rag eval [--dataset PATH] [--modes vector,hybrid_kg,mix] [--limit N] [--votes N] [--output REPORT.json]
```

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
# or: SMOL_RAG_CONFIG=smol_rag.toml uvicorn smol_rag.api.main:app --host 0.0.0.0 --port 8000
```

| Endpoint | Method | Description |
|---|---|---|
| `/health` | `GET` | Health status and SQLite index statistics |
| `/documents` | `GET` | List all indexed documents with relative paths, types, and timestamps |
| `/ingest` | `POST` | Trigger incremental synchronization of `docs_dir` |
| `/query` | `POST` | Query with `text`, `query_type`, `include_sources`, `use_cache` |

### Example `/query` Request & Response

```json
POST /query
{
  "text": "What fields are required in POST /v2/invoices and what does HTTP 429 return?",
  "query_type": "openapi",
  "include_sources": true
}
```

```json
{
  "result": "POST /v2/invoices requires customer_id, currency, and line_items...",
  "mode_used": "openapi",
  "citations": [
    {
      "source_path": "billing-openapi.yaml",
      "section_path": "Acme Billing API > Operation > POST /v2/invoices",
      "doc_type": "openapi",
      "score": 0.91
    }
  ],
  "hydrated_operations": ["POST /v2/invoices"],
  "usage": {
    "input_tokens": 1820,
    "output_tokens": 215
  },
  "latency_ms": 1420.5,
  "cached": false
}
```

- Validation errors (empty query, >8,000 characters, invalid `query_type`) return **HTTP 400**.
- Unhandled internal errors are logged server-side and return a generic **HTTP 500** (`{"detail": "Internal server error"}`).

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
  --limit 18 \
  --output eval_report.json
```
