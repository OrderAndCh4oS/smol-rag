# SmolRAG v2 Architecture Overview

SmolRAG v2 is a lightweight, model-agnostic Hybrid + Knowledge Graph Retrieval-Augmented Generation (RAG) engine built for **technical Markdown documentation with long code blocks** and **OpenAPI specifications** where surrounding context and linked schemas matter.

Everything persists inside a **single embedded SQLite database** (WAL mode + FTS5 BM25 + `float32` NumPy vectors + materialized Knowledge Graph + bounded LRU caches), paired with an in-memory NetworkX directed graph for Personalized PageRank traversal. No external vector store or graph database is required.

## Core Design Principles

- **Model-Agnostic Providers:** Route different roles (`llm_fast`, `llm_synthesis`, `llm_complex`, `embedding`, `reranker`) across OpenAI-compatible APIs (OpenAI, Ollama, vLLM, OpenRouter, DeepSeek), Anthropic Claude, and Google Gemini via thin Python `Protocol` interfaces.
- **Context-Preserving Chunking:** Parse Markdown via a CommonMark AST (`markdown-it-py`) and split oversized code fences structurally (`cAST` style) so explanatory prose stays bound to its code blocks and imports/class headers carry forward across code chunks.
- **Zero-LLM OpenAPI Graph Construction:** Parse OpenAPI 3.0/3.1 and Swagger 2.0 specs deterministically into typed graph nodes (`Spec`, `Tag`, `SecurityScheme`, `Operation`, `Schema`) with cycle-safe `$ref` edges and automatic Markdown↔OpenAPI cross-links.
- **Dual-Node Graph + Hybrid Retrieval:** Combine dense vector search, SQLite FTS5 BM25, Reciprocal Rank Fusion (RRF), HippoRAG 2 Dual-Node Personalized PageRank (PPR), PathRAG path pruning, and deterministic OpenAPI `$ref` hydration.
- **ACID Embedded Storage & Incremental Sync:** Track documents by portable relative paths and content hashes, supporting exact incremental adds, updates, in-place renames, and deletions with contribution-based KG rematerialization.

## Package Layout

```text
src/smol_rag/
├── config.py              # .env + TOML + SMOL_RAG_* role-based Settings
├── models.py              # Pydantic models (Documents, Sections, Chunks, Citations, QueryResult)
├── tokens.py              # Model-agnostic token counting (disallowed_special=())
├── logging.py             # Leak-free structured logger
├── prompts.py             # Grounded synthesis, keyword extraction, and routing prompts
├── rag.py                 # High-level SmolRag async context manager facade
├── cli.py                 # `smol-rag` CLI entrypoint
├── providers/             # openai_compat, anthropic, google, rerank, cache
├── storage/
│   └── sqlite_store.py    # WAL SQLite + FTS5 + float32 vectors + NetworkX DiGraph + snapshots
├── ingestion/             # code_split, markdown, openapi, crosslink, extractor, pipeline
├── retrieval/             # fusion, graph_search, router, context, engine
├── api/main.py            # FastAPI app (/health, /documents, /ingest, /query)
└── eval/                  # Structured-output dataset generator & benchmark runner
```

## End-to-End Data Flow

### Ingestion Flow

1. **Change Detection:** `IngestionPipeline.sync_directory()` scans `docs_dir` (`.md`, `.markdown`, `.yaml`, `.yml`, `.json`) and compares SHA-256 content hashes against SQLite to determine added, modified, unchanged, and deleted documents.
2. **Format-Aware Parsing:**
   - **Markdown:** CommonMark AST builds unbroken **Parent Sections** (`parent_max_tokens`, default `1600`) and contextualized **Child Chunks** (`child_max_tokens`, default `350`) with `cAST` code splitting, plus deterministic structural KG nodes (sections, code symbols, markdown links).
   - **OpenAPI:** `load_openapi_dict()` validates OpenAPI 3.0/3.1 or Swagger 2.0 (including content-sniffing for extensionless paths), building Operation and Schema parent cards plus the full typed OpenAPI KG at zero LLM cost.
3. **Selective LLM Extraction (`hybrid` mode):** Substantive prose parent sections undergo Structured-Output LLM entity/relationship extraction via `llm_fast`, with canonical entity resolution. OpenAPI specs skip LLM extraction completely.
4. **Embedding & Persistence:** Child chunks, KG entities, and semantic KG relationships (skipping structural-only edges like `HAS_SECTION` and `MENTIONS_ENTITY`) are embedded in batches and committed transactionally inside SQLite alongside FTS5 rows and contribution records.
5. **Cross-Linking:** After documents commit, `crosslink_markdown_and_openapi()` deterministically links Markdown sections mentioning `operationId`, `METHOD /path`, or schema names directly to their OpenAPI nodes (`DOCUMENTS_OPERATION`, `MENTIONS_SCHEMA`).

### Query Flow

1. **Adaptive Routing (`auto`):** `QueryRouter` inspects API patterns, schema references, and multi-hop structure to select `vector`, `openapi`, `hybrid_kg`, or `mix` (and optional escalation to `llm_complex`).
2. **Parallel Evidence Gathering:** Runs dense vector search, FTS5 BM25, RRF fusion, optional reranking, Dual-Node PPR + PathRAG pruning, and Tier-2 OpenAPI `$ref` / auth / linked-guide hydration according to the selected mode.
3. **Parent Hydration & Budgeted Synthesis:** Maps child hits back to complete Parent Sections, packs sections + KG paths + OpenAPI schemas inside `max_context_tokens`, and generates a grounded answer with inline `[source_path § section_path]` citations.
