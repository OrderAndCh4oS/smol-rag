# SmolRAG v2

**SmolRAG** is a lightweight, **model-agnostic** Hybrid + Knowledge Graph RAG system engineered specifically for **technical Markdown documentation with long code blocks** and **OpenAPI specifications** where surrounding context is critical.

No external vector database, graph database, or heavy framework required — everything persists inside a **single embedded SQLite database** (WAL mode + FTS5 BM25 + `float32` NumPy vectors + materialized KG + binary `float32` embedding cache + bounded LRU LLM cache) with an in-memory NetworkX graph for fast Personalized PageRank traversal.

---

## What's New in v2

- **Model-Agnostic by Design:** Mix and match providers per role (`llm_fast`, `llm_synthesis`, `llm_complex`, `embedding`, `reranker`) via `smol_rag.toml` or `.env`:
  - **`openai_compat`** (built-in): OpenAI (`gpt-5-nano`, `gpt-5-mini`), Ollama, vLLM, LM Studio, OpenRouter, DeepSeek
  - **`anthropic`** (built-in): Claude (`claude-haiku-4-5`, `claude-sonnet-4-5`) with prompt caching & tool-based structured outputs
  - **`google`** (built-in): Gemini Flash / Flash-Lite / Pro & Gemini Embeddings with native `RETRIEVAL_QUERY` / `RETRIEVAL_DOCUMENT` task types
  - **Rerankers:** `none`, model-agnostic `llm` reranker, or `http` (Voyage, Cohere, Jina, TEI compatible)
- **Markdown AST + `cAST` Code Chunking + Parent–Child Retrieval:**
  - Parses Markdown via CommonMark AST (`markdown-it-py`) preserving full heading breadcrumbs (`Doc > H1 > H2 > H3`) and keeping explanatory prose bound to its code blocks.
  - Splits oversized code blocks structurally (Tree-sitter when `[ast]` extra is installed, Python `ast` / JSON-YAML key boundaries / declaration fallback built-in) while **carrying forward imports and enclosing class/function signatures**.
  - Indexes contextualized Child chunks in **both Dense Vectors and SQLite FTS5 BM25**, then hydrates complete unbroken **Parent sections** for synthesis.
- **Deterministic OpenAPI 3.0 / 3.1 & Swagger 2.0 → Typed Knowledge Graph:**
  - Parses specs directly into typed `Spec`, `Tag`, `SecurityScheme`, `Operation`, and `Schema` nodes with cycle-safe `$ref` edges and inherited `servers`/`security` — at **zero LLM indexing cost**.
  - At query time, deterministically traverses `Operation → Auth / Request / Response → Transitive $ref Schemas` and pulls in **cross-linked Markdown guides/code examples** automatically.
- **HippoRAG 2 Dual-Node PPR + PathRAG Pruning + Adaptive Routing:**
  - Stores both sections and entities/operations in one graph, blends semantic similarity with Personalized PageRank, prunes noisy neighborhoods into crisp paths, and routes simple lookups straight to fast hybrid search (`vector`) while reserving KG/hydration for complex queries.
- **Single ACID SQLite Store, Incremental Sync & Snapshots:**
  - Tracks portable relative paths; automatically handles file **adds, updates, in-place renames, and deletions** with exact contribution-based KG rematerialization (no stale descriptions, no weight drift, no orphaned nodes).
  - Fingerprints `(embedding_model_id, dimensions)` so switching embedding models fails fast instead of silently returning garbage.
  - Emits clean, compacted single-file SQLite snapshots via `VACUUM INTO` (`smol-rag snapshot`).

---

## Quickstart

### 1. Install

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Optional: multi-language Tree-sitter cAST splitting
# pip install -e ".[ast,dev]"
```

### 2. Configure

Copy `.env.example` to `.env` (or copy `smol_rag.example.toml` to `smol_rag.toml` for multi-provider role routing):

```bash
cp .env.example .env
# Edit .env and add OPENAI_API_KEY (or configure ANTHROPIC_API_KEY / GEMINI_API_KEY / Ollama)
```

### 3. Ingest & Query via CLI

The repository ships a sample corpus in `examples/docs/` (SmolRAG v2 technical guides plus a cross-linked OpenAPI 3.1 spec and Python integration guide):

```bash
# Incrementally ingest Markdown & OpenAPI docs from examples/docs/
smol-rag ingest

# Wipe & rebuild from scratch (reusing cached LLM/embedding responses)
smol-rag rebuild --keep-cache

# Ask a question (adaptive routing + inline citations)
smol-rag query "How do I call POST /v2/invoices safely with 429 retries?"

# Force a specific mode: auto | vector | openapi | local_kg | global_kg | hybrid_kg | mix
smol-rag query "What fields are in CreateInvoiceRequest?" --mode openapi

# Inspect index stats, export GraphML, or create an atomic SQLite snapshot
smol-rag stats
smol-rag export-graph data/kg.graphml
smol-rag snapshot data/smol_rag_snapshot.db

# Run the FastAPI server
smol-rag serve --port 8000
```

### 4. Python SDK

```python
import asyncio
from smol_rag import Settings, SmolRag

async def main() -> None:
    # Loads .env + SMOL_RAG_* overrides (or pass Settings.load("smol_rag.toml"))
    settings = Settings.load()
    async with SmolRag(settings) as rag:
        stats = await rag.ingest()
        print("Ingested:", stats)

        result = await rag.query(
            "How do I authenticate and handle RateLimitError on POST /v2/invoices?",
            mode="auto",
        )
        print(result.answer)
        for cite in result.citations:
            print(f"- {cite.source_path} § {cite.section_path} ({cite.score:.3f})")

asyncio.run(main())
```

---

## Documentation & Tests

- Detailed architecture, configuration, CLI/SDK/API reference, and evaluation guide: [DOCS.md](DOCS.md)
- Example v2 Markdown + OpenAPI corpus: [examples/docs/](examples/docs/)
- Example HTTP requests: [requests.http](requests.http)
- Run tests & linter:

```bash
pytest
ruff check src tests
```
