# Providers and Configuration

SmolRAG v2 decouples every model role behind small `Protocol` interfaces (`ChatProvider`, `EmbeddingProvider`, `RerankProvider`) so you can mix providers freely without changing application code.

## Configuration Precedence

`Settings.load()` resolves configuration in four deterministic layers (later layers override earlier ones):

1. **`.env` file** (`load_dotenv(..., override=False)`) — loads API keys and environment defaults before any model configuration is read.
2. **Optional TOML config** (`smol_rag.toml` passed via `--config`, `Settings.load("smol_rag.toml")`, or `SMOL_RAG_CONFIG` for FastAPI).
3. **`SMOL_RAG_*` environment variables** (plus legacy `COMPLETION_MODEL`, `EMBEDDING_MODEL`, and `LOG_LEVEL` aliases).
4. **Explicit `overrides` dict** passed programmatically to `Settings.load(overrides=...)`.

## Model Roles

| Role | Config Key | Purpose |
|---|---|---|
| Fast LLM | `llm_fast` | Query routing, keyword extraction, selective KG extraction, optional contextual summaries, LLM judge |
| Synthesis LLM | `llm_synthesis` | Default grounded answer generation with inline citations |
| Complex LLM | `llm_complex` | Optional escalation model when `auto` detects multi-hop or cross-spec queries |
| Embeddings | `embedding` | Asymmetric query/document embeddings for chunks, entities, and semantic edges |
| Reranker | `reranker` | Optional second-stage reranking (`none`, `llm`, or `http`) |

## Built-In Providers

### `openai_compat` (OpenAI, Ollama, vLLM, OpenRouter, DeepSeek)

Uses `AsyncOpenAI` with automatic support for custom `base_url`, retry with exponential backoff, and reasoning-model payload rules (`gpt-5*`, `o1*`, `o3*`, `o4*` automatically use `max_completion_tokens`, omit unsupported `temperature`, and preserve `reasoning_effort` defaults without leaking them into non-OpenAI providers).

```toml
# Example: Local Ollama chat + embeddings
[llm_fast]
provider = "openai_compat"
model = "qwen2.5:7b"
base_url = "http://localhost:11434/v1"
api_key = "ollama"

[llm_synthesis]
provider = "openai_compat"
model = "qwen2.5:14b"
base_url = "http://localhost:11434/v1"
api_key = "ollama"

[embedding]
provider = "openai_compat"
model = "nomic-embed-text"
base_url = "http://localhost:11434/v1"
api_key = "ollama"
```

### `anthropic` (Claude Messages API)

Uses `httpx.AsyncClient` directly against the Messages API (`anthropic-version: 2023-06-01`), supporting ephemeral prompt caching on system prompts (`cache_control`) and deterministic tool-call structured outputs with automatic JSON repair fallback.

```toml
[llm_synthesis]
provider = "anthropic"
model = "claude-haiku-4-5"

[llm_complex]
provider = "anthropic"
model = "claude-sonnet-4-5"
```

### `google` (Gemini + Asymmetric Embeddings)

Calls the Gemini REST API with `x-goog-api-key`, structured JSON schema responses, and native asymmetric embedding task types (`RETRIEVAL_QUERY` for queries vs `RETRIEVAL_DOCUMENT` for indexed chunks).

```toml
[llm_fast]
provider = "google"
model = "gemini-2.5-flash-lite"

[embedding]
provider = "google"
model = "gemini-embedding-001"
dimensions = 768
```

### Rerankers (`none`, `llm`, `http`)

- `provider = "none"` — fast RRF ranking only (zero extra network calls).
- `provider = "llm"` — model-agnostic batch scoring using `llm_fast`.
- `provider = "http"` — calls standard `/rerank` endpoints compatible with Voyage AI, Cohere, Jina, and HuggingFace TEI:

```toml
[reranker]
provider = "http"
model = "rerank-2.5-lite"
base_url = "https://api.voyageai.com/v1/rerank"
api_key_env = "VOYAGE_API_KEY"
```

## Programmatic Multi-Provider Setup

```python
import asyncio
from smol_rag import Settings, SmolRag

async def run_hybrid_providers() -> None:
    settings = Settings.load(
        config_path="smol_rag.example.toml",
        overrides={
            "ingestion": {"kg_extraction_mode": "hybrid", "concurrency": 4},
            "retrieval": {"final_parent_top_k": 6, "max_context_tokens": 6000},
        },
    )
    async with SmolRag(settings) as rag:
        stats = await rag.ingest()
        print(f"Added={stats.added}, Updated={stats.updated}, Skipped={stats.skipped}")

if __name__ == "__main__":
    asyncio.run(run_hybrid_providers())
```

## Environment Variable Reference

| Variable | Effect |
|---|---|
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | Provider credentials |
| `OPENAI_BASE_URL` | Default base URL for `openai_compat` roles |
| `SMOL_RAG_CONFIG` | TOML config path loaded automatically by `smol-rag serve` / FastAPI |
| `SMOL_RAG_LLM_PROVIDER` | Default provider for `llm_fast`, `llm_synthesis`, and `llm_complex` |
| `SMOL_RAG_FAST_MODEL`, `SMOL_RAG_SYNTHESIS_MODEL`, `SMOL_RAG_COMPLEX_MODEL` | Model overrides per LLM role |
| `SMOL_RAG_EMBEDDING_PROVIDER`, `SMOL_RAG_EMBEDDING_MODEL`, `SMOL_RAG_EMBEDDING_DIMENSIONS` | Embedding provider, model, and optional truncation dimensions |
| `SMOL_RAG_RERANK_PROVIDER`, `SMOL_RAG_RERANK_MODEL`, `SMOL_RAG_RERANK_BASE_URL` | Reranker configuration |
| `SMOL_RAG_DOCS_DIR`, `SMOL_RAG_DB_PATH` | Source directory and SQLite database file path |
| `SMOL_RAG_KG_EXTRACTION_MODE` | `deterministic`, `hybrid` (default), or `full_llm` |
| `SMOL_RAG_LANGUAGE`, `SMOL_RAG_LOG_LEVEL` | Response language (`en`) and log level (`INFO`) |
