# Python SDK, CLI, and REST API

SmolRAG v2 ships three clean interfaces over the same underlying `SmolRag` engine: an async Python SDK, the `smol-rag` CLI, and a FastAPI REST server.

## CLI Reference (`smol-rag`)

All commands accept `--config path/to/smol_rag.toml` before the subcommand.

```bash
# Incrementally ingest/sync Markdown & OpenAPI docs from docs_dir
smol-rag ingest
smol-rag ingest --docs-dir path/to/docs

# Wipe the index and rebuild from scratch (optionally reusing cached LLM/embedding calls)
smol-rag rebuild --keep-cache

# Query the corpus (auto | vector | openapi | local_kg | global_kg | hybrid_kg | mix)
smol-rag query "How do I call POST /v2/invoices with Idempotency-Key?"
smol-rag query "What fields are in CreateInvoiceRequest?" --mode openapi --json
smol-rag query "Summarize SmolRAG storage" --mode hybrid_kg --no-cache

# Inspect counts and embedding fingerprint
smol-rag stats

# Export GraphML or a compacted single-file SQLite snapshot
smol-rag export-graph data/kg.graphml
smol-rag snapshot dist/smol_rag_snapshot.db

# Run the FastAPI server
smol-rag serve --host 0.0.0.0 --port 8000

# Benchmark query modes against an evaluation dataset
smol-rag eval --dataset examples/eval/evaluation_data_set.json --modes vector,hybrid_kg,mix,auto --limit 24
```

## Python SDK

Use `SmolRag` as an async context manager so HTTP provider pools and SQLite connections close cleanly on exit:

```python
import asyncio
from smol_rag import Settings, SmolRag


async def main() -> None:
    # Loads .env + SMOL_RAG_* overrides (pass "smol_rag.toml" for multi-provider TOML)
    settings = Settings.load()

    async with SmolRag(settings) as rag:
        stats = await rag.ingest()
        print(f"Sync complete: +{stats.added} ~{stats.updated} ={stats.skipped} -{stats.deleted}")

        result = await rag.query(
            "How do I authenticate and handle RateLimitError on POST /v2/invoices?",
            mode="auto",
        )
        print(result.answer)
        print(f"Mode used: {result.mode_used} ({result.latency_ms:.0f} ms)")
        for cite in result.citations:
            print(f"- {cite.source_path} § {cite.section_path} ({cite.score:.3f})")


if __name__ == "__main__":
    asyncio.run(main())
```

## REST API (FastAPI)

Start the API server via `smol-rag serve` or `uvicorn smol_rag.api.main:app --host 0.0.0.0 --port 8000`. Importing `smol_rag.api.main` has zero import-time side effects—the SQLite store and provider clients initialize cleanly inside the FastAPI `lifespan` hook (reading `SMOL_RAG_CONFIG` if set).

### Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | `GET` | Health status (`{"status": "ok", "stats": ...}`) |
| `/documents` | `GET` | List all indexed documents (`doc_id`, `relative_path`, `doc_type`, `title`, `updated_at`) |
| `/ingest` | `POST` | Trigger incremental synchronization of `docs_dir` |
| `/query` | `POST` | Query the corpus and receive grounded answers with citations and metrics |

### Example `/query` Request & Response

```bash
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "text": "What fields are required in POST /v2/invoices and what does HTTP 429 return?",
    "query_type": "openapi",
    "include_sources": true
  }'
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

### Error Policy

- Empty queries, queries exceeding `8000` characters, or unknown `query_type` values return **HTTP 400** with a clear validation message.
- Unexpected server errors are logged internally and return a generic **HTTP 500** (`{"detail": "Internal server error"}`) without leaking stack traces or credentials.

## Docker Deployment

```bash
docker build -t smol-rag:v2 .
docker run -p 8000:8000 --env-file .env -v $(pwd)/data:/app/data smol-rag:v2
```
