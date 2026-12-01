# OpenAPI Specifications and Knowledge Graph

SmolRAG v2 treats OpenAPI specifications and Markdown structural links as first-class graph citizens rather than opaque text blobs.

## Deterministic OpenAPI → Typed Knowledge Graph

`parse_openapi_document()` natively parses **OpenAPI 3.0**, **OpenAPI 3.1**, and **Swagger 2.0** (YAML or JSON, including extensionless payloads via content-sniffing) at **zero LLM indexing cost**.

### Node and Edge Types

- **Nodes:**
  - `Spec` — API title, version, description, and base `servers`
  - `Tag` — Logical endpoint groupings
  - `SecurityScheme` — Auth definitions (`BearerAuth`, API keys, OAuth2)
  - `Operation` — Compact parent card containing HTTP method, path, `operationId`, summary, effective `servers`, effective `security` (respecting `security: []` public overrides), parameters, request body, and status codes
  - `Schema` — Component schema cards with field definitions, types, required markers, and enum values
- **Edges:**
  - `HAS_OPERATION`, `IN_TAG`, `DEFINES_AUTH`, `REQUIRES_AUTH`
  - `ACCEPTS_BODY`, `RETURNS` (annotated with HTTP status code), `USES_PARAM`
  - `REFERENCES_SCHEMA` (cycle-safe `$ref`, `allOf`, `oneOf`, `anyOf`, and array `items` traversal capped by `max_openapi_ref_depth`)

Circular schemas (such as a recursive `CategoryNode` referencing itself via `children`) are handled safely via visited-set guards during both ingestion and query-time hydration.

## Deterministic Markdown ↔ OpenAPI Cross-Linking

After documents are written to SQLite, `crosslink_markdown_and_openapi()` scans indexed Markdown sections for:

- Explicit `METHOD /path` mentions (e.g., `POST /v2/invoices`)
- OpenAPI `operationId` references (e.g., `createInvoice`)
- Component schema identifiers (e.g., `CreateInvoiceRequest`, `RateLimitError`)

Matched sections automatically receive `DOCUMENTS_OPERATION` and `MENTIONS_SCHEMA` edges in the Knowledge Graph. At query time, asking about an endpoint automatically hydrates **both** the exact OpenAPI schemas/auth rules **and** the cross-linked Markdown code guides.

## KG Extraction Modes

Configure `ingestion.kg_extraction_mode` (or `SMOL_RAG_KG_EXTRACTION_MODE`) to trade indexing cost against cross-document semantic recall:

| Mode | LLM Indexing Calls | What Gets Built |
|---|---|---|
| `deterministic` | **0** | Full Markdown section/symbol/link graph + full OpenAPI typed KG + Markdown↔OpenAPI cross-links |
| `hybrid` *(default)* | **Low** | Everything in `deterministic` + Structured-Output LLM entity/relationship extraction on substantial prose sections only (OpenAPI specs never call an LLM) |
| `full_llm` | **Higher** | Everything in `deterministic` + LLM extraction on all non-OpenAPI parent sections |

### Selective Edge Embedding

Structural navigation edges (`HAS_SECTION`, `NEXT_SECTION`, `MENTIONS_ENTITY`, `CONTAINS_SYMBOL`, `HAS_OPERATION`, `HAS_TAG`, `IN_TAG`, `DEFINES_AUTH`) remain in the SQLite and NetworkX graphs for exact traversal and PPR, but are **not** sent to the embedding API—saving tokens, latency, and database size while keeping semantic edges vectorized for `global_kg` and `hybrid_kg` search.

## Exact Contribution-Based Rematerialization

In naive KG RAG systems, deleting or updating a document that shared an entity with another document either leaves stale descriptions/weights behind or accidentally deletes the shared node.

SmolRAG v2 stores per-document contributions in `kg_node_contributions` and `kg_edge_contributions`, then deterministically rematerializes the canonical `kg_nodes` and `kg_edges` rows from whichever document contributions remain. When a document is updated or deleted:

- Unique nodes and edges disappear cleanly with zero orphans.
- Shared nodes and edges keep accurate merged descriptions and exact cumulative weights derived strictly from surviving documents.
