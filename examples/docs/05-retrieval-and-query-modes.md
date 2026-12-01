# Retrieval Engine and Query Modes

SmolRAG v2 combines lexical search, dense vector search, knowledge graph traversal, and deterministic OpenAPI schema hydration into a single token-budgeted retrieval pipeline.

## Hybrid Retrieval Pipeline (`vector`)

1. **Dense Vector Search:** Cosine similarity over normalized `float32` child chunk matrices in memory (thresholded by `min_vector_score`, default `0.20`).
2. **SQLite FTS5 BM25 Search:** Full-text lexical search with custom `unicode61 tokenchars '_/-.'` tokenization so code symbols (`create_invoice`), CLI flags (`--keep-cache`), and REST paths (`/v2/invoices`) match verbatim without being split apart.
3. **Reciprocal Rank Fusion (RRF):** Combines dense and BM25 rankings (`rrf_k = 60`) without requiring fragile score calibration.
4. **Optional Reranking:** Applies `NoOpReranker`, `LlmReranker`, or `HttpReranker` to the top `rerank_top_n` candidates (`8`).
5. **Parent Hydration:** Maps winning child chunks back to their complete, unbroken **Parent Sections** (`final_parent_top_k = 6`) so code blocks and surrounding explanations arrive intact.

## Knowledge Graph Search (HippoRAG 2 + PathRAG)

### Dual-Node Personalized PageRank (`local_kg`)

Both parent sections (`Section`) and entities/operations (`Entity`, `Operation`, `Schema`) live in the same in-memory NetworkX directed graph. When searching locally:

1. `llm_fast` extracts concrete low-level keywords and broader high-level concepts from the query.
2. Each low-level keyword is embedded and matched against KG nodes, producing personalized seed weights.
3. Personalized PageRank (`ppr_alpha = 0.85`) propagates activation across both entity relationships and `MENTIONS_ENTITY` section links, surfacing multi-hop sections even when exact keywords do not overlap.
4. **PathRAG Pruning:** Rather than dumping noisy 2-hop ego-graphs into the prompt, `extract_pruned_paths()` selects up to `max_kg_paths` (`12`) high-signal directed paths connecting seed entities.

### Global Relationship Search (`global_kg`) and `hybrid_kg`

- **`global_kg`** embeds high-level theme keywords, matches them against semantic KG edges using blended vector similarity + normalized edge weight, and hydrates linked parent sections.
- **`hybrid_kg`** runs `local_kg` and `global_kg` in parallel and deduplicates entities, paths, and sections.

## Deterministic OpenAPI Hydration (`openapi`)

When querying API endpoints or schemas:

1. **Tier-1 Discovery:** Finds candidate `Operation` and `Schema` nodes via Hybrid Vector + BM25 search and direct HTTP method/path regex matching.
2. **Tier-2 Deterministic Graph Expansion:** Deterministically traverses out from matched operations in priority order:
   - `ACCEPTS_BODY` (request schemas)
   - `RETURNS` (2xx and 4xx/5xx error response schemas)
   - `REQUIRES_AUTH` (`SecurityScheme` definitions)
   - Transitive `REFERENCES_SCHEMA` (`$ref` / `allOf` / `oneOf` / `anyOf`) via cycle-safe BFS
   - Incoming `DOCUMENTS_OPERATION` / `MENTIONS_SCHEMA` edges pulling in cross-linked Markdown guides and working code snippets
3. All hydrated OpenAPI cards fit cleanly inside `max_openapi_hydration_tokens` (`2500`).

## Query Modes and Adaptive Routing

| Mode | Retrieval Strategy | Best For |
|---|---|---|
| `auto` | `QueryRouter` selects `vector`, `openapi`, `hybrid_kg`, or `mix` (plus optional `llm_complex` escalation) | Production default |
| `vector` *(alias: `standard`)* | Dense + FTS5 BM25 → RRF → Rerank → Parent Hydration (+ auto OpenAPI hydration if an operation matches) | Fast localized docs & code lookups |
| `openapi` | Tier-1 Operation/Schema discovery → Tier-2 deterministic `$ref`, auth, `servers`, and linked guide hydration | Endpoints, payloads, status codes, authentication |
| `local_kg` | Multi-keyword entity search → Dual-Node PPR → PathRAG paths + Parent Hydration | Specific entities, symbols, and local links |
| `global_kg` | Multi-keyword edge search → blended vector+weight ranking + Parent Hydration | Broad architecture overviews and themes |
| `hybrid_kg` | Parallel `local_kg` + `global_kg` with deduplication | Questions spanning concrete symbols and architecture |
| `mix` | Parallel Hybrid Vector+BM25 + `hybrid_kg` + OpenAPI Hydration | Complex multi-hop questions across specs, code, and prose |

## Grounded Synthesis and Citations

Every query response packs evidence inside `max_context_tokens` (`6000`), instructs the synthesis LLM to answer strictly from provided context (refusing gracefully when information is absent rather than hallucinating), and returns structured `Citation` objects (`source_path`, `section_path`, `doc_type`, `score`) alongside inline `[source_path § section_path]` markers.
