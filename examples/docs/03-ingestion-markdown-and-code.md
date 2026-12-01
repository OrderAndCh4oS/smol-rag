# Ingestion, Markdown AST, and cAST Code Splitting

Naive fixed-character chunking destroys technical documentation: it cuts code blocks in half, strips away imports and class definitions, separates explanations from the snippets they describe, and creates noisy micro-fragments around headings. SmolRAG v2 replaces character splitting with a **CommonMark AST + Parent–Child + `cAST` code splitter** pipeline.

## Markdown AST and Parent–Child Sections

`parse_markdown_document()` parses each Markdown file with `markdown-it-py` into structured heading sections:

1. **AST Title Extraction:** Document titles come from the parsed CommonMark H1 AST node (`_extract_ast_h1_title()`), so `# comment` lines inside fenced code blocks are never mistaken for headings.
2. **Heading Breadcrumbs:** Every section preserves its full hierarchical path (`Doc Title > H2 > H3`), injected as a lightweight header onto every child chunk so embeddings and BM25 always see the section context.
3. **Cohesive Parent Sections (`parent_max_tokens = 1600`):** Short sibling subsections and prose directly preceding a code block stay grouped together inside one Parent Section. At retrieval time, matching child chunks hydrate their complete unbroken Parent Section for synthesis.
4. **Contextualized Child Chunks (`child_max_tokens = 350`):** Fine-grained retrieval units indexed in **both** dense vector storage and SQLite FTS5 BM25.

## Structural `cAST` Code Splitting

When a fenced code block exceeds `code_max_tokens` (default `500`), `split_code_block()` splits on syntactic boundaries rather than arbitrary line counts:

- **Tree-sitter (`pip install -e ".[ast]"`):** Multi-language AST splitting for TypeScript, JavaScript, Go, Rust, Java, Python, etc.
- **Built-in Python AST (`ast`):** Splits Python modules cleanly along class and function/method boundaries with zero extra dependencies.
- **Built-in JSON/YAML Splitter:** Splits large configuration and payload examples on top-level keys.
- **Declaration-Boundary Fallback:** Handles shell, SQL, and other languages on blank lines and declaration headers.

Crucially, every split code segment **carries forward leading imports and enclosing class/function headers**, so a retrieved method snippet still shows its class name, dependencies, and surrounding prose.

```python
import asyncio
from pathlib import Path
from smol_rag.config import IngestionConfig
from smol_rag.ingestion.markdown import parse_markdown_document


class ChunkInspector:
    """Demonstrates how Parent Sections and Child Chunks relate after AST parsing."""

    def __init__(self, max_parent_tokens: int = 1600, max_code_tokens: int = 500) -> None:
        self.config = IngestionConfig(
            parent_max_tokens=max_parent_tokens,
            code_max_tokens=max_code_tokens,
        )

    def summarize_file(self, markdown_path: Path) -> dict[str, int]:
        raw = markdown_path.read_text(encoding="utf-8")
        parsed = parse_markdown_document(markdown_path.name, raw, self.config)
        return {
            "parents": len(parsed.parents),
            "children": len(parsed.children),
            "deterministic_nodes": len(parsed.node_contributions),
            "deterministic_edges": len(parsed.edge_contributions),
        }


async def inspect_directory(docs_dir: Path) -> None:
    inspector = ChunkInspector()
    for path in sorted(docs_dir.glob("*.md")):
        counts = await asyncio.to_thread(inspector.summarize_file, path)
        print(f"{path.name}: {counts}")
```

## Incremental Sync and External Orchestrator Hooks

### Directory Synchronization

`rag.ingest(docs_dir=...)` performs a 3-way diff against SQLite using portable POSIX relative paths and SHA-256 content hashes:

- **Added:** Parses, extracts (per `kg_extraction_mode`), embeds, and inserts atomically.
- **Unchanged:** Skipped with zero LLM or embedding calls.
- **Modified:** Re-ingests and replaces the document's sections, chunks, and KG contributions cleanly.
- **Deleted:** Removes the document and recomputes any shared KG entities/edges from remaining document contributions.

### Programmatic Library Hooks

For CI workflows, webhook workers, or multi-repo sync services embedding SmolRAG as a library, `SmolRag` exposes four low-level hooks:

```python
from smol_rag import Settings, SmolRag

async def handle_git_diff_events(spec_yaml: str) -> None:
    async with SmolRag(Settings.load()) as rag:
        # 1. Ingest raw text under any logical path (even extensionless paths)
        #    doc_type="auto" sniffs OpenAPI/Swagger content automatically.
        await rag.ingest_text(spec_yaml, logical_path="services/billing/spec", doc_type="auto")

        # 2. Rename an unchanged file in place without re-embedding or re-extracting
        await rag.rename_document("guides/old-billing.md", "guides/billing.md")

        # 3. Delete a removed file cleanly
        await rag.delete_document("guides/deprecated.md")

        # 4. Write an atomic, compacted single-file SQLite snapshot (cache omitted by default)
        await rag.snapshot("dist/billing_index.db", include_cache=False)
```
