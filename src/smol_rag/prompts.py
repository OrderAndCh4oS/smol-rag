from __future__ import annotations

from smol_rag.providers.base import ChatMessage


def build_rag_system_prompt(context: str, *, language: str = "en") -> str:
    """Build the grounded synthesis system prompt (configurable language, strict evidence rules)."""
    return (
        "You are a precise technical assistant answering questions strictly from the provided source context.\n\n"
        "Rules:\n"
        "1. Treat the retrieved documentation sections, code blocks, and OpenAPI specifications as your sole source of truth.\n"
        "2. Do NOT answer if the provided context does not contain supporting evidence — state clearly what is missing.\n"
        "3. Never invent API paths, HTTP methods, authentication headers, parameter names, schema fields, or code symbols.\n"
        "4. Preserve exact code syntax, identifiers, endpoint paths, and schema field names from the context.\n"
        "5. Cite sources inline using `[source_path § section]` when referencing facts, schemas, or code examples.\n"
        f"6. Respond in `{language}` using clean Markdown with concise headings.\n\n"
        "--- Retrieved Context ---\n"
        f"{context}"
    )


def build_keyword_extraction_messages(query: str) -> list[ChatMessage]:
    return [
        ChatMessage(
            role="system",
            content=(
                "Identify high-level and low-level search keywords from the user query.\n"
                "- high_level_keywords: overarching concepts, themes, architectural patterns, or API domains.\n"
                "- low_level_keywords: specific entities, endpoints, HTTP paths, schema names, function/class names, or config flags.\n"
                "Keep each keyword concise and directly useful for retrieval."
            ),
        ),
        ChatMessage(role="user", content=query),
    ]


def build_route_query_messages(query: str, *, has_openapi: bool, has_kg: bool) -> list[ChatMessage]:
    available = ["vector"]
    if has_kg:
        available.extend(["local_kg", "global_kg", "hybrid_kg", "mix"])
    if has_openapi:
        available.append("openapi")
    return [
        ChatMessage(
            role="system",
            content=(
                "Select the optimal retrieval mode for the user's question from the available modes: "
                f"{', '.join(available)}.\n"
                "- 'vector': direct localized lookup or single-topic question answerable from 1-2 sections.\n"
                "- 'openapi': question specifically about REST API endpoints, parameters, request/response schemas, status codes, or auth.\n"
                "- 'local_kg': focused on specific entities, functions, or symbols and their immediate connections.\n"
                "- 'global_kg': high-level thematic overview or cross-system relationships.\n"
                "- 'hybrid_kg': combines specific entities and broader cross-document relationships.\n"
                "- 'mix': complex multi-hop question combining API specs, code examples, and conceptual docs.\n"
                "Set use_complex_model=true only for multi-hop synthesis or intricate API/code generation."
            ),
        ),
        ChatMessage(role="user", content=query),
    ]
