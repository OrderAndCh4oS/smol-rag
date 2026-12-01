from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field

import yaml

from smol_rag.tokens import count_tokens


@dataclass
class CodeSegment:
    code: str
    symbols: list[str] = field(default_factory=list)
    enclosing_header: str = ""


_TREE_SITTER_LANG_ALIASES: dict[str, str] = {
    "py": "python",
    "python": "python",
    "js": "javascript",
    "jsx": "javascript",
    "javascript": "javascript",
    "ts": "typescript",
    "tsx": "tsx",
    "typescript": "typescript",
    "go": "go",
    "golang": "go",
    "rs": "rust",
    "rust": "rust",
    "java": "java",
    "rb": "ruby",
    "ruby": "ruby",
    "sh": "bash",
    "bash": "bash",
    "zsh": "bash",
    "json": "json",
    "yaml": "yaml",
    "yml": "yaml",
}


def extract_code_symbols(code: str, language: str = "") -> list[str]:
    """Deterministically extract function, class, type, and constant symbols from a code block."""
    lang = _TREE_SITTER_LANG_ALIASES.get(language.strip().lower(), language.strip().lower())
    symbols: list[str] = []

    if lang == "python":
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    symbols.append(node.name)
        except SyntaxError:
            pass

    if not symbols:
        patterns = [
            r"^\s*(?:export\s+)?(?:async\s+)?(?:def|function|class|interface|type|struct|enum|func)\s+([A-Za-z_][A-Za-z0-9_]*)",
            r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:async\s*)?(?:\(|function\b)",
        ]
        for pat in patterns:
            symbols.extend(re.findall(pat, code, re.MULTILINE))

    # Also capture distinctive ALL_CAPS environment/config constants (e.g. OPENAI_API_KEY).
    env_consts = re.findall(r"\b([A-Z][A-Z0-9_]{3,})\b", code)
    for const in env_consts:
        if "_" in const and not const.startswith("_"):
            symbols.append(const)

    # Deduplicate preserving order.
    return list(dict.fromkeys(symbols))[:25]


def _try_tree_sitter_split(code: str, language: str, max_tokens: int) -> list[CodeSegment] | None:
    """Optional cAST splitting using tree-sitter-language-pack when installed."""
    ts_lang = _TREE_SITTER_LANG_ALIASES.get(language.strip().lower())
    if not ts_lang:
        return None
    try:
        from tree_sitter_language_pack import get_parser  # type: ignore[import-not-found]
    except ImportError:
        return None

    try:
        parser = get_parser(ts_lang)
        code_bytes = code.encode("utf-8")
        tree = parser.parse(code_bytes)
    except Exception:
        return None

    root = tree.root_node
    if not root.children:
        return None

    import_types = {"import_statement", "import_from_statement", "import_declaration", "use_declaration"}
    header_parts: list[str] = []
    body_nodes = []
    for child in root.children:
        text = code_bytes[child.start_byte : child.end_byte].decode("utf-8", errors="replace").strip()
        if not text:
            continue
        if child.type in import_types and not body_nodes:
            header_parts.append(text)
        else:
            body_nodes.append(child)

    header = "\n".join(header_parts)
    header_tokens = count_tokens(header) if header else 0
    budget = max(80, max_tokens - header_tokens - 16)

    def _collect_chunks(node) -> list[str]:
        txt = code_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace").strip()
        if not txt:
            return []
        if count_tokens(txt) <= budget or not node.children:
            return [txt]
        sub_chunks: list[str] = []
        buf: list[str] = []
        buf_toks = 0
        for sub in node.children:
            for piece in _collect_chunks(sub):
                ptoks = count_tokens(piece)
                if buf and buf_toks + ptoks > budget:
                    sub_chunks.append("\n".join(buf))
                    buf = [piece]
                    buf_toks = ptoks
                else:
                    buf.append(piece)
                    buf_toks += ptoks
        if buf:
            sub_chunks.append("\n".join(buf))
        return sub_chunks

    raw_pieces: list[str] = []
    for node in body_nodes:
        raw_pieces.extend(_collect_chunks(node))

    if not raw_pieces:
        return None

    merged: list[str] = []
    current: list[str] = []
    current_toks = 0
    for piece in raw_pieces:
        ptoks = count_tokens(piece)
        if current and current_toks + ptoks > budget:
            merged.append("\n\n".join(current))
            current = [piece]
            current_toks = ptoks
        else:
            current.append(piece)
            current_toks += ptoks
    if current:
        merged.append("\n\n".join(current))

    segments: list[CodeSegment] = []
    for chunk in merged:
        full_code = f"{header}\n\n{chunk}".strip() if header else chunk
        segments.append(
            CodeSegment(
                code=full_code,
                symbols=extract_code_symbols(full_code, language),
                enclosing_header=header,
            )
        )
    return segments


def _split_python_ast(code: str, max_tokens: int) -> list[CodeSegment] | None:
    """AST-based cAST splitter for Python preserving module imports and enclosing class headers."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    lines = code.splitlines()

    def _slice_node(node: ast.AST) -> str:
        start = getattr(node, "lineno", 1) - 1
        # Include decorators if present.
        decorators = getattr(node, "decorator_list", None) or []
        if decorators:
            start = min(start, min(d.lineno for d in decorators) - 1)
        end = getattr(node, "end_lineno", start + 1)
        return "\n".join(lines[start:end]).rstrip()

    imports: list[str] = []
    units: list[tuple[str, str]] = []  # (enclosing_header, text)

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)) and not units:
            imports.append(_slice_node(node))
            continue

        node_text = _slice_node(node)
        if isinstance(node, ast.ClassDef) and count_tokens(node_text) > max_tokens:
            # Keep the class signature line as context for each method chunk!
            class_header_end = node.body[0].lineno - 1 if node.body else node.lineno
            class_header = "\n".join(lines[node.lineno - 1 : class_header_end]).rstrip()
            if not class_header:
                class_header = f"class {node.name}:"
            for child in node.body:
                units.append((class_header, _slice_node(child)))
        else:
            units.append(("", node_text))

    header = "\n".join(imports).strip()
    if not units:
        return [CodeSegment(code=code.strip(), symbols=extract_code_symbols(code, "python"), enclosing_header=header)]

    segments: list[CodeSegment] = []
    buf: list[str] = []
    buf_header = ""
    buf_toks = 0
    header_toks = count_tokens(header) if header else 0

    def _flush() -> None:
        nonlocal buf, buf_toks, buf_header
        if not buf:
            return
        prefix_parts = [p for p in (header, buf_header) if p]
        prefix = "\n\n".join(prefix_parts)
        body = "\n\n".join(buf)
        full = f"{prefix}\n\n{body}".strip() if prefix else body.strip()
        segments.append(
            CodeSegment(
                code=full,
                symbols=extract_code_symbols(full, "python"),
                enclosing_header=prefix,
            )
        )
        buf = []
        buf_toks = 0
        buf_header = ""

    for enclosing, text in units:
        enclosing_toks = count_tokens(enclosing) if enclosing else 0
        budget = max(80, max_tokens - header_toks - enclosing_toks - 12)
        toks = count_tokens(text)

        # Flush if enclosing class changed or budget exceeded.
        if buf and (enclosing != buf_header or buf_toks + toks > budget):
            _flush()

        if toks > budget:
            # Oversized single function/block: split cleanly at line boundaries with its signature carried over.
            text_lines = text.splitlines()
            sig_line = text_lines[0] if text_lines else ""
            sub_buf: list[str] = []
            sub_toks = 0
            for ln in text_lines[1:]:
                ltoks = count_tokens(ln)
                if sub_buf and sub_toks + ltoks > max(60, budget - count_tokens(sig_line)):
                    piece = "\n".join([sig_line, *sub_buf])
                    buf_header = enclosing
                    buf = [piece]
                    _flush()
                    sub_buf = [ln]
                    sub_toks = ltoks
                else:
                    sub_buf.append(ln)
                    sub_toks += ltoks
            if sub_buf or sig_line:
                piece = "\n".join([sig_line, *sub_buf]) if sub_buf else sig_line
                buf_header = enclosing
                buf = [piece]
                _flush()
        else:
            buf_header = enclosing
            buf.append(text)
            buf_toks += toks

    _flush()
    return segments


def _split_structured_data(code: str, language: str, max_tokens: int) -> list[CodeSegment] | None:
    """Split oversized JSON or YAML code blocks cleanly along top-level keys."""
    lang = language.strip().lower()
    if lang not in {"json", "yaml", "yml"}:
        return None
    try:
        obj = json.loads(code) if lang == "json" else yaml.safe_load(code)
    except Exception:
        return None
    if not isinstance(obj, dict) or len(obj) <= 1:
        return None

    segments: list[CodeSegment] = []
    bucket: dict = {}
    for key, val in obj.items():
        candidate = {**bucket, key: val}
        rendered = (
            json.dumps(candidate, indent=2)
            if lang == "json"
            else yaml.safe_dump(candidate, sort_keys=False)
        )
        if bucket and count_tokens(rendered) > max_tokens:
            prev_text = (
                json.dumps(bucket, indent=2)
                if lang == "json"
                else yaml.safe_dump(bucket, sort_keys=False)
            ).strip()
            segments.append(CodeSegment(code=prev_text, symbols=[str(k) for k in bucket]))
            bucket = {key: val}
        else:
            bucket = candidate

    if bucket:
        final_text = (
            json.dumps(bucket, indent=2)
            if lang == "json"
            else yaml.safe_dump(bucket, sort_keys=False)
        ).strip()
        segments.append(CodeSegment(code=final_text, symbols=[str(k) for k in bucket]))
    return segments


def _split_generic_blocks(code: str, language: str, max_tokens: int) -> list[CodeSegment]:
    """
    Language-agnostic structural fallback for JS/TS/Go/Rust/Shell/SQL/etc.
    Preserves leading import/use statements and splits on blank-line or top-level declaration boundaries.
    """
    lines = code.splitlines()
    import_re = re.compile(r"^\s*(?:import|from|use|include|#include|require|package)\b")
    decl_re = re.compile(
        r"^(?:export\s+)?(?:async\s+)?(?:function|class|interface|type|const|let|var|func|struct|enum|impl|fn|pub\s+|def\s+)"
    )

    header_lines: list[str] = []
    body_start = 0
    for idx, line in enumerate(lines):
        if import_re.match(line) or (header_lines and not line.strip()):
            header_lines.append(line)
            body_start = idx + 1
        else:
            break

    header = "\n".join(header_lines).strip()
    body_lines = lines[body_start:] if header else lines
    header_toks = count_tokens(header) if header else 0
    budget = max(80, max_tokens - header_toks - 12)

    # Group lines into logical blocks split by top-level declarations or blank lines.
    blocks: list[str] = []
    cur_block: list[str] = []
    for line in body_lines:
        if cur_block and (decl_re.match(line) or (not line.strip() and count_tokens("\n".join(cur_block)) >= budget // 2)):
            text = "\n".join(cur_block).strip()
            if text:
                blocks.append(text)
            cur_block = [line] if line.strip() else []
        else:
            cur_block.append(line)
    if cur_block:
        text = "\n".join(cur_block).strip()
        if text:
            blocks.append(text)

    if not blocks:
        return [CodeSegment(code=code.strip(), symbols=extract_code_symbols(code, language), enclosing_header=header)]

    segments: list[CodeSegment] = []
    acc: list[str] = []
    acc_toks = 0

    def _emit(text: str) -> None:
        full = f"{header}\n\n{text}".strip() if header else text.strip()
        segments.append(
            CodeSegment(
                code=full,
                symbols=extract_code_symbols(full, language),
                enclosing_header=header,
            )
        )

    for block in blocks:
        btoks = count_tokens(block)
        if btoks > budget:
            if acc:
                _emit("\n\n".join(acc))
                acc = []
                acc_toks = 0
            # Split oversized block strictly on line boundaries (never mid-line).
            line_buf: list[str] = []
            line_toks = 0
            for ln in block.splitlines():
                lt = count_tokens(ln)
                if line_buf and line_toks + lt > budget:
                    _emit("\n".join(line_buf))
                    line_buf = [ln]
                    line_toks = lt
                else:
                    line_buf.append(ln)
                    line_toks += lt
            if line_buf:
                _emit("\n".join(line_buf))
            continue

        if acc and acc_toks + btoks > budget:
            _emit("\n\n".join(acc))
            acc = [block]
            acc_toks = btoks
        else:
            acc.append(block)
            acc_toks += btoks

    if acc:
        _emit("\n\n".join(acc))
    return segments


def split_code_structurally(code: str, language: str = "", max_tokens: int = 500) -> list[CodeSegment]:
    """
    cAST-style structural code splitter.
    Keeps code blocks intact when they fit; otherwise splits along syntactic boundaries
    while preserving imports and enclosing headers so no chunk loses surrounding context.
    """
    stripped = code.strip()
    if not stripped:
        return []
    if count_tokens(stripped) <= max_tokens:
        return [CodeSegment(code=stripped, symbols=extract_code_symbols(stripped, language))]

    # 1. Optional Tree-sitter multi-language AST splitter.
    ts_segments = _try_tree_sitter_split(stripped, language, max_tokens)
    if ts_segments:
        return ts_segments

    # 2. Built-in Python AST splitter.
    if language.strip().lower() in {"py", "python"}:
        py_segments = _split_python_ast(stripped, max_tokens)
        if py_segments:
            return py_segments

    # 3. Structured JSON/YAML key-boundary splitter.
    data_segments = _split_structured_data(stripped, language, max_tokens)
    if data_segments:
        return data_segments

    # 4. General declaration/line-boundary splitter with import carryover.
    return _split_generic_blocks(stripped, language, max_tokens)
