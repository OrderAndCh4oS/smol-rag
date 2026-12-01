from __future__ import annotations

import hashlib
import json
import re


def sha256_id(prefix: str, *parts: str, length: int = 20) -> str:
    """Create a collision-safe deterministic ID from ordered string parts."""
    encoded = json.dumps(list(parts), ensure_ascii=True).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:length]
    return f"{prefix}_{digest}"


def canonicalize_name(name: str) -> str:
    """Normalize an entity/symbol name to prevent case/whitespace/punctuation node fragmentation."""
    cleaned = re.sub(r"[\s_\-]+", " ", name.strip()).lower()
    return cleaned


def node_id_for(node_type: str, canonical_name: str) -> str:
    return sha256_id("node", node_type.lower(), canonical_name)


def edge_id_for(source_id: str, target_id: str, relation_type: str) -> str:
    return sha256_id("edge", source_id, target_id, relation_type.upper())
