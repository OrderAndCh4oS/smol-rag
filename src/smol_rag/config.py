from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from smol_rag.models import ExtractionMode

ProviderKind = Literal["openai_compat", "anthropic", "google"]
EmbeddingProviderKind = Literal["openai_compat", "google"]
RerankProviderKind = Literal["none", "llm", "http"]

_DEFAULT_API_KEY_ENV: dict[str, tuple[str, ...]] = {
    "openai_compat": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}


def resolve_api_key(
    provider: str,
    explicit_key: str | None = None,
    api_key_env: str | None = None,
) -> str | None:
    """Resolve an API key from explicit config, custom env var, or provider defaults."""
    if explicit_key:
        return explicit_key
    if api_key_env:
        val = os.getenv(api_key_env)
        if val:
            return val
    for env_name in _DEFAULT_API_KEY_ENV.get(provider, ()):
        val = os.getenv(env_name)
        if val:
            return val
    return None


class RoleModelConfig(BaseModel):
    provider: ProviderKind = "openai_compat"
    model: str = "gpt-5-mini"
    api_key: str | None = None
    api_key_env: str | None = None
    base_url: str | None = None
    timeout_seconds: float = 60.0
    max_retries: int = 3
    extra_params: dict[str, Any] = Field(default_factory=dict)

    def get_api_key(self) -> str | None:
        return resolve_api_key(self.provider, self.api_key, self.api_key_env)

    def get_base_url(self) -> str | None:
        if self.base_url:
            return self.base_url
        if self.provider == "openai_compat":
            return os.getenv("OPENAI_BASE_URL")
        return None


class EmbeddingConfig(BaseModel):
    provider: EmbeddingProviderKind = "openai_compat"
    model: str = "text-embedding-3-small"
    dimensions: int | None = None
    batch_size: int = 64
    max_batch_tokens: int = 200_000
    api_key: str | None = None
    api_key_env: str | None = None
    base_url: str | None = None
    timeout_seconds: float = 60.0
    max_retries: int = 3
    extra_params: dict[str, Any] = Field(default_factory=dict)

    def get_api_key(self) -> str | None:
        return resolve_api_key(self.provider, self.api_key, self.api_key_env)

    def get_base_url(self) -> str | None:
        if self.base_url:
            return self.base_url
        if self.provider == "openai_compat":
            return os.getenv("OPENAI_BASE_URL")
        return None


class RerankConfig(BaseModel):
    provider: RerankProviderKind = "none"
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    api_key_env: str | None = None
    timeout_seconds: float = 30.0

    def get_api_key(self) -> str | None:
        return resolve_api_key(self.provider, self.api_key, self.api_key_env)


class IngestionConfig(BaseModel):
    parent_max_tokens: int = 1600
    child_max_tokens: int = 350
    code_max_tokens: int = 500
    concurrency: int = Field(default=4, ge=1)
    kg_extraction_mode: ExtractionMode = "hybrid"
    contextual_summaries: bool = False
    entity_types: list[str] = Field(
        default_factory=lambda: [
            "api",
            "endpoint",
            "schema",
            "configuration",
            "function",
            "class",
            "concept",
            "component",
        ]
    )
    max_openapi_ref_depth: int = 4


class RetrievalConfig(BaseModel):
    vector_top_k: int = 20
    bm25_top_k: int = 20
    rerank_top_n: int = 8
    final_parent_top_k: int = 6
    min_vector_score: float = 0.20
    rrf_k: int = 60
    ppr_alpha: float = 0.85
    max_context_tokens: int = 6000
    max_openapi_hydration_tokens: int = 2500
    max_kg_paths: int = 12
    enable_query_cache: bool = True
    language: str = "en"


class StorageConfig(BaseModel):
    db_path: Path = Path("data/smol_rag.db")
    max_cache_entries: int = Field(default=10_000, ge=100)
    log_file: Path | None = None
    log_level: str = "INFO"


class Settings(BaseModel):
    docs_dir: Path = Path("examples/docs")
    llm_fast: RoleModelConfig = Field(
        default_factory=lambda: RoleModelConfig(model="gpt-5-nano", extra_params={"reasoning_effort": "minimal"})
    )
    llm_synthesis: RoleModelConfig = Field(
        default_factory=lambda: RoleModelConfig(model="gpt-5-mini", extra_params={"reasoning_effort": "low"})
    )
    llm_complex: RoleModelConfig | None = None
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    reranker: RerankConfig = Field(default_factory=RerankConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)

    @classmethod
    def load(
        cls,
        config_path: Path | str | None = None,
        *,
        env_file: Path | str | None = ".env",
        overrides: dict[str, Any] | None = None,
    ) -> Settings:
        """Load .env first, then optional TOML config, then env overrides, then explicit overrides."""
        if env_file is not None:
            load_dotenv(dotenv_path=env_file, override=False)

        data: dict[str, Any] = {}
        if config_path is not None:
            path = Path(config_path)
            with path.open("rb") as f:
                data = tomllib.load(f)

        # Apply environment variable overrides cleanly (both v2 SMOL_RAG_* and legacy v1 vars).
        def _setdefault_dict(d: dict[str, Any], key: str) -> dict[str, Any]:
            val = d.get(key)
            if not isinstance(val, dict):
                val = {}
                d[key] = val
            return val

        if env_docs := os.getenv("SMOL_RAG_DOCS_DIR"):
            data.setdefault("docs_dir", env_docs)
        if env_db := os.getenv("SMOL_RAG_DB_PATH"):
            _setdefault_dict(data, "storage")["db_path"] = env_db
        if env_log := os.getenv("SMOL_RAG_LOG_LEVEL") or os.getenv("LOG_LEVEL"):
            _setdefault_dict(data, "storage")["log_level"] = env_log

        llm_provider = os.getenv("SMOL_RAG_LLM_PROVIDER")
        fast_model = os.getenv("SMOL_RAG_FAST_MODEL")
        synth_model = os.getenv("SMOL_RAG_SYNTHESIS_MODEL") or os.getenv("COMPLETION_MODEL")
        complex_model = os.getenv("SMOL_RAG_COMPLEX_MODEL")

        if llm_provider:
            _setdefault_dict(data, "llm_fast").setdefault("provider", llm_provider)
            _setdefault_dict(data, "llm_synthesis").setdefault("provider", llm_provider)
        if fast_model:
            _setdefault_dict(data, "llm_fast")["model"] = fast_model
        if synth_model:
            _setdefault_dict(data, "llm_synthesis")["model"] = synth_model
        if complex_model:
            complex_cfg = _setdefault_dict(data, "llm_complex")
            complex_cfg["model"] = complex_model
            if llm_provider:
                complex_cfg.setdefault("provider", llm_provider)

        # Preserve cost-effective reasoning_effort defaults only for OpenAI reasoning models
        # when role blocks are partially overridden via env/TOML (never leak into Anthropic/Google).
        for role_key, default_effort in (("llm_fast", "minimal"), ("llm_synthesis", "low")):
            role_cfg = data.get(role_key)
            if not isinstance(role_cfg, dict):
                continue
            provider = str(role_cfg.get("provider", "openai_compat"))
            model_name = str(
                role_cfg.get(
                    "model",
                    "gpt-5-nano" if role_key == "llm_fast" else "gpt-5-mini",
                )
            ).lower()
            if provider == "openai_compat" and (
                model_name.startswith("gpt-5")
                or model_name.startswith("o1")
                or model_name.startswith("o3")
                or model_name.startswith("o4")
            ):
                _setdefault_dict(role_cfg, "extra_params").setdefault("reasoning_effort", default_effort)

        if emb_provider := os.getenv("SMOL_RAG_EMBEDDING_PROVIDER"):
            _setdefault_dict(data, "embedding")["provider"] = emb_provider
        if emb_model := os.getenv("SMOL_RAG_EMBEDDING_MODEL") or os.getenv("EMBEDDING_MODEL"):
            _setdefault_dict(data, "embedding")["model"] = emb_model
        if emb_dims := os.getenv("SMOL_RAG_EMBEDDING_DIMENSIONS"):
            _setdefault_dict(data, "embedding")["dimensions"] = int(emb_dims)

        if rerank_provider := os.getenv("SMOL_RAG_RERANK_PROVIDER"):
            _setdefault_dict(data, "reranker")["provider"] = rerank_provider
        if rerank_model := os.getenv("SMOL_RAG_RERANK_MODEL"):
            _setdefault_dict(data, "reranker")["model"] = rerank_model
        if rerank_url := os.getenv("SMOL_RAG_RERANK_BASE_URL"):
            _setdefault_dict(data, "reranker")["base_url"] = rerank_url

        if kg_mode := os.getenv("SMOL_RAG_KG_EXTRACTION_MODE"):
            _setdefault_dict(data, "ingestion")["kg_extraction_mode"] = kg_mode
        if lang := os.getenv("SMOL_RAG_LANGUAGE"):
            _setdefault_dict(data, "retrieval")["language"] = lang

        if overrides:
            for k, v in overrides.items():
                if isinstance(v, dict) and isinstance(data.get(k), dict):
                    data[k] = {**data[k], **v}
                else:
                    data[k] = v

        return cls.model_validate(data)
