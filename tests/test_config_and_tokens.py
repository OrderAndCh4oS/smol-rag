from __future__ import annotations

from pathlib import Path

from smol_rag.config import Settings
from smol_rag.logging import configure_logging
from smol_rag.tokens import count_tokens, truncate_list_by_tokens


def test_dotenv_loaded_before_reading_models(tmp_path: Path, monkeypatch):
    # Regression for v1 bug where definitions.py read os.getenv() before load_dotenv() ran.
    for var in (
        "SMOL_RAG_FAST_MODEL",
        "SMOL_RAG_SYNTHESIS_MODEL",
        "SMOL_RAG_EMBEDDING_MODEL",
        "COMPLETION_MODEL",
        "EMBEDDING_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "COMPLETION_MODEL=custom-model-from-dotenv\n"
        "EMBEDDING_MODEL=custom-embed-from-dotenv\n",
        encoding="utf-8",
    )

    settings = Settings.load(env_file=env_file)
    assert settings.llm_synthesis.model == "custom-model-from-dotenv"
    assert "reasoning_effort" not in settings.llm_synthesis.extra_params
    assert settings.embedding.model == "custom-embed-from-dotenv"


def test_toml_multi_provider_role_config(tmp_path: Path, monkeypatch):
    for var in (
        "SMOL_RAG_LLM_PROVIDER",
        "SMOL_RAG_FAST_MODEL",
        "SMOL_RAG_SYNTHESIS_MODEL",
        "SMOL_RAG_EMBEDDING_PROVIDER",
        "SMOL_RAG_EMBEDDING_MODEL",
        "COMPLETION_MODEL",
        "EMBEDDING_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    toml_file = tmp_path / "smol_rag.toml"
    toml_file.write_text(
        """
docs_dir = "custom_docs"

[llm_fast]
provider = "openai_compat"
model = "gpt-5-nano"

[llm_synthesis]
provider = "anthropic"
model = "claude-haiku-4-5"

[embedding]
provider = "google"
model = "gemini-embedding-001"
dimensions = 768
""",
        encoding="utf-8",
    )

    settings = Settings.load(config_path=toml_file, env_file=None)
    assert settings.docs_dir == Path("custom_docs")
    assert settings.llm_fast.provider == "openai_compat"
    assert settings.llm_fast.model == "gpt-5-nano"
    assert settings.llm_fast.extra_params.get("reasoning_effort") == "minimal"
    assert settings.llm_synthesis.provider == "anthropic"
    assert settings.llm_synthesis.model == "claude-haiku-4-5"
    assert "reasoning_effort" not in settings.llm_synthesis.extra_params
    assert settings.embedding.provider == "google"
    assert settings.embedding.dimensions == 768


def test_count_tokens_handles_special_tokens_safely():
    # Regression for tiktoken ValueError on literal special tokens inside docs/code.
    tricky = "Example prompt: <|endoftext|> and <|fim_prefix|> code <|fim_suffix|>"
    toks = count_tokens(tricky)
    assert toks > 0


def test_truncate_list_by_tokens_respects_budget():
    items = ["alpha beta gamma " * 10 for _ in range(10)]
    assert truncate_list_by_tokens(items, lambda x: x, max_tokens=0) == []
    kept = truncate_list_by_tokens(items, lambda x: x, max_tokens=100)
    assert 1 <= len(kept) < len(items)
    # Oversized first item with keep_at_least_one=True returns 1 item.
    kept_one = truncate_list_by_tokens(["x " * 500], lambda x: x, max_tokens=10, keep_at_least_one=True)
    assert len(kept_one) == 1


def test_configure_logging_no_handler_leak_and_auto_mkdir(tmp_path: Path):
    log_path = tmp_path / "nested" / "logs" / "smol.log"
    lg1 = configure_logging(level="DEBUG", log_file=log_path)
    assert log_path.exists()
    assert len(lg1.handlers) == 2

    # Repeated calls should replace/close old handlers cleanly rather than accumulating them.
    lg2 = configure_logging(level="INFO", log_file=log_path)
    assert len(lg2.handlers) == 2
