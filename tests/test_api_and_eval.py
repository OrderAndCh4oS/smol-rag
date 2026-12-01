from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from smol_rag.api.main import create_app
from smol_rag.eval.evaluate import evaluate_dataset, judge_answer
from tests.conftest import FakeChatProvider


def test_importing_api_module_has_no_key_or_db_side_effects(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    import smol_rag.api.main as api_mod

    assert api_mod.app is not None


def test_api_endpoints_validation_and_error_policy(tmp_path: Path, make_rag):
    docs_dir = tmp_path / "api_corpus"
    docs_dir.mkdir()
    (docs_dir / "intro.md").write_text("# Intro\n\nSmolRAG v2 uses SQLite with FTS5.\n", encoding="utf-8")

    rag = make_rag(docs_dir=docs_dir, kg_extraction_mode="deterministic")
    app = create_app(rag=rag)

    with TestClient(app) as client:
        # Health & ingest & documents
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        ing = client.post("/ingest")
        assert ing.status_code == 200
        assert ing.json()["added"] == 1

        docs = client.get("/documents")
        assert docs.status_code == 200
        assert len(docs.json()) == 1
        assert docs.json()[0]["relative_path"] == "intro.md"

        # Valid query with v1 'standard' alias & include_sources=True
        q = client.post("/query", json={"text": "What database does SmolRAG v2 use?", "query_type": "standard"})
        assert q.status_code == 200
        body = q.json()
        assert body["mode_used"] == "vector"
        assert len(body["citations"]) >= 1

        # include_sources=False omits citations
        q_nosrc = client.post(
            "/query",
            json={"text": "What database does SmolRAG v2 use?", "query_type": "auto", "include_sources": False},
        )
        assert q_nosrc.status_code == 200
        assert q_nosrc.json()["citations"] == []

        # Validation regressions: empty text, null query_type, invalid query_type, oversized text
        assert client.post("/query", json={"text": "   ", "query_type": "auto"}).status_code == 400
        assert client.post("/query", json={"text": "hello", "query_type": None}).status_code == 400
        assert client.post("/query", json={"text": "hello", "query_type": "bogus"}).status_code == 400
        assert client.post("/query", json={"text": "x" * 8001, "query_type": "auto"}).status_code == 400

        # Internal 500 error must NEVER leak sensitive details
        rag.query = AsyncMock(side_effect=RuntimeError("secret db credentials"))  # type: ignore[method-assign]
        err = client.post("/query", json={"text": "trigger error", "query_type": "auto"})
        assert err.status_code == 500
        assert err.json() == {"detail": "Internal server error"}


@pytest.mark.asyncio
async def test_eval_runner_and_judge_error_resilience(tmp_path: Path, make_rag):
    docs_dir = tmp_path / "eval_docs"
    docs_dir.mkdir()
    (docs_dir / "doc.md").write_text("# Overview\n\nSmolRAG supports OpenAPI specs.\n", encoding="utf-8")

    dataset_path = tmp_path / "eval.json"
    dataset_path.write_text(
        json.dumps(
            [
                {
                    "pull_quote": "SmolRAG supports OpenAPI specs.",
                    "query": "Does SmolRAG support OpenAPI specs?",
                    "response": "Yes, SmolRAG supports OpenAPI specs.",
                }
            ]
        ),
        encoding="utf-8",
    )

    rag = make_rag(docs_dir=docs_dir, kg_extraction_mode="deterministic")
    await rag.ingest()

    report = await evaluate_dataset(rag, dataset_path, modes=["vector", "mix"], votes=3)
    assert report["dataset_size"] == 1
    assert report["modes"]["vector"]["accuracy"] == 1.0
    assert report["modes"]["mix"]["accuracy"] == 1.0

    # Regression for v1 ZeroDivisionError when all judge calls fail!
    broken_chat = FakeChatProvider()
    broken_chat.complete_structured = AsyncMock(side_effect=RuntimeError("judge down"))  # type: ignore[method-assign]
    rag.providers.fast = broken_chat
    ok, reasons = await judge_answer(rag, query="q", response="r", reference="ref", votes=3)
    assert ok is False
    assert len(reasons) == 3
