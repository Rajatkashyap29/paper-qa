"""Unit and integration tests for the PaperQA FastAPI service."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from lmi import EmbeddingModel

from paperqa.api.app import create_app
from paperqa.api.service import PaperQABiomedService


class _TestEmbedder(EmbeddingModel):
    name: str = "test-embed"
    ndim: int = 3

    def set_mode(self, mode: object) -> None:
        return None

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            tl = t.lower()
            out.append(
                [
                    1.0 if "doxorubicin" in tl else 0.1,
                    1.0 if "trial" in tl or "patient" in tl else 0.1,
                    1.0 if "mice" in tl else 0.1,
                ]
            )
        return out


def _make_service(tmp_path: Path) -> PaperQABiomedService:
    svc = PaperQABiomedService(
        storage_dir=tmp_path / "api_store",
        embedding_model_name="st-all-mpnet-base-v2",
        reranker_local_files_only=True,
        preload_state=False,
    )
    svc._embedding_model = _TestEmbedder()
    return svc


def test_health_and_empty_store_errors(tmp_path: Path) -> None:
    app = create_app(service=_make_service(tmp_path))
    client = TestClient(app)

    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["documents_count"] == 0
    assert body["chunks_count"] == 0

    r_ret = client.post("/retrieve", json={"question": "doxorubicin safety"})
    assert r_ret.status_code == 400


def test_ingest_retrieve_and_query_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Ensure no LLM key triggers honest retrieval_only_no_llm response
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "PQA_LLM_BASE_URL"):
        monkeypatch.delenv(k, raising=False)

    svc = _make_service(tmp_path)
    app = create_app(service=svc)
    client = TestClient(app)

    human_txt = (
        b"Phase 3 randomized controlled trial (NCT03123456) evaluated doxorubicin "
        b"cardiotoxicity with dexrazoxane in 250 hospitalized patients with informed consent."
    )
    animal_txt = (
        b"Male C57BL/6 mice were injected intraperitoneally with doxorubicin to model "
        b"cardiotoxicity and euthanized under IACUC protocol."
    )

    r_up = client.post(
        "/documents/ingest",
        files=[
            ("files", ("human_doxo_trial.txt", human_txt, "text/plain")),
            ("files", ("animal_doxo_mice.txt", animal_txt, "text/plain")),
        ],
    )
    assert r_up.status_code == 200
    up_body = r_up.json()
    assert len(up_body["ingested"]) == 2
    assert up_body["total_documents"] == 2

    # List docs
    r_docs = client.get("/documents")
    assert r_docs.status_code == 200
    docs_list = r_docs.json()
    assert len(docs_list) == 2

    # Retrieve without reranking (fast deterministic offline test)
    r_ret = client.post(
        "/retrieve",
        json={
            "question": "doxorubicin cardiotoxicity NCT03123456",
            "options": {
                "mode": "upgraded",
                "top_k": 2,
                "enable_hybrid": True,
                "enable_reranking": False,
                "enable_evidence_filter": True,
            },
        },
    )
    assert r_ret.status_code == 200
    ret_body = r_ret.json()
    assert ret_body["results"][0]["evidence_type"] == "human_clinical_trial"
    assert ret_body["results"][0]["bm25_score"] is not None
    assert ret_body["results"][0]["rrf_score"] is not None
    assert ret_body["latency"]["total_ms"] >= 0.0

    # Query without LLM key returns honest retrieval_only_no_llm
    r_q = client.post(
        "/query",
        json={
            "question": "What does doxorubicin cardiotoxicity evidence show?",
            "generate_answer": True,
            "options": {
                "mode": "upgraded",
                "top_k": 2,
                "enable_reranking": False,
            },
        },
    )
    assert r_q.status_code == 200
    q_body = r_q.json()
    assert q_body["answer_status"] == "retrieval_only_no_llm"
    assert q_body["answer"] is None
    assert len(q_body["citations"]) == 2
    assert len(q_body["evidence"]) == 2
    assert q_body["warnings"]
    assert q_body["evidence"][0]["evidence_type"] == "human_clinical_trial"


def test_rejects_unsupported_file_extension(tmp_path: Path) -> None:
    app = create_app(service=_make_service(tmp_path))
    client = TestClient(app)

    r = client.post(
        "/documents/ingest",
        files=[("files", ("malware.exe", b"abc", "application/octet-stream"))],
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ingested"] == []
    assert len(body["errors"]) == 1
