"""Unit tests for biomedical CrossEncoder reranker and fallback behavior."""

from __future__ import annotations

import pytest

from paperqa.retrieval.models import RetrievalCandidate
from paperqa.retrieval.reranker import BiomedicalReranker
from paperqa.types import Doc, Text


def _cand(cid: str, body: str, rrf_score: float) -> RetrievalCandidate:
    doc = Doc(docname=cid, dockey=cid, citation=f"Cite {cid}.")
    text = Text(text=body, name=cid, doc=doc)
    return RetrievalCandidate(
        text=text,
        chunk_id=cid,
        docname=cid,
        dockey=cid,
        citation=doc.citation,
        rrf_score=rrf_score,
        final_score=rrf_score,
    )


class _FakeCrossEncoder:
    def __init__(self, scores: list[float]) -> None:
        self._scores = scores

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 8) -> list[float]:
        return self._scores[: len(pairs)]


def test_reranker_reorders_and_preserves_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    reranker = BiomedicalReranker(model_name="fake/medcpt")
    monkeypatch.setattr(
        reranker,
        "_try_load_model",
        lambda name: _FakeCrossEncoder([0.1, 4.8, 1.2]),
    )

    cands = [
        _cand("c1", "Irrelevant background", 0.030),
        _cand("c2", "Phase 3 randomized trial of dexamethasone mortality", 0.020),
        _cand("c3", "Moderate mention of steroids", 0.015),
    ]
    res = reranker.rerank("dexamethasone mortality trial", cands, top_n=2)
    assert res.model_used == "fake/medcpt"
    assert res.fallback_used is False
    assert [c.chunk_id for c in res.candidates] == ["c2", "c3"]
    assert res.candidates[0].rerank_score == pytest.approx(4.8)
    assert res.candidates[0].rrf_score == pytest.approx(0.020)
    assert res.candidates[0].rerank_rank == 1


def test_reranker_falls_back_to_secondary_model(monkeypatch: pytest.MonkeyPatch) -> None:
    reranker = BiomedicalReranker(
        model_name="primary/missing",
        fallback_model_name="fallback/minilm",
    )

    def _loader(name: str) -> _FakeCrossEncoder:
        if name == "primary/missing":
            raise OSError("network disabled")
        return _FakeCrossEncoder([2.0, 5.0])

    monkeypatch.setattr(reranker, "_try_load_model", _loader)
    cands = [_cand("c1", "A", 0.03), _cand("c2", "B", 0.02)]
    res = reranker.rerank("query", cands)
    assert res.model_used == "fallback/minilm"
    assert res.fallback_used is True
    assert res.warning is not None
    assert "primary/missing" in res.warning
    assert res.candidates[0].chunk_id == "c2"


def test_reranker_passthrough_when_no_model_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    reranker = BiomedicalReranker(
        model_name="primary/missing",
        fallback_model_name="fallback/missing",
        allow_passthrough_fallback=True,
    )

    def _fail(name: str) -> None:
        raise RuntimeError(f"cannot load {name}")

    monkeypatch.setattr(reranker, "_try_load_model", _fail)
    cands = [_cand("c1", "First", 0.03), _cand("c2", "Second", 0.02)]
    res = reranker.rerank("query", cands)
    assert res.model_used is None
    assert res.fallback_used is True
    assert res.warning is not None
    assert [c.chunk_id for c in res.candidates] == ["c1", "c2"]


def test_reranker_raises_when_passthrough_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    reranker = BiomedicalReranker(
        model_name="primary/missing",
        fallback_model_name=None,
        allow_passthrough_fallback=False,
    )

    def _fail(name: str) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(reranker, "_try_load_model", _fail)
    with pytest.raises(RuntimeError, match="Could not load any CrossEncoder"):
        reranker.rerank("query", [_cand("c1", "First", 0.03)])
