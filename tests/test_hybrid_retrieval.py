"""Unit tests for pure-Python biomedical-aware Okapi BM25 and weighted RRF."""

from __future__ import annotations

import pytest

from lmi import EmbeddingModel

from paperqa.llms import NumpyVectorStore
from paperqa.retrieval.hybrid import (
    BM25Index,
    HybridRetriever,
    biomedical_tokenize,
    reciprocal_rank_fusion,
)
from paperqa.types import Doc, Text


class _DummyEmbeddingModel(EmbeddingModel):
    """Deterministic lightweight embedding model for offline unit tests."""

    name: str = "dummy-test-embed"
    ndim: int = 2
    vectors: dict[str, list[float]] = {}

    def set_mode(self, mode: object) -> None:
        return None

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            out.append(self.vectors.get(t, [0.1] * self.ndim))
        return out


def _make_text(name: str, body: str, dockey: str | None = None, title: str = "") -> Text:
    doc = Doc(
        docname=name.split(" ")[0],
        dockey=dockey or name,
        citation=f"Citation for {name}.",
    )
    if title:
        # Doc forbids extra fields; Text allows extras, so use DocDetails when needed
        from paperqa.types import DocDetails

        doc = DocDetails(
            docname=name.split(" ")[0],
            dockey=dockey or name,
            citation=f"Citation for {name}.",
            title=title,
            fields_to_overwrite_from_metadata=set(),
        )
    return Text(text=body, name=name, doc=doc)


def test_biomedical_tokenize_preserves_identifiers() -> None:
    tokens = biomedical_tokenize(
        "Trial NCT04381936 measured IL-6 reduction at 6 mg/kg in COVID-19 patients."
    )
    assert "nct04381936" in tokens
    assert "il-6" in tokens
    assert "il" in tokens
    assert "6" in tokens
    assert "mg/kg" in tokens
    assert "covid-19" in tokens
    assert "the" not in tokens
    assert biomedical_tokenize("") == []


def test_bm25_exact_biomedical_term_beats_generic_chunk() -> None:
    chunks = [
        _make_text(
            "d1 chunk1",
            "Doxorubicin causes oxidative stress in cardiac tissue and heart failure.",
            title="Doxorubicin Cardiotoxicity",
        ),
        _make_text(
            "d2 chunk1",
            "Dexrazoxane NCT01234567 reduced subclinical cardiotoxicity in trial patients.",
            title="Dexrazoxane Clinical Trial",
        ),
        _make_text("d3 chunk1", ""),
    ]
    index = BM25Index()
    index.build(chunks)

    results, scores = index.search("NCT01234567 dexrazoxane", k=2)
    assert len(results) == 2
    assert results[0].name == "d2 chunk1"
    assert scores[0] > scores[1]
    assert scores[0] > 0.0


def test_bm25_handles_empty_corpus_and_empty_query() -> None:
    index = BM25Index()
    assert index.search("metformin", k=5) == ([], [])

    index.build([_make_text("d1", "Metformin lactic acidosis safety")])
    texts, scores = index.search("", k=5)
    assert len(texts) == 1
    assert scores == [0.0]


def test_weighted_rrf_respects_weights_and_combines_ranks() -> None:
    t_dense = _make_text("dense_top", "Semantic match for cardiac injury")
    t_bm25 = _make_text("bm25_top", "Exact identifier CYP3A4 NCT09998888")
    t_both = _make_text("both_hit", "Doxorubicin cardiotoxicity clinical trial")

    dense = [(t_dense, 0.95), (t_both, 0.88)]
    bm25 = [(t_bm25, 12.0), (t_both, 10.5)]

    fused_equal = reciprocal_rank_fusion(
        dense, bm25, rrf_k=60, dense_weight=0.5, bm25_weight=0.5
    )
    assert fused_equal[0].chunk_id == "both_hit"
    assert fused_equal[0].dense_rank == 2
    assert fused_equal[0].bm25_rank == 2
    assert fused_equal[0].rrf_score is not None

    fused_bm25_heavy = reciprocal_rank_fusion(
        dense, bm25, rrf_k=1, dense_weight=0.1, bm25_weight=0.9
    )
    assert fused_bm25_heavy[0].chunk_id == "bm25_top"

    fused_dense_heavy = reciprocal_rank_fusion(
        dense, bm25, rrf_k=1, dense_weight=0.9, bm25_weight=0.1
    )
    assert fused_dense_heavy[0].chunk_id == "dense_top"


def test_rrf_validation_errors() -> None:
    with pytest.raises(ValueError, match="rrf_k"):
        reciprocal_rank_fusion([], [], rrf_k=0)
    with pytest.raises(ValueError, match="non-negative"):
        reciprocal_rank_fusion([], [], dense_weight=-0.1)


@pytest.mark.asyncio
async def test_hybrid_retriever_end_to_end_offline() -> None:
    t1 = _make_text("docA c1", "Metformin clinical trial safety in diabetes patients")
    t2 = _make_text("docB c1", "CYP2D6 polymorphism affects hepatotoxicity NCT05551111")
    t3 = _make_text("docC c1", "General review of inflammation mechanisms")
    t1.embedding = [1.0, 0.0]
    t2.embedding = [0.2, 0.8]
    t3.embedding = [0.9, 0.1]

    store = NumpyVectorStore()
    await store.add_texts_and_embeddings([t1, t2, t3])
    emb = _DummyEmbeddingModel(vectors={"CYP2D6 NCT05551111": [1.0, 0.0]}, ndim=2)

    retriever = HybridRetriever(bm25_weight=0.65, dense_weight=0.35, rrf_k=60)
    candidates, stats = await retriever.retrieve(
        query="CYP2D6 NCT05551111",
        texts=[t1, t2, t3],
        vector_store=store,
        embedding_model=emb,  # type: ignore[arg-type]
        top_k=3,
    )
    assert candidates[0].chunk_id == "docB c1"
    assert candidates[0].bm25_rank == 1
    assert candidates[0].dense_rank == 3
    assert stats["bm25_count"] == 1.0
    assert stats["dense_count"] == 3.0
