"""Integration tests for opt-in retrieval pipeline hook inside Docs."""

from __future__ import annotations

from io import BytesIO

import pytest
from lmi import EmbeddingModel

from paperqa.docs import Docs
from paperqa.retrieval import BiomedicalRetrievalPipeline
from paperqa.settings import RetrievalSettings, Settings
from paperqa.types import DocDetails, Text


class _DeterministicEmbedder(EmbeddingModel):
    name: str = "deterministic-embed"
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
                    1.0 if "mice" in tl or "mouse" in tl else 0.1,
                    1.0 if "trial" in tl or "patient" in tl else 0.1,
                ]
            )
        return out


@pytest.mark.asyncio
async def test_docs_default_keeps_baseline_mmr_mode() -> None:
    docs = Docs()
    d1 = DocDetails(
        docname="animal_doxo",
        dockey="a1",
        title="Doxorubicin cardiotoxicity in mice",
        citation="Smith (2022). Doxorubicin cardiotoxicity in mice.",
        fields_to_overwrite_from_metadata=set(),
    )
    t1 = Text(
        text="C57BL/6 mice received intraperitoneal doxorubicin and developed cardiotoxicity.",
        name="animal_doxo p1",
        doc=d1,
    )
    emb = _DeterministicEmbedder()
    await docs.aadd_texts([t1], d1, embedding_model=emb)

    settings = Settings(retrieval=RetrievalSettings(enabled=False))
    trace = await docs.retrieve_candidates("doxorubicin cardiotoxicity", k=1, settings=settings, embedding_model=emb)
    assert trace.mode == "baseline_mmr"
    assert len(trace.candidates) == 1
    assert trace.candidates[0].bm25_score is None
    assert trace.candidates[0].rerank_score is None


@pytest.mark.asyncio
async def test_docs_upgraded_mode_returns_hashable_texts_and_prioritizes_human() -> None:
    docs = Docs()
    d_animal = DocDetails(
        docname="animal_doxo",
        dockey="a1",
        title="Doxorubicin cardiotoxicity in C57BL/6 mice",
        citation="Animal (2021). Doxorubicin cardiotoxicity in C57BL/6 mice.",
        fields_to_overwrite_from_metadata=set(),
    )
    d_human = DocDetails(
        docname="human_doxo",
        dockey="h1",
        title="Randomized controlled trial of dexrazoxane for doxorubicin cardiotoxicity",
        citation="Human (2023). Randomized controlled trial of dexrazoxane.",
        other={"pub_types": ["Randomized Controlled Trial"]},
        fields_to_overwrite_from_metadata=set(),
    )
    t_animal = Text(
        text="Male C57BL/6 mice were injected intraperitoneally with doxorubicin and euthanized under IACUC protocol.",
        name="animal_doxo p1",
        doc=d_animal,
    )
    t_human = Text(
        text="In this double-blind randomized controlled trial (NCT04445555), patients received doxorubicin with dexrazoxane.",
        name="human_doxo p1",
        doc=d_human,
    )
    emb = _DeterministicEmbedder()
    await docs.aadd_texts([t_animal], d_animal, embedding_model=emb)
    await docs.aadd_texts([t_human], d_human, embedding_model=emb)

    settings = Settings(
        retrieval=RetrievalSettings(
            enabled=True,
            enable_hybrid=True,
            enable_reranking=False,
            enable_evidence_filter=True,
            human_trial_boost=1.4,
        )
    )
    results = await docs.retrieve_texts(
        "doxorubicin cardiotoxicity", k=2, settings=settings, embedding_model=emb
    )
    assert len(results) == 2
    assert results[0].doc.docname == "human_doxo"
    assert results[0].model_extra is not None
    assert results[0].model_extra["evidence_type"] == "human_clinical_trial"
    # Ensure Text remains strictly hashable for VectorStore and aget_evidence
    assert isinstance(hash(results[0]), int)
    assert isinstance(hash(results[1]), int)


@pytest.mark.asyncio
async def test_aadd_file_windows_safe_temp_file() -> None:
    """Verify Docs.aadd_file closes temp file before re-opening on Windows."""
    docs = Docs()
    emb = _DeterministicEmbedder()
    payload = b"Metformin safety was evaluated in a randomized clinical trial of 120 patients with type 2 diabetes."
    settings = Settings(parsing={"use_doc_details": False, "multimodal": False})
    docname = await docs.aadd_file(
        BytesIO(payload),
        citation="Test (2024). Metformin safety trial.",
        docname="metformin_test",
        settings=settings,
        embedding_model=emb,
    )
    assert docname == "metformin_test"
    assert len(docs.texts) == 1
    assert isinstance(BiomedicalRetrievalPipeline.from_settings(settings.retrieval), BiomedicalRetrievalPipeline)
