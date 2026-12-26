"""Unit tests for biomedical evidence classification and filtering."""

from __future__ import annotations

from paperqa.retrieval.evidence_filter import EvidenceClassifier, EvidenceFilter
from paperqa.retrieval.models import EvidenceType, FilterAction, RetrievalCandidate
from paperqa.types import DocDetails, Text


def _make_candidate(
    cid: str,
    body: str,
    *,
    title: str = "",
    pub_types: list[str] | None = None,
    client_source: list[str] | None = None,
    score: float = 0.02,
    rerank_score: float | None = None,
) -> RetrievalCandidate:
    other: dict[str, object] = {}
    if pub_types:
        other["pub_types"] = pub_types
    if client_source:
        other["client_source"] = client_source
    doc = DocDetails(
        docname=cid,
        dockey=cid,
        title=title or cid,
        citation=f"{title or cid}.",
        other=other,
        fields_to_overwrite_from_metadata=set(),
    )
    txt = Text(text=body, name=cid, doc=doc)
    return RetrievalCandidate(
        text=txt,
        chunk_id=cid,
        docname=cid,
        dockey=cid,
        citation=doc.citation,
        rrf_score=score,
        rerank_score=rerank_score,
        final_score=rerank_score if rerank_score is not None else score,
    )


def test_classifies_clinicaltrials_gov_metadata_directly() -> None:
    cand = _make_candidate(
        "NCT04381936",
        "Brief summary text without obvious keywords.",
        client_source=["clinicaltrials.gov"],
    )
    ev = EvidenceClassifier().classify(cand.text)
    assert ev.evidence_type == EvidenceType.HUMAN_CLINICAL_TRIAL
    assert ev.confidence >= 0.95
    assert ev.source == "metadata:clinicaltrials.gov"


def test_distinguishes_human_animal_preclinical_and_unknown() -> None:
    clf = EvidenceClassifier()

    human = _make_candidate(
        "h1",
        "In this multicenter double-blind randomized controlled trial (NCT01234567), "
        "600 hospitalized patients were randomly assigned. Previous studies in mice "
        "suggested benefit.",
        title="Phase 3 randomized controlled trial of dexamethasone",
        pub_types=["Randomized Controlled Trial"],
    )
    animal = _make_candidate(
        "a1",
        "Male C57BL/6 mice were administered acetaminophen by oral gavage and "
        "euthanized 24 hours later under IACUC approval.",
        title="Acetaminophen hepatotoxicity in C57BL/6 mice",
    )
    preclinical = _make_candidate(
        "p1",
        "HepG2 cells and hiPSC-derived cardiomyocytes were cultured in vitro and "
        "assessed for cell viability by MTT assay and LDH release (IC50 = 12 uM).",
        title="In vitro doxorubicin cardiotoxicity in hiPSC-CM",
    )
    unknown = _make_candidate(
        "u1",
        "Table of abbreviations and supplementary figure captions.",
        title="Supplementary Appendix",
    )

    assert clf.classify(human.text).evidence_type == EvidenceType.HUMAN_CLINICAL_TRIAL
    assert clf.classify(animal.text).evidence_type == EvidenceType.ANIMAL_STUDY
    assert clf.classify(preclinical.text).evidence_type == EvidenceType.PRECLINICAL
    assert clf.classify(unknown.text).evidence_type == EvidenceType.UNKNOWN


def test_human_trial_not_misclassified_by_background_mouse_mention() -> None:
    cand = _make_candidate(
        "h_bg",
        "Previous studies in mice demonstrated reduced inflammation. "
        "Animal data suggest safety. In our Phase II randomized controlled trial, "
        "enrolled patients received placebo or active drug with informed consent.",
        title="Randomized trial of metformin in adults",
    )
    ev = EvidenceClassifier().classify(cand.text)
    assert ev.evidence_type == EvidenceType.HUMAN_CLINICAL_TRIAL
    assert ev.notes  # Background discount note recorded


def test_prioritize_mode_boosts_human_without_dropping_other_evidence() -> None:
    animal = _make_candidate(
        "a1",
        "C57BL/6 mice received intraperitoneal doxorubicin and were sacrificed.",
        title="Doxorubicin cardiotoxicity in mice",
        score=0.025,
    )
    preclinical = _make_candidate(
        "p1",
        "H9c2 cardiomyocytes treated in vitro showed cytotoxicity via MTT assay.",
        title="In vitro doxorubicin cytotoxicity",
        score=0.024,
    )
    human = _make_candidate(
        "h1",
        "Randomized controlled trial NCT02223333 enrolled patients with informed consent.",
        title="Phase 3 trial of dexrazoxane cardioprotection",
        pub_types=["Randomized Controlled Trial"],
        score=0.021,
    )
    unknown = _make_candidate(
        "u1",
        "General editorial note.",
        title="Editorial Note",
        score=0.015,
    )

    kept, excluded, meta = EvidenceFilter(mode="prioritize").apply(
        [animal, preclinical, human, unknown]
    )
    assert excluded == []
    assert len(kept) == 4
    assert kept[0].chunk_id == "h1"
    assert kept[0].filter_decision is not None
    assert kept[0].filter_decision.action == FilterAction.PRIORITIZED
    assert any(
        c.filter_decision and c.filter_decision.action == FilterAction.DEMOTED
        for c in kept
    )
    assert any(
        c.filter_decision and c.filter_decision.action == FilterAction.RETAINED
        for c in kept
    )
    assert meta["evidence_counts"][EvidenceType.HUMAN_CLINICAL_TRIAL.value] == 1


def test_strict_human_mode_safe_fallback_when_no_human_trials() -> None:
    animal = _make_candidate(
        "a1",
        "Sprague-Dawley rats were treated by oral gavage under IACUC protocol.",
        title="Metformin pharmacokinetics in rats",
        score=0.03,
    )
    kept, excluded, _ = EvidenceFilter(mode="strict_human", min_retained=1).apply(
        [animal]
    )
    assert len(kept) == 1
    assert excluded == []
    assert kept[0].filter_decision is not None
    assert kept[0].filter_decision.action == FilterAction.RETAINED
    assert "only 0 human trial" in kept[0].filter_decision.reason
