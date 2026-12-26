"""Data models for PaperQA biomedical retrieval, reranking, and evidence filtering."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from paperqa.types import Text


class EvidenceType(StrEnum):
    """Category of biomedical evidence for a document or passage."""

    HUMAN_CLINICAL_TRIAL = "human_clinical_trial"
    PRECLINICAL = "preclinical"
    ANIMAL_STUDY = "animal_study"
    UNKNOWN = "unknown"


class FilterAction(StrEnum):
    """Explicit decision recorded for each candidate during evidence filtering."""

    PRIORITIZED = "prioritized"
    RETAINED = "retained"
    DEMOTED = "demoted"
    EXCLUDED = "excluded"


class EvidenceClassification(BaseModel):
    """Structured result of classifying a passage/document's evidence type."""

    model_config = ConfigDict(extra="forbid")

    evidence_type: EvidenceType = EvidenceType.UNKNOWN
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source: str = Field(
        default="none",
        description=(
            "Primary signal source used for classification "
            "(e.g., 'metadata:clinicaltrials.gov', 'metadata:pub_types', "
            "'title+metadata', 'text_signals', 'fallback_unknown')."
        ),
    )
    scores_by_type: dict[str, float] = Field(default_factory=dict)
    matched_signals: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class FilterDecision(BaseModel):
    """Traceable filtering/prioritization decision for a candidate passage."""

    model_config = ConfigDict(extra="forbid")

    action: FilterAction
    reason: str
    priority_multiplier: float = 1.0
    pre_filter_score: float = 0.0
    post_filter_score: float = 0.0
    pre_filter_rank: int | None = None
    post_filter_rank: int | None = None


class RetrievalCandidate(BaseModel):
    """A retrieved passage carrying full scoring, ranking, and evidence provenance."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    text: Text
    chunk_id: str = Field(description="Stable identifier for this chunk (typically text.name).")
    docname: str
    dockey: str
    citation: str

    # Stage 1: Hybrid retrieval (BM25 + dense + weighted RRF)
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    rrf_rank: int | None = None

    # Stage 2: Cross-encoder reranking
    rerank_score: float | None = None
    rerank_rank: int | None = None
    rerank_model: str | None = None

    # Stage 3: Evidence classification & filtering
    evidence: EvidenceClassification = Field(default_factory=EvidenceClassification)
    filter_decision: FilterDecision | None = None

    # Unified final score & rank
    final_score: float = 0.0
    final_rank: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize candidate metadata and scores without heavy embeddings."""
        return {
            "chunk_id": self.chunk_id,
            "docname": self.docname,
            "dockey": self.dockey,
            "citation": self.citation,
            "snippet": self.text.text[:500],
            "dense_score": self.dense_score,
            "dense_rank": self.dense_rank,
            "bm25_score": self.bm25_score,
            "bm25_rank": self.bm25_rank,
            "rrf_score": self.rrf_score,
            "rrf_rank": self.rrf_rank,
            "rerank_score": self.rerank_score,
            "rerank_rank": self.rerank_rank,
            "rerank_model": self.rerank_model,
            "evidence_type": self.evidence.evidence_type.value,
            "evidence_confidence": self.evidence.confidence,
            "evidence_source": self.evidence.source,
            "matched_signals": self.evidence.matched_signals,
            "filter_action": (
                self.filter_decision.action.value if self.filter_decision else None
            ),
            "filter_reason": self.filter_decision.reason if self.filter_decision else None,
            "priority_multiplier": (
                self.filter_decision.priority_multiplier if self.filter_decision else 1.0
            ),
            "final_score": self.final_score,
            "final_rank": self.final_rank,
            "metadata": self.metadata,
        }


class RetrievalTrace(BaseModel):
    """Per-query execution trace across all retrieval pipeline stages."""

    model_config = ConfigDict(extra="forbid")

    query: str
    mode: str = "hybrid_rerank_filtered"
    total_corpus_chunks: int = 0
    dense_candidates: int = 0
    bm25_candidates: int = 0
    fused_candidates: int = 0
    reranked_candidates: int = 0
    returned_candidates: int = 0
    excluded_candidates: int = 0

    reranker_model_used: str | None = None
    reranker_fallback_used: bool = False
    reranker_warning: str | None = None

    latency_ms_total: float = 0.0
    latency_ms_dense: float = 0.0
    latency_ms_bm25: float = 0.0
    latency_ms_fusion: float = 0.0
    latency_ms_rerank: float = 0.0
    latency_ms_filter: float = 0.0

    filter_summary: dict[str, int] = Field(default_factory=dict)
    evidence_counts: dict[str, int] = Field(default_factory=dict)
    candidates: list[RetrievalCandidate] = Field(default_factory=list)
    filtered_out: list[RetrievalCandidate] = Field(default_factory=list)
