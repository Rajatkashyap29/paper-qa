"""Pydantic request and response schemas for the PaperQA biomedical API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str = "ok"
    paperqa_version: str
    documents_count: int
    chunks_count: int
    storage_dir: str
    embedding_model: str
    retrieval_enabled: bool
    reranker_model: str
    reranker_loaded_model: str | None = None
    reranker_fallback_used: bool = False
    llm_configured: bool
    llm_model: str


class DocumentInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    docname: str
    dockey: str
    title: str | None = None
    doi: str | None = None
    year: str | int | None = None
    journal: str | None = None
    citation: str
    chunk_count: int
    evidence_type: str = "unknown"
    evidence_confidence: float = 0.0
    file_location: str | None = None


class IngestDirectoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directory: str = Field(..., min_length=1, description="Path to directory of documents.")
    manifest_csv: str | None = Field(
        default=None,
        description="Optional path to manifest CSV containing title/doi/year/authors.",
    )
    max_files: int = Field(default=50, ge=1, le=500)


class IngestResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ingested: list[str]
    skipped: list[str]
    errors: list[dict[str, str]]
    total_documents: int
    total_chunks: int
    latency_ms: float


class RetrievalOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["baseline_mmr", "upgraded"] = "upgraded"
    top_k: int = Field(default=5, ge=1, le=50)
    enable_hybrid: bool = True
    bm25_weight: float = Field(default=0.5, ge=0.0, le=10.0)
    dense_weight: float = Field(default=0.5, ge=0.0, le=10.0)
    rrf_k: int = Field(default=60, ge=1, le=500)
    hybrid_top_k: int = Field(default=20, ge=1, le=100)
    enable_reranking: bool = True
    rerank_top_k: int = Field(default=15, ge=1, le=100)
    enable_evidence_filter: bool = True
    evidence_filter_mode: Literal["prioritize", "strict_human"] = "prioritize"
    human_trial_boost: float = Field(default=1.35, gt=0.0, le=5.0)


class RetrieveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=2, max_length=2000)
    options: RetrievalOptions = Field(default_factory=RetrievalOptions)


class SourceDocumentDetails(BaseModel):
    model_config = ConfigDict(extra="forbid")

    docname: str
    dockey: str
    title: str | None = None
    doi: str | None = None
    authors: list[str] | None = None
    year: str | int | None = None
    journal: str | None = None
    citation: str


class EvidenceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rank: int
    chunk_id: str
    snippet: str
    source: SourceDocumentDetails
    evidence_type: str
    evidence_confidence: float
    evidence_source: str
    matched_signals: list[str] = Field(default_factory=list)
    filter_action: str | None = None
    filter_reason: str | None = None
    priority_multiplier: float = 1.0
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    rrf_rank: int | None = None
    rerank_score: float | None = None
    rerank_rank: int | None = None
    rerank_model: str | None = None
    final_score: float


class LatencyBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_ms: float
    dense_ms: float = 0.0
    bm25_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    filter_ms: float = 0.0
    generation_ms: float = 0.0


class RetrieveResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    mode: str
    total_corpus_chunks: int
    dense_candidates: int
    bm25_candidates: int
    fused_candidates: int
    reranked_candidates: int
    returned_candidates: int
    excluded_candidates: int
    reranker_model_used: str | None = None
    reranker_fallback_used: bool = False
    reranker_warning: str | None = None
    evidence_counts: dict[str, int] = Field(default_factory=dict)
    filter_summary: dict[str, int] = Field(default_factory=dict)
    latency: LatencyBreakdown
    results: list[EvidenceItem]
    filtered_out: list[EvidenceItem] = Field(default_factory=list)


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=2, max_length=2000)
    generate_answer: bool = Field(
        default=True,
        description="Attempt LLM answer generation when credentials are configured.",
    )
    options: RetrievalOptions = Field(default_factory=RetrievalOptions)


class QueryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    mode: str
    answer_status: Literal["generated", "retrieval_only_no_llm", "skipped_by_request"]
    answer: str | None = None
    formatted_answer: str | None = None
    citations: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem]
    filtered_out: list[EvidenceItem] = Field(default_factory=list)
    evidence_counts: dict[str, int] = Field(default_factory=dict)
    filter_summary: dict[str, int] = Field(default_factory=dict)
    reranker_model_used: str | None = None
    reranker_fallback_used: bool = False
    warnings: list[str] = Field(default_factory=list)
    latency: LatencyBreakdown
    token_counts: dict[str, Any] = Field(default_factory=dict)
    cost_usd: float = 0.0
