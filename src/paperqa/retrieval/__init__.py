"""Biomedical retrieval upgrade package for PaperQA2.

Provides modular, opt-in components:
- Pure-Python biomedical-aware Okapi BM25 + weighted Reciprocal Rank Fusion (RRF)
- Biomedical CrossEncoder reranking (``ncbi/MedCPT-Cross-Encoder`` with fallback)
- Evidence classification and prioritization (human clinical trial > unknown > preclinical > animal)
"""

from .evidence_filter import (
    DEFAULT_EVIDENCE_LOGIT_BONUS,
    DEFAULT_EVIDENCE_MULTIPLIERS,
    EvidenceClassifier,
    EvidenceFilter,
)
from .hybrid import BM25Index, HybridRetriever, biomedical_tokenize, reciprocal_rank_fusion
from .models import (
    EvidenceClassification,
    EvidenceType,
    FilterAction,
    FilterDecision,
    RetrievalCandidate,
    RetrievalTrace,
)
from .pipeline import BiomedicalRetrievalPipeline
from .reranker import (
    DEFAULT_FALLBACK_RERANKER_MODEL,
    DEFAULT_RERANKER_MODEL,
    BiomedicalReranker,
    RerankResult,
)

__all__ = [
    "BM25Index",
    "BiomedicalReranker",
    "BiomedicalRetrievalPipeline",
    "DEFAULT_EVIDENCE_LOGIT_BONUS",
    "DEFAULT_EVIDENCE_MULTIPLIERS",
    "DEFAULT_FALLBACK_RERANKER_MODEL",
    "DEFAULT_RERANKER_MODEL",
    "EvidenceClassification",
    "EvidenceClassifier",
    "EvidenceFilter",
    "EvidenceType",
    "FilterAction",
    "FilterDecision",
    "HybridRetriever",
    "RerankResult",
    "RetrievalCandidate",
    "RetrievalTrace",
    "biomedical_tokenize",
    "reciprocal_rank_fusion",
]
