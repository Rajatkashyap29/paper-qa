"""Orchestrator combining hybrid retrieval, reranking, and evidence filtering."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from lmi import EmbeddingModel

from paperqa.llms import VectorStore
from paperqa.types import Text

from .evidence_filter import EvidenceClassifier, EvidenceFilter
from .hybrid import HybridRetriever
from .models import EvidenceType, RetrievalCandidate, RetrievalTrace
from .reranker import BiomedicalReranker

if TYPE_CHECKING:
    from paperqa.settings import RetrievalSettings


class BiomedicalRetrievalPipeline:
    """Three-stage opt-in biomedical retrieval pipeline.

    Stage 1: Hybrid retrieval (dense VectorStore + Okapi BM25 + weighted RRF)
    Stage 2: Biomedical CrossEncoder reranking (MedCPT primary + fallback)
    Stage 3: Evidence classification and prioritization (human trial > unknown > preclinical > animal)
    """

    def __init__(
        self,
        *,
        hybrid_retriever: HybridRetriever | None = None,
        reranker: BiomedicalReranker | None = None,
        evidence_filter: EvidenceFilter | None = None,
        enable_hybrid: bool = True,
        enable_reranking: bool = True,
        enable_evidence_filter: bool = True,
        hybrid_top_k: int = 20,
        rerank_top_k: int = 15,
    ) -> None:
        self.hybrid_retriever = hybrid_retriever or HybridRetriever()
        self.reranker = reranker
        self.evidence_filter = evidence_filter or EvidenceFilter()
        self.enable_hybrid = enable_hybrid
        self.enable_reranking = enable_reranking
        self.enable_evidence_filter = enable_evidence_filter
        self.hybrid_top_k = hybrid_top_k
        self.rerank_top_k = rerank_top_k

    @classmethod
    def from_settings(cls, cfg: RetrievalSettings) -> BiomedicalRetrievalPipeline:
        """Build a configured pipeline instance from ``Settings.retrieval``."""
        hybrid = HybridRetriever(
            bm25_weight=cfg.bm25_weight,
            dense_weight=cfg.dense_weight,
            rrf_k=cfg.rrf_k,
            bm25_k1=cfg.bm25_k1,
            bm25_b=cfg.bm25_b,
        )
        reranker = (
            BiomedicalReranker(
                model_name=cfg.reranker_model,
                fallback_model_name=cfg.reranker_fallback_model,
                device=cfg.reranker_device,
                batch_size=cfg.reranker_batch_size,
                max_length=cfg.reranker_max_length,
                local_files_only=cfg.reranker_local_files_only,
                allow_passthrough_fallback=cfg.reranker_allow_passthrough_fallback,
            )
            if cfg.enable_reranking
            else None
        )
        multipliers = {
            EvidenceType.HUMAN_CLINICAL_TRIAL: cfg.human_trial_boost,
            EvidenceType.UNKNOWN: cfg.unknown_multiplier,
            EvidenceType.PRECLINICAL: cfg.preclinical_multiplier,
            EvidenceType.ANIMAL_STUDY: cfg.animal_study_multiplier,
        }
        logit_bonuses = {
            EvidenceType.HUMAN_CLINICAL_TRIAL: cfg.human_trial_logit_bonus,
            EvidenceType.UNKNOWN: 0.0,
            EvidenceType.PRECLINICAL: cfg.preclinical_logit_penalty,
            EvidenceType.ANIMAL_STUDY: cfg.animal_study_logit_penalty,
        }
        evidence_filter = EvidenceFilter(
            mode=cfg.evidence_filter_mode,
            classifier=EvidenceClassifier(min_confidence=cfg.evidence_min_confidence),
            multipliers=multipliers,
            logit_bonuses=logit_bonuses,
            min_retained=cfg.evidence_min_retained,
            use_doc_overview=cfg.evidence_use_doc_overview,
        )
        return cls(
            hybrid_retriever=hybrid,
            reranker=reranker,
            evidence_filter=evidence_filter,
            enable_hybrid=cfg.enable_hybrid,
            enable_reranking=cfg.enable_reranking,
            enable_evidence_filter=cfg.enable_evidence_filter,
            hybrid_top_k=cfg.hybrid_top_k,
            rerank_top_k=cfg.rerank_top_k,
        )

    async def run(
        self,
        *,
        query: str,
        k: int,
        texts: Sequence[Text],
        vector_store: VectorStore,
        embedding_model: EmbeddingModel,
        deleted_dockeys: set[str] | None = None,
    ) -> RetrievalTrace:
        """Run configured pipeline stages and return a complete ``RetrievalTrace``."""
        t_total = time.perf_counter()
        deleted = deleted_dockeys or set()
        active_texts = [t for t in texts if str(t.doc.dockey) not in deleted]
        stage1_k = max(k, self.hybrid_top_k)

        if not active_texts or k <= 0:
            return RetrievalTrace(
                query=query,
                mode=self._mode_name(),
                total_corpus_chunks=len(active_texts),
                latency_ms_total=(time.perf_counter() - t_total) * 1000.0,
            )

        # Stage 1: Hybrid retrieval (or dense-only when enable_hybrid=False)
        if self.enable_hybrid:
            candidates, s1_stats = await self.hybrid_retriever.retrieve(
                query=query,
                texts=active_texts,
                vector_store=vector_store,
                embedding_model=embedding_model,
                top_k=stage1_k,
                deleted_dockeys=deleted,
            )
            dense_ms = s1_stats["dense_ms"]
            bm25_ms = s1_stats["bm25_ms"]
            fusion_ms = s1_stats["fusion_ms"]
            dense_count = int(s1_stats["dense_count"])
            bm25_count = int(s1_stats["bm25_count"])
        else:
            t0 = time.perf_counter()
            raw_texts, raw_scores = await vector_store.similarity_search(
                query, stage1_k + len(deleted), embedding_model
            )
            dense_ms = (time.perf_counter() - t0) * 1000.0
            bm25_ms = 0.0
            fusion_ms = 0.0
            candidates = []
            for rank, (txt, sc) in enumerate(
                zip(raw_texts, raw_scores, strict=True), start=1
            ):
                if not isinstance(txt, Text) or str(txt.doc.dockey) in deleted:
                    continue
                candidates.append(
                    RetrievalCandidate(
                        text=txt,
                        chunk_id=txt.name,
                        docname=txt.doc.docname,
                        dockey=str(txt.doc.dockey),
                        citation=txt.doc.formatted_citation,
                        dense_score=float(sc),
                        dense_rank=rank,
                        final_score=float(sc),
                        final_rank=rank,
                    )
                )
                if len(candidates) >= stage1_k:
                    break
            dense_count = len(candidates)
            bm25_count = 0

        fused_count = len(candidates)

        # Stage 2: CrossEncoder reranking
        rerank_ms = 0.0
        reranked_count = 0
        reranker_model_used: str | None = None
        reranker_fallback_used = False
        reranker_warning: str | None = None

        if self.enable_reranking and self.reranker is not None and candidates:
            rr_res = self.reranker.rerank(
                query,
                candidates,
                top_n=max(k, self.rerank_top_k),
            )
            candidates = rr_res.candidates
            rerank_ms = rr_res.latency_ms
            reranked_count = len(candidates)
            reranker_model_used = rr_res.model_used
            reranker_fallback_used = rr_res.fallback_used
            reranker_warning = rr_res.warning

        # Stage 3: Evidence classification & filtering
        filter_ms = 0.0
        filtered_out: list[RetrievalCandidate] = []
        filter_summary: dict[str, int] = {}
        evidence_counts: dict[str, int] = {}

        if self.enable_evidence_filter and candidates:
            candidates, filtered_out, f_meta = self.evidence_filter.apply(
                candidates,
                corpus_texts=active_texts,
                top_k=k,
            )
            filter_ms = float(f_meta["latency_ms"])
            filter_summary = dict(f_meta["filter_summary"])
            evidence_counts = dict(f_meta["evidence_counts"])
        else:
            candidates = candidates[:k]
            for rank, cand in enumerate(candidates, start=1):
                cand.final_rank = rank

        total_ms = (time.perf_counter() - t_total) * 1000.0
        return RetrievalTrace(
            query=query,
            mode=self._mode_name(),
            total_corpus_chunks=len(active_texts),
            dense_candidates=dense_count,
            bm25_candidates=bm25_count,
            fused_candidates=fused_count,
            reranked_candidates=reranked_count,
            returned_candidates=len(candidates),
            excluded_candidates=len(filtered_out),
            reranker_model_used=reranker_model_used,
            reranker_fallback_used=reranker_fallback_used,
            reranker_warning=reranker_warning,
            latency_ms_total=total_ms,
            latency_ms_dense=dense_ms,
            latency_ms_bm25=bm25_ms,
            latency_ms_fusion=fusion_ms,
            latency_ms_rerank=rerank_ms,
            latency_ms_filter=filter_ms,
            filter_summary=filter_summary,
            evidence_counts=evidence_counts,
            candidates=candidates,
            filtered_out=filtered_out,
        )

    def _mode_name(self) -> str:
        parts = ["hybrid" if self.enable_hybrid else "dense"]
        if self.enable_reranking:
            parts.append("rerank")
        if self.enable_evidence_filter:
            parts.append("evidence_filter")
        return "_".join(parts)

    @staticmethod
    def attach_metadata_to_text(candidate: RetrievalCandidate) -> Text:
        """Return a copied ``Text`` with hashable retrieval and evidence metadata.

        All extras attached to ``Text`` must remain hashable because PaperQA
        hashes ``Text`` instances inside ``VectorStore`` and ``aget_evidence``.
        """
        import json

        extra: dict[str, Any] = dict(candidate.text.model_extra or {})
        meta_dict: dict[str, Any] = {
            "dense_score": candidate.dense_score,
            "dense_rank": candidate.dense_rank,
            "bm25_score": candidate.bm25_score,
            "bm25_rank": candidate.bm25_rank,
            "rrf_score": candidate.rrf_score,
            "rrf_rank": candidate.rrf_rank,
            "rerank_score": candidate.rerank_score,
            "rerank_rank": candidate.rerank_rank,
            "rerank_model": candidate.rerank_model,
            "evidence_type": candidate.evidence.evidence_type.value,
            "evidence_confidence": candidate.evidence.confidence,
            "evidence_source": candidate.evidence.source,
            "matched_signals": candidate.evidence.matched_signals,
            "filter_action": (
                candidate.filter_decision.action.value
                if candidate.filter_decision
                else None
            ),
            "filter_reason": (
                candidate.filter_decision.reason if candidate.filter_decision else None
            ),
            "final_score": candidate.final_score,
            "final_rank": candidate.final_rank,
        }
        # Scalar fields + JSON blob stay strictly hashable
        extra["evidence_type"] = candidate.evidence.evidence_type.value
        extra["evidence_confidence"] = candidate.evidence.confidence
        extra["filter_action"] = (
            candidate.filter_decision.action.value if candidate.filter_decision else ""
        )
        extra["retrieval_final_score"] = candidate.final_score
        extra["retrieval_metadata_json"] = json.dumps(meta_dict, sort_keys=True)
        return Text(
            text=candidate.text.text,
            name=candidate.text.name,
            media=candidate.text.media,
            doc=candidate.text.doc,
            embedding=candidate.text.embedding,
            **extra,
        )
