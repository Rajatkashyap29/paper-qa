"""Biomedical CrossEncoder reranking with configurable fallback handling.

Primary model: ``ncbi/MedCPT-Cross-Encoder`` (~109M params, PubMedBERT-based,
trained on PubMed query-article click logs; well-suited for biomedical relevance
and feasible on CPU compared to larger 560M+ rerankers such as BAAI/bge-reranker-large).

Fallback model: ``cross-encoder/ms-marco-MiniLM-L-6-v2`` (typically small and
fast on CPU; locally cached in this environment). If neither model can be loaded,
the reranker gracefully preserves Stage 1 hybrid RRF ordering and records a
clear warning rather than crashing the retrieval pipeline.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .models import RetrievalCandidate

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = "ncbi/MedCPT-Cross-Encoder"
DEFAULT_FALLBACK_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass
class RerankResult:
    """Output of a reranking call, including fallback provenance and latency."""

    candidates: list[RetrievalCandidate]
    model_used: str | None
    fallback_used: bool
    warning: str | None
    latency_ms: float


class BiomedicalReranker:
    """Lazy-loading CrossEncoder reranker with safe fallback and score preservation."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        fallback_model_name: str | None = DEFAULT_FALLBACK_RERANKER_MODEL,
        *,
        device: str | None = None,
        batch_size: int = 8,
        max_length: int = 512,
        local_files_only: bool = False,
        allow_passthrough_fallback: bool = True,
    ) -> None:
        self.model_name = model_name
        self.fallback_model_name = fallback_model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.local_files_only = local_files_only
        self.allow_passthrough_fallback = allow_passthrough_fallback

        self._model: Any = None
        self._loaded_model_name: str | None = None
        self._fallback_used: bool = False
        self._load_error: str | None = None
        self._load_attempted: bool = False

    @property
    def loaded_model_name(self) -> str | None:
        return self._loaded_model_name

    @property
    def fallback_used(self) -> bool:
        return self._fallback_used

    def _try_load_model(self, name: str) -> Any:
        from sentence_transformers import CrossEncoder

        kwargs: dict[str, Any] = {"max_length": self.max_length}
        if self.device:
            kwargs["device"] = self.device
        if self.local_files_only:
            kwargs["local_files_only"] = True
        return CrossEncoder(name, **kwargs)

    def load(self) -> bool:
        """Load the primary CrossEncoder model, falling back if configured.

        Returns:
            True if a model is loaded and ready; False if passthrough fallback is active.

        Raises:
            RuntimeError: If loading fails and ``allow_passthrough_fallback`` is False.
        """
        if self._model is not None:
            return True
        if self._load_attempted and self.allow_passthrough_fallback:
            return False

        self._load_attempted = True
        errors: list[str] = []

        # Attempt primary biomedical model
        try:
            logger.info("Loading primary biomedical reranker: %s", self.model_name)
            self._model = self._try_load_model(self.model_name)
            self._loaded_model_name = self.model_name
            self._fallback_used = False
            self._load_error = None
            return True
        except Exception as exc:
            msg = f"Primary reranker '{self.model_name}' failed to load: {exc}"
            logger.warning(msg)
            errors.append(msg)

        # Attempt fallback model (e.g., locally cached ms-marco-MiniLM-L-6-v2)
        if self.fallback_model_name and self.fallback_model_name != self.model_name:
            try:
                logger.info(
                    "Falling back to secondary reranker: %s",
                    self.fallback_model_name,
                )
                self._model = self._try_load_model(self.fallback_model_name)
                self._loaded_model_name = self.fallback_model_name
                self._fallback_used = True
                self._load_error = errors[0]
                return True
            except Exception as exc:
                msg = (
                    f"Fallback reranker '{self.fallback_model_name}' "
                    f"failed to load: {exc}"
                )
                logger.warning(msg)
                errors.append(msg)

        self._load_error = " | ".join(errors)
        if not self.allow_passthrough_fallback:
            raise RuntimeError(
                f"Could not load any CrossEncoder reranker: {self._load_error}"
            )
        return False

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalCandidate],
        *,
        top_n: int | None = None,
    ) -> RerankResult:
        """Rerank retrieved candidates against ``query`` while preserving metadata.

        Args:
            query: User biomedical query.
            candidates: Stage-1 retrieved candidate passages.
            top_n: Optional maximum number of candidates to return after reranking.

        Returns:
            ``RerankResult`` with reranked candidates, model used, warning, and latency.
        """
        t0 = time.perf_counter()
        items = list(candidates)
        if not items:
            return RerankResult(
                candidates=[],
                model_used=self._loaded_model_name,
                fallback_used=self._fallback_used,
                warning=self._load_error,
                latency_ms=0.0,
            )

        ready = self.load()
        if not ready or self._model is None:
            # Safe pass-through preserving Stage 1 scores and ordering
            output = items[:top_n] if top_n is not None else items
            return RerankResult(
                candidates=output,
                model_used=None,
                fallback_used=True,
                warning=(
                    f"Reranker unavailable; preserving hybrid retrieval order. "
                    f"Details: {self._load_error}"
                ),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        pairs = [(query, c.text.text) for c in items]
        raw_scores = self._model.predict(pairs, batch_size=self.batch_size)
        scores = [float(s) for s in raw_scores]

        for cand, score in zip(items, scores, strict=True):
            cand.rerank_score = score
            cand.rerank_model = self._loaded_model_name
            cand.final_score = score

        ranked = sorted(
            items,
            key=lambda c: (
                -(c.rerank_score if c.rerank_score is not None else float("-inf")),
                -(c.rrf_score if c.rrf_score is not None else 0.0),
                c.chunk_id,
            ),
        )
        for rank, cand in enumerate(ranked, start=1):
            cand.rerank_rank = rank
            cand.final_rank = rank

        output = ranked[:top_n] if top_n is not None else ranked
        return RerankResult(
            candidates=output,
            model_used=self._loaded_model_name,
            fallback_used=self._fallback_used,
            warning=self._load_error,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
