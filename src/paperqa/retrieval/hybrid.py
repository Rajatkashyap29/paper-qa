"""Pure-Python biomedical-aware Okapi BM25 and weighted Reciprocal Rank Fusion (RRF).

PaperQA's upstream `lmi.SparseEmbeddingModel` uses a 256-bucket modulo hash of
term frequencies without IDF or length normalization. This module provides a
true Okapi BM25 scorer with a tokenizer tailored for biomedical identifiers
(e.g., NCT IDs, cytokine/gene symbols like IL-6 or CYP3A4, units like mg/kg,
disease terms like COVID-19) and combines lexical and dense rankings using
weighted Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from collections.abc import Sequence

from lmi import EmbeddingModel

from paperqa.llms import VectorStore
from paperqa.types import Text

from .models import RetrievalCandidate

# Matches biomedical tokens while keeping meaningful internal hyphens/slashes
# such as IL-6, COVID-19, CYP3A4, NCT01234567, mg/kg, Phase-3, 5-FU, TNF-alpha.
_BIOMED_TOKEN_RE = re.compile(
    r"[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*"
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "between",
        "both", "by", "can", "could", "did", "do", "does", "during", "each",
        "for", "from", "had", "has", "have", "having", "in", "into", "is",
        "it", "its", "may", "might", "more", "most", "no", "not", "of", "on",
        "or", "other", "our", "out", "over", "same", "should", "so", "some",
        "such", "than", "that", "the", "their", "them", "then", "there",
        "these", "they", "this", "those", "through", "to", "under", "up",
        "very", "was", "we", "were", "what", "when", "where", "which", "while",
        "who", "will", "with", "would",
    }
)


def biomedical_tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize biomedical text while preserving hyphenated/numeric identifiers.

    For compound tokens like ``il-6`` or ``covid-19`` or ``mg/kg``, both the
    full normalized token and meaningful sub-tokens (length >= 2) are emitted
    so queries match whether hyphenated or separated by spaces.
    """
    if not text:
        return []
    tokens: list[str] = []
    for raw in _BIOMED_TOKEN_RE.findall(text.lower()):
        if len(raw) < 2 and not raw.isdigit():
            continue
        if remove_stopwords and raw in _STOPWORDS:
            continue
        tokens.append(raw)
        if "-" in raw or "/" in raw:
            parts = re.split(r"[-/]", raw)
            for part in parts:
                if (len(part) >= 2 or part.isdigit()) and (
                    not remove_stopwords or part not in _STOPWORDS
                ):
                    tokens.append(part)
    return tokens


class BM25Index:
    """Pure-Python Okapi BM25 index over PaperQA ``Text`` chunks."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        remove_stopwords: bool = True,
    ) -> None:
        if k1 < 0:
            raise ValueError(f"k1 must be >= 0, got {k1}")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"b must be in [0, 1], got {b}")
        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords

        self.texts: list[Text] = []
        self._doc_freqs: dict[str, int] = {}
        self._term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._avgdl: float = 0.0
        self._idf_cache: dict[str, float] = {}

    def __len__(self) -> int:
        return len(self.texts)

    def clear(self) -> None:
        """Clear all indexed chunks and statistics."""
        self.texts = []
        self._doc_freqs = {}
        self._term_freqs = []
        self._doc_lengths = []
        self._avgdl = 0.0
        self._idf_cache = {}

    def _build_chunk_text(self, text: Text) -> str:
        """Include chunk text plus lightweight doc title/citation terms for BM25."""
        title = getattr(text.doc, "title", None) or ""
        parts = [text.text]
        if title:
            parts.append(str(title))
        return "\n".join(parts)

    def build(self, texts: Sequence[Text]) -> None:
        """Index a sequence of ``Text`` chunks from scratch."""
        self.clear()
        self.texts = list(texts)
        if not self.texts:
            return

        total_length = 0
        for item in self.texts:
            tokens = biomedical_tokenize(
                self._build_chunk_text(item),
                remove_stopwords=self.remove_stopwords,
            )
            tf = Counter(tokens)
            self._term_freqs.append(tf)
            doc_len = len(tokens)
            self._doc_lengths.append(doc_len)
            total_length += doc_len
            for term in tf:
                self._doc_freqs[term] = self._doc_freqs.get(term, 0) + 1

        self._avgdl = total_length / len(self.texts) if self.texts else 0.0
        n_docs = len(self.texts)
        # Robertson-Sparck Jones IDF with +1 smoothing so common biomedical terms
        # remain non-negative rather than penalizing exact matches in small corpora.
        self._idf_cache = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for term, df in self._doc_freqs.items()
        }

    def score_all(self, query: str) -> list[float]:
        """Compute BM25 scores for every indexed chunk."""
        n_docs = len(self.texts)
        if n_docs == 0 or self._avgdl == 0.0:
            return [0.0] * n_docs

        query_tokens = biomedical_tokenize(
            query, remove_stopwords=self.remove_stopwords
        )
        if not query_tokens:
            return [0.0] * n_docs

        # Deduplicate while preserving query term frequency weighting lightly
        query_counts = Counter(query_tokens)
        scores = [0.0] * n_docs
        k1 = self.k1
        b = self.b
        avgdl = self._avgdl

        for term, qtf in query_counts.items():
            idf = self._idf_cache.get(term)
            if idf is None or idf <= 0.0:
                continue
            q_weight = 1.0 + math.log(qtf) if qtf > 1 else 1.0
            for idx in range(n_docs):
                tf = self._term_freqs[idx].get(term, 0)
                if tf == 0:
                    continue
                doc_len = self._doc_lengths[idx]
                denom = tf + k1 * (1.0 - b + b * (doc_len / avgdl))
                scores[idx] += idf * q_weight * ((tf * (k1 + 1.0)) / denom)
        return scores

    def search(self, query: str, k: int) -> tuple[list[Text], list[float]]:
        """Return top-``k`` chunks ordered by descending BM25 score."""
        if k <= 0 or not self.texts:
            return [], []
        scores = self.score_all(query)
        ranked = sorted(
            range(len(self.texts)),
            key=lambda i: (-scores[i], self.texts[i].name),
        )
        top_indices = ranked[: min(k, len(self.texts))]
        return [self.texts[i] for i in top_indices], [scores[i] for i in top_indices]


def reciprocal_rank_fusion(
    dense_results: Sequence[tuple[Text, float]],
    bm25_results: Sequence[tuple[Text, float]],
    *,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
    top_k: int | None = None,
) -> list[RetrievalCandidate]:
    """Fuse dense and BM25 rankings using weighted Reciprocal Rank Fusion (RRF).

    Formula:
        score(d) = w_dense / (rrf_k + rank_dense(d)) + w_bm25 / (rrf_k + rank_bm25(d))

    where ranks are 1-indexed. Missing rankings contribute 0.

    Args:
        dense_results: Ordered ``(Text, similarity_score)`` pairs from vector search.
        bm25_results: Ordered ``(Text, bm25_score)`` pairs from BM25 search.
        rrf_k: Smoothing constant (standard default: 60).
        dense_weight: Weight applied to the dense rank contribution.
        bm25_weight: Weight applied to the BM25 rank contribution.
        top_k: Optional limit on returned candidates.

    Returns:
        Fused ``RetrievalCandidate`` objects sorted by descending RRF score.
    """
    if rrf_k < 1:
        raise ValueError(f"rrf_k must be >= 1, got {rrf_k}")
    if dense_weight < 0 or bm25_weight < 0:
        raise ValueError("RRF weights must be non-negative.")

    candidates_by_id: dict[str, RetrievalCandidate] = {}

    def _get_or_create(text: Text) -> RetrievalCandidate:
        cid = text.name
        if cid not in candidates_by_id:
            candidates_by_id[cid] = RetrievalCandidate(
                text=text,
                chunk_id=cid,
                docname=text.doc.docname,
                dockey=str(text.doc.dockey),
                citation=text.doc.formatted_citation,
                metadata={
                    k: v
                    for k, v in (text.model_extra or {}).items()
                    if not k.startswith("_")
                },
            )
        return candidates_by_id[cid]

    for rank, (text, score) in enumerate(dense_results, start=1):
        cand = _get_or_create(text)
        cand.dense_score = float(score)
        cand.dense_rank = rank
        cand.rrf_score = (cand.rrf_score or 0.0) + dense_weight / (rrf_k + rank)

    for rank, (text, score) in enumerate(bm25_results, start=1):
        cand = _get_or_create(text)
        cand.bm25_score = float(score)
        cand.bm25_rank = rank
        cand.rrf_score = (cand.rrf_score or 0.0) + bm25_weight / (rrf_k + rank)

    fused = sorted(
        candidates_by_id.values(),
        key=lambda c: (-(c.rrf_score or 0.0), c.chunk_id),
    )
    for final_rank, cand in enumerate(fused, start=1):
        cand.rrf_rank = final_rank
        cand.final_score = cand.rrf_score or 0.0
        cand.final_rank = final_rank

    if top_k is not None:
        return fused[:top_k]
    return fused


class HybridRetriever:
    """Combines vector store dense retrieval with pure-Python Okapi BM25 via RRF."""

    def __init__(
        self,
        *,
        bm25_weight: float = 0.5,
        dense_weight: float = 0.5,
        rrf_k: int = 60,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.rrf_k = rrf_k
        self.bm25_index = BM25Index(k1=bm25_k1, b=bm25_b)

    async def retrieve(
        self,
        *,
        query: str,
        texts: Sequence[Text],
        vector_store: VectorStore,
        embedding_model: EmbeddingModel,
        top_k: int,
        dense_fetch_k: int | None = None,
        bm25_fetch_k: int | None = None,
        deleted_dockeys: set[str] | None = None,
    ) -> tuple[list[RetrievalCandidate], dict[str, float]]:
        """Execute dense + BM25 retrieval and fuse with weighted RRF."""
        if not texts or top_k <= 0:
            return [], {
                "dense_ms": 0.0,
                "bm25_ms": 0.0,
                "fusion_ms": 0.0,
                "dense_count": 0.0,
                "bm25_count": 0.0,
            }

        deleted = deleted_dockeys or set()
        active_texts = [t for t in texts if str(t.doc.dockey) not in deleted]
        d_k = dense_fetch_k or max(top_k * 2, 20)
        b_k = bm25_fetch_k or max(top_k * 2, 20)

        # 1. Dense retrieval branch
        t0 = time.perf_counter()
        raw_dense_texts, raw_dense_scores = await vector_store.similarity_search(
            query, d_k + len(deleted), embedding_model
        )
        dense_pairs: list[tuple[Text, float]] = [
            (t, float(s))  # type: ignore[arg-type]
            for t, s in zip(raw_dense_texts, raw_dense_scores, strict=True)
            if isinstance(t, Text) and str(t.doc.dockey) not in deleted
        ][:d_k]
        dense_ms = (time.perf_counter() - t0) * 1000.0

        # 2. BM25 lexical retrieval branch
        t1 = time.perf_counter()
        # Rebuild only if corpus size or chunk identity sequence changed
        if (
            len(self.bm25_index) != len(active_texts)
            or [t.name for t in self.bm25_index.texts] != [t.name for t in active_texts]
        ):
            self.bm25_index.build(active_texts)
        bm25_texts, bm25_scores = self.bm25_index.search(query, b_k)
        # Keep only positive BM25 hits if any exist; otherwise avoid injecting
        # arbitrary zero-score noise into RRF.
        bm25_pairs = [
            (t, s) for t, s in zip(bm25_texts, bm25_scores, strict=True) if s > 0.0
        ]
        bm25_ms = (time.perf_counter() - t1) * 1000.0

        # 3. Weighted RRF fusion
        t2 = time.perf_counter()
        fused = reciprocal_rank_fusion(
            dense_pairs,
            bm25_pairs,
            rrf_k=self.rrf_k,
            dense_weight=self.dense_weight,
            bm25_weight=self.bm25_weight,
            top_k=top_k,
        )
        fusion_ms = (time.perf_counter() - t2) * 1000.0

        stats = {
            "dense_ms": dense_ms,
            "bm25_ms": bm25_ms,
            "fusion_ms": fusion_ms,
            "dense_count": float(len(dense_pairs)),
            "bm25_count": float(len(bm25_pairs)),
        }
        return fused, stats
