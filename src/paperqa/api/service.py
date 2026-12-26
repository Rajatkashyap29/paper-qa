"""Stateful service layer managing PaperQA Docs, persistence, and retrieval."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import logging
import os
import pickle
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import fitz  # pymupdf

from paperqa.docs import Docs
from paperqa.readers import read_doc
from paperqa.retrieval import (
    DEFAULT_FALLBACK_RERANKER_MODEL,
    DEFAULT_RERANKER_MODEL,
    BiomedicalReranker,
    BiomedicalRetrievalPipeline,
    EvidenceClassifier,
    EvidenceFilter,
    EvidenceType,
    HybridRetriever,
    RetrievalCandidate,
    RetrievalTrace,
)
from paperqa.settings import RetrievalSettings, Settings
from paperqa.types import Context, Doc, DocDetails, PQASession

from .schemas import (
    DocumentInfo,
    EvidenceItem,
    LatencyBreakdown,
    RetrievalOptions,
    SourceDocumentDetails,
)

logger = logging.getLogger(__name__)

_LLM_ENV_KEYS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "AZURE_API_KEY",
    "COHERE_API_KEY",
    "GROQ_API_KEY",
    "MISTRAL_API_KEY",
    "OPENROUTER_API_KEY",
    "TOGETHERAI_API_KEY",
    "PQA_LLM_BASE_URL",
)


def is_llm_configured() -> bool:
    """Return True if an LLM API key or custom base URL appears in env."""
    return any(bool(os.environ.get(k, "").strip()) for k in _LLM_ENV_KEYS)


def _extract_pdf_title_hint(path: Path) -> str:
    """Lightweight metadata/title hint extraction without calling an LLM."""
    if path.suffix.lower() == ".pdf":
        try:
            doc = fitz.open(path)
            meta_title = (doc.metadata or {}).get("title") or ""
            doc.close()
            if meta_title.strip() and len(meta_title.strip()) >= 8:
                return meta_title.strip()
        except Exception:
            pass
    return path.stem.replace("_", " ").replace("-", " ").strip()


def _candidate_to_evidence_item(cand: RetrievalCandidate) -> EvidenceItem:
    doc = cand.text.doc
    title = getattr(doc, "title", None)
    doi = getattr(doc, "doi", None)
    authors_raw = getattr(doc, "authors", None)
    authors = (
        [str(a) for a in authors_raw]
        if isinstance(authors_raw, list)
        else ([str(authors_raw)] if authors_raw else None)
    )
    year = getattr(doc, "year", None)
    journal = getattr(doc, "journal", None)
    return EvidenceItem(
        rank=cand.final_rank or 0,
        chunk_id=cand.chunk_id,
        snippet=cand.text.text[:800],
        source=SourceDocumentDetails(
            docname=cand.docname,
            dockey=cand.dockey,
            title=str(title) if title else None,
            doi=str(doi) if doi else None,
            authors=authors,
            year=year,
            journal=str(journal) if journal else None,
            citation=cand.citation,
        ),
        evidence_type=cand.evidence.evidence_type.value,
        evidence_confidence=cand.evidence.confidence,
        evidence_source=cand.evidence.source,
        matched_signals=cand.evidence.matched_signals,
        filter_action=(
            cand.filter_decision.action.value if cand.filter_decision else None
        ),
        filter_reason=cand.filter_decision.reason if cand.filter_decision else None,
        priority_multiplier=(
            cand.filter_decision.priority_multiplier if cand.filter_decision else 1.0
        ),
        dense_score=cand.dense_score,
        dense_rank=cand.dense_rank,
        bm25_score=cand.bm25_score,
        bm25_rank=cand.bm25_rank,
        rrf_score=cand.rrf_score,
        rrf_rank=cand.rrf_rank,
        rerank_score=cand.rerank_score,
        rerank_rank=cand.rerank_rank,
        rerank_model=cand.rerank_model,
        final_score=cand.final_score,
    )


class PaperQABiomedService:
    """Manages persistent PaperQA Docs store, warm embedding/reranker models, and queries."""

    def __init__(
        self,
        *,
        storage_dir: str | Path | None = None,
        embedding_model_name: str | None = None,
        llm_model_name: str | None = None,
        reranker_model_name: str | None = None,
        reranker_fallback_model_name: str | None = None,
        reranker_local_files_only: bool | None = None,
        preload_state: bool = True,
    ) -> None:
        self.storage_dir = Path(
            storage_dir
            or os.environ.get("PQA_STORAGE_DIR", "data/api_store")
        ).resolve()
        self.uploads_dir = self.storage_dir / "documents"
        self.state_path = self.storage_dir / "docs_state.pkl"
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

        self.embedding_model_name = embedding_model_name or os.environ.get(
            "PQA_EMBEDDING_MODEL", "st-all-mpnet-base-v2"
        )
        self.llm_model_name = llm_model_name or os.environ.get(
            "PQA_LLM_MODEL", "openai/gpt-4o-mini"
        )
        self.reranker_model_name = reranker_model_name or os.environ.get(
            "PQA_RERANKER_MODEL", DEFAULT_RERANKER_MODEL
        )
        self.reranker_fallback_model_name = (
            reranker_fallback_model_name
            if reranker_fallback_model_name is not None
            else os.environ.get(
                "PQA_RERANKER_FALLBACK_MODEL", DEFAULT_FALLBACK_RERANKER_MODEL
            )
        )
        if reranker_local_files_only is None:
            reranker_local_files_only = os.environ.get(
                "PQA_RERANKER_LOCAL_ONLY", "false"
            ).lower() in {"1", "true", "yes"}
        self.reranker_local_files_only = reranker_local_files_only

        self.docs = Docs(name="biomed_api")
        self._embedding_model: Any = None
        self._reranker = BiomedicalReranker(
            model_name=self.reranker_model_name,
            fallback_model_name=self.reranker_fallback_model_name or None,
            local_files_only=self.reranker_local_files_only,
            allow_passthrough_fallback=True,
        )
        self._classifier = EvidenceClassifier()
        self._lock = asyncio.Lock()
        self._base_settings = self._make_base_settings()

        if preload_state:
            self.load_state()

    def _make_base_settings(self) -> Settings:
        llm_cfg: dict[str, Any] | None = None
        if base_url := os.environ.get("PQA_LLM_BASE_URL"):
            llm_cfg = {
                "model_list": [
                    {
                        "model_name": self.llm_model_name,
                        "litellm_params": {
                            "model": self.llm_model_name,
                            "api_base": base_url,
                            "api_key": os.environ.get("OPENAI_API_KEY", "local"),
                        },
                    }
                ]
            }
        return Settings(
            llm=self.llm_model_name,
            llm_config=llm_cfg,
            summary_llm=self.llm_model_name,
            summary_llm_config=llm_cfg,
            embedding=self.embedding_model_name,
            parsing={
                "use_doc_details": False,
                "multimodal": False,
                "reader_config": {"chunk_chars": 2500, "overlap": 250},
            },
            retrieval=RetrievalSettings(
                enabled=True,
                reranker_model=self.reranker_model_name,
                reranker_fallback_model=self.reranker_fallback_model_name or None,
                reranker_local_files_only=self.reranker_local_files_only,
            ),
        )

    def get_embedding_model(self) -> Any:
        if self._embedding_model is None:
            self._embedding_model = self._base_settings.get_embedding_model()
        return self._embedding_model

    def save_state(self) -> None:
        """Persist document metadata, chunks, and embeddings to disk."""
        payload = {
            "docs": self.docs.docs,
            "texts": self.docs.texts,
            "docnames": self.docs.docnames,
            "deleted_dockeys": self.docs.deleted_dockeys,
            "embedding_model_name": self.embedding_model_name,
        }
        tmp_path = self.state_path.with_suffix(".pkl.tmp")
        with tmp_path.open("wb") as f:
            pickle.dump(payload, f)
        tmp_path.replace(self.state_path)

    def load_state(self) -> None:
        """Load persisted Docs state if present."""
        if not self.state_path.exists():
            return
        try:
            with self.state_path.open("rb") as f:
                payload = pickle.load(f)  # noqa: S301
            self.docs.docs = payload.get("docs", {})
            self.docs.texts = payload.get("texts", [])
            self.docs.docnames = payload.get("docnames", set())
            self.docs.deleted_dockeys = payload.get("deleted_dockeys", set())
            self.docs.texts_index.clear()
            logger.info(
                "Loaded %d documents (%d chunks) from %s",
                len(self.docs.docs),
                len(self.docs.texts),
                self.state_path,
            )
        except Exception as exc:
            logger.warning("Failed to load persisted state from %s: %s", self.state_path, exc)

    def list_documents(self) -> list[DocumentInfo]:
        """Return summary metadata and evidence classification for every indexed doc."""
        chunks_by_doc: dict[str, list[Any]] = {}
        for t in self.docs.texts:
            chunks_by_doc.setdefault(str(t.doc.dockey), []).append(t)

        items: list[DocumentInfo] = []
        for dk, doc in self.docs.docs.items():
            doc_chunks = chunks_by_doc.get(str(dk), [])
            ev_type = "unknown"
            ev_conf = 0.0
            if doc_chunks:
                ev = self._classifier.classify(
                    doc_chunks[0],
                    doc_overview_text=(doc_chunks[0].text or "")[:3500],
                )
                ev_type = ev.evidence_type.value
                ev_conf = ev.confidence
            other = doc.other if isinstance(doc, DocDetails) else {}
            items.append(
                DocumentInfo(
                    docname=doc.docname,
                    dockey=str(dk),
                    title=getattr(doc, "title", None),
                    doi=getattr(doc, "doi", None),
                    year=getattr(doc, "year", None),
                    journal=getattr(doc, "journal", None),
                    citation=doc.formatted_citation,
                    chunk_count=len(doc_chunks),
                    evidence_type=ev_type,
                    evidence_confidence=ev_conf,
                    file_location=(other or {}).get("file_location"),
                )
            )
        return sorted(items, key=lambda d: d.docname)

    async def ingest_path(
        self,
        path: Path,
        *,
        manifest_entry: dict[str, Any] | None = None,
    ) -> tuple[str | None, str]:
        """Ingest a single local file without requiring an LLM API key."""
        content_hash = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
        if content_hash in self.docs.docs:
            return None, "skipped_duplicate"

        entry = manifest_entry or {}
        title = (entry.get("title") or _extract_pdf_title_hint(path)).strip()
        authors_raw = entry.get("authors") or ""
        authors = [a.strip() for a in str(authors_raw).split(",") if a.strip()] or ["Unknown authors"]
        year_raw = entry.get("year")
        year = str(year_raw).strip() if year_raw else str(datetime.now().year)
        journal = (entry.get("journal") or "").strip() or None
        doi = (entry.get("doi") or "").strip() or None
        pub_types_raw = entry.get("pub_types") or ""
        pub_types = [p.strip() for p in str(pub_types_raw).split(";") if p.strip()]

        citation_parts = [f"{', '.join(authors[:3])}"]
        if len(authors) > 3:
            citation_parts[0] += " et al."
        citation_parts.append(f"({year}). {title}.")
        if journal:
            citation_parts.append(f" {journal}.")
        if doi:
            citation_parts.append(f" doi:{doi}")
        citation = " ".join(citation_parts).strip()

        base_name = path.stem[:48]
        docname = self.docs._get_unique_name(base_name)
        other: dict[str, Any] = {"file_location": str(path)}
        if pub_types:
            other["pub_types"] = pub_types
        if entry.get("pmcid"):
            other["pmcid"] = entry["pmcid"]

        doc = DocDetails(
            docname=docname,
            dockey=content_hash,
            content_hash=content_hash,
            title=title,
            authors=authors,
            year=year,
            journal=journal,
            doi=doi,
            citation=citation,
            other=other,
            fields_to_overwrite_from_metadata=set(),
        )
        parse_cfg = self._base_settings.parsing
        texts = await read_doc(
            path,
            doc,
            page_size_limit=parse_cfg.page_size_limit,
            parse_media=False,
            parse_pdf=parse_cfg.parse_pdf,
            **parse_cfg.reader_config,
        )
        if not texts:
            raise ValueError(f"No readable text extracted from {path.name}")

        added = await self.docs.aadd_texts(
            texts=texts,
            doc=doc,
            settings=self._base_settings,
            embedding_model=self.get_embedding_model(),
        )
        if not added:
            return None, "skipped_duplicate"
        return doc.docname, "ingested"

    async def ingest_bytes(self, filename: str, data: bytes) -> tuple[str | None, str]:
        """Persist uploaded file bytes in storage_dir and ingest safely on Windows."""
        safe_name = Path(filename).name
        dest = self.uploads_dir / safe_name
        dest.write_bytes(data)
        async with self._lock:
            docname, status = await self.ingest_path(dest)
            if status == "ingested":
                self.save_state()
            return docname, status

    async def ingest_directory(
        self,
        directory: Path,
        *,
        manifest_csv: Path | None = None,
        max_files: int = 50,
    ) -> tuple[list[str], list[str], list[dict[str, str]], float]:
        t0 = time.perf_counter()
        if not directory.exists() or not directory.is_dir():
            raise FileNotFoundError(f"Directory not found: {directory}")

        manifest_map: dict[str, dict[str, Any]] = {}
        if manifest_csv is not None:
            if not manifest_csv.exists():
                raise FileNotFoundError(f"Manifest CSV not found: {manifest_csv}")
            with manifest_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    loc = (row.get("file_location") or "").strip()
                    if loc:
                        manifest_map[loc] = row

        supported = {".pdf", ".txt", ".md", ".html"}
        files = sorted(
            p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in supported
        )[:max_files]

        ingested: list[str] = []
        skipped: list[str] = []
        errors: list[dict[str, str]] = []

        async with self._lock:
            for path in files:
                try:
                    entry = manifest_map.get(path.name) or manifest_map.get(str(path))
                    docname, status = await self.ingest_path(path, manifest_entry=entry)
                    if status == "ingested" and docname:
                        ingested.append(docname)
                    else:
                        skipped.append(path.name)
                except Exception as exc:
                    logger.exception("Failed to ingest %s", path)
                    errors.append({"file": path.name, "error": str(exc)})
            if ingested:
                self.save_state()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ingested, skipped, errors, latency_ms

    def _build_pipeline(self, options: RetrievalOptions) -> BiomedicalRetrievalPipeline:
        return BiomedicalRetrievalPipeline(
            hybrid_retriever=HybridRetriever(
                bm25_weight=options.bm25_weight,
                dense_weight=options.dense_weight,
                rrf_k=options.rrf_k,
            ),
            reranker=self._reranker if options.enable_reranking else None,
            evidence_filter=EvidenceFilter(
                mode=options.evidence_filter_mode,
                classifier=self._classifier,
                multipliers={
                    EvidenceType.HUMAN_CLINICAL_TRIAL: options.human_trial_boost,
                    EvidenceType.UNKNOWN: 1.0,
                    EvidenceType.PRECLINICAL: 0.78,
                    EvidenceType.ANIMAL_STUDY: 0.72,
                },
            ),
            enable_hybrid=options.enable_hybrid,
            enable_reranking=options.enable_reranking,
            enable_evidence_filter=options.enable_evidence_filter,
            hybrid_top_k=options.hybrid_top_k,
            rerank_top_k=options.rerank_top_k,
        )

    async def retrieve(self, question: str, options: RetrievalOptions) -> RetrievalTrace:
        emb = self.get_embedding_model()
        if options.mode == "baseline_mmr":
            settings = self._base_settings.model_copy(
                update={"retrieval": RetrievalSettings(enabled=False)}
            )
            return await self.docs.retrieve_candidates(
                query=question,
                k=options.top_k,
                settings=settings,
                embedding_model=emb,
            )

        pipeline = self._build_pipeline(options)
        return await self.docs.retrieve_candidates(
            query=question,
            k=options.top_k,
            settings=self._base_settings,
            embedding_model=emb,
            retrieval_pipeline=pipeline,
        )

    async def query(
        self,
        question: str,
        options: RetrievalOptions,
        *,
        generate_answer: bool = True,
    ) -> dict[str, Any]:
        trace = await self.retrieve(question, options)
        evidence_items = [_candidate_to_evidence_item(c) for c in trace.candidates]
        filtered_items = [_candidate_to_evidence_item(c) for c in trace.filtered_out]
        citations = list(dict.fromkeys(c.citation for c in trace.candidates))
        warnings: list[str] = []
        if trace.reranker_warning:
            warnings.append(trace.reranker_warning)

        gen_ms = 0.0
        answer: str | None = None
        formatted_answer: str | None = None
        answer_status = "skipped_by_request"
        token_counts: dict[str, Any] = {}
        cost = 0.0

        if not generate_answer:
            answer_status = "skipped_by_request"
        elif not is_llm_configured():
            answer_status = "retrieval_only_no_llm"
            warnings.append(
                "No LLM API key or PQA_LLM_BASE_URL is configured. "
                "Returning retrieval evidence, scores, and citations without LLM generation."
            )
        elif not trace.candidates:
            answer_status = "retrieval_only_no_llm"
            warnings.append("No matching evidence found in the document store.")
        else:
            t_gen = time.perf_counter()
            try:
                contexts = [
                    Context(
                        context=c.text.text,
                        question=question,
                        text=BiomedicalRetrievalPipeline.attach_metadata_to_text(c),
                        score=max(1, min(10, int(round(10 - (i * 0.5))))),
                    )
                    for i, c in enumerate(trace.candidates)
                ]
                session = PQASession(question=question, contexts=contexts)
                session = await self.docs.aquery(
                    session,
                    settings=self._base_settings,
                    embedding_model=self.get_embedding_model(),
                )
                answer = session.answer
                formatted_answer = session.formatted_answer
                token_counts = session.token_counts
                cost = session.cost
                answer_status = "generated"
            except Exception as exc:
                logger.exception("LLM answer generation failed")
                answer_status = "retrieval_only_no_llm"
                warnings.append(f"LLM generation failed: {exc}")
            finally:
                gen_ms = (time.perf_counter() - t_gen) * 1000.0

        return {
            "question": question,
            "mode": trace.mode,
            "answer_status": answer_status,
            "answer": answer,
            "formatted_answer": formatted_answer,
            "citations": citations,
            "evidence": evidence_items,
            "filtered_out": filtered_items,
            "evidence_counts": trace.evidence_counts,
            "filter_summary": trace.filter_summary,
            "reranker_model_used": trace.reranker_model_used,
            "reranker_fallback_used": trace.reranker_fallback_used,
            "warnings": warnings,
            "latency": LatencyBreakdown(
                total_ms=round(trace.latency_ms_total + gen_ms, 2),
                dense_ms=round(trace.latency_ms_dense, 2),
                bm25_ms=round(trace.latency_ms_bm25, 2),
                fusion_ms=round(trace.latency_ms_fusion, 2),
                rerank_ms=round(trace.latency_ms_rerank, 2),
                filter_ms=round(trace.latency_ms_filter, 2),
                generation_ms=round(gen_ms, 2),
            ),
            "token_counts": token_counts,
            "cost_usd": cost,
        }
