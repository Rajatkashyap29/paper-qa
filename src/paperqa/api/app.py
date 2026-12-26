"""FastAPI application for the PaperQA biomedical retrieval pipeline."""

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, status

from paperqa.version import __version__

from .schemas import (
    DocumentInfo,
    HealthResponse,
    IngestDirectoryRequest,
    IngestResponse,
    LatencyBreakdown,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
)
from .service import (
    PaperQABiomedService,
    _candidate_to_evidence_item,
    is_llm_configured,
)

logger = logging.getLogger(__name__)


def create_app(service: PaperQABiomedService | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if getattr(app.state, "service", None) is None:
            app.state.service = service or PaperQABiomedService()
        yield

    application = FastAPI(
        title="PaperQA Biomedical Retrieval API",
        version=__version__,
        description=(
            "Biomedical research retrieval API upgrading PaperQA2 with "
            "Okapi BM25 + dense vector hybrid retrieval (weighted RRF), "
            "MedCPT CrossEncoder reranking, and clinical evidence filtering."
        ),
        lifespan=lifespan,
    )
    if service is not None:
        application.state.service = service

    def get_service(request: Request) -> PaperQABiomedService:
        svc = getattr(request.app.state, "service", None)
        if svc is None:
            svc = PaperQABiomedService()
            request.app.state.service = svc
        return svc

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(
        svc: Annotated[PaperQABiomedService, Depends(get_service)],
    ) -> HealthResponse:
        return HealthResponse(
            status="ok",
            paperqa_version=__version__,
            documents_count=len(svc.docs.docs),
            chunks_count=len(svc.docs.texts),
            storage_dir=str(svc.storage_dir),
            embedding_model=svc.embedding_model_name,
            retrieval_enabled=True,
            reranker_model=svc.reranker_model_name,
            reranker_loaded_model=svc._reranker.loaded_model_name,
            reranker_fallback_used=svc._reranker.fallback_used,
            llm_configured=is_llm_configured(),
            llm_model=svc.llm_model_name,
        )

    @application.get(
        "/documents",
        response_model=list[DocumentInfo],
        tags=["documents"],
    )
    async def list_documents(
        svc: Annotated[PaperQABiomedService, Depends(get_service)],
    ) -> list[DocumentInfo]:
        return svc.list_documents()

    @application.post(
        "/documents/ingest",
        response_model=IngestResponse,
        tags=["documents"],
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "properties": {
                                "files": {
                                    "type": "array",
                                    "items": {"type": "string", "format": "binary"},
                                }
                            },
                            "required": ["files"],
                        }
                    }
                },
            }
        },
    )
    async def ingest_documents(
        request: Request,
        svc: Annotated[PaperQABiomedService, Depends(get_service)],
    ) -> IngestResponse:
        form = await request.form()
        files = [item for item in form.getlist("files") if hasattr(item, "read")]
        if not files:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="At least one file must be uploaded under form field 'files'.",
            )
        t0 = time.perf_counter()
        ingested: list[str] = []
        skipped: list[str] = []
        errors: list[dict[str, str]] = []
        allowed = {".pdf", ".txt", ".md", ".html"}

        for upload in files:
            fname = getattr(upload, "filename", None) or "unnamed.pdf"
            if Path(fname).suffix.lower() not in allowed:
                errors.append(
                    {
                        "file": fname,
                        "error": f"Unsupported file extension. Allowed: {sorted(allowed)}",
                    }
                )
                continue
            try:
                data = await upload.read()
                if not data:
                    errors.append({"file": fname, "error": "Uploaded file is empty."})
                    continue
                docname, st = await svc.ingest_bytes(fname, data)
                if st == "ingested" and docname:
                    ingested.append(docname)
                else:
                    skipped.append(fname)
            except Exception as exc:
                logger.exception("Error ingesting uploaded file %s", fname)
                errors.append({"file": fname, "error": str(exc)})

        return IngestResponse(
            ingested=ingested,
            skipped=skipped,
            errors=errors,
            total_documents=len(svc.docs.docs),
            total_chunks=len(svc.docs.texts),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    @application.post(
        "/documents/ingest-directory",
        response_model=IngestResponse,
        tags=["documents"],
    )
    async def ingest_directory(
        payload: IngestDirectoryRequest,
        svc: Annotated[PaperQABiomedService, Depends(get_service)],
    ) -> IngestResponse:
        try:
            ingested, skipped, errors, latency_ms = await svc.ingest_directory(
                Path(payload.directory),
                manifest_csv=Path(payload.manifest_csv) if payload.manifest_csv else None,
                max_files=payload.max_files,
            )
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            logger.exception("Error ingesting directory %s", payload.directory)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            ) from exc

        return IngestResponse(
            ingested=ingested,
            skipped=skipped,
            errors=errors,
            total_documents=len(svc.docs.docs),
            total_chunks=len(svc.docs.texts),
            latency_ms=round(latency_ms, 2),
        )

    @application.post(
        "/retrieve",
        response_model=RetrieveResponse,
        tags=["retrieval"],
    )
    async def retrieve_evidence(
        payload: RetrieveRequest,
        svc: Annotated[PaperQABiomedService, Depends(get_service)],
    ) -> RetrieveResponse:
        if not svc.docs.docs:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No documents ingested yet. Use POST /documents/ingest first.",
            )
        try:
            trace = await svc.retrieve(payload.question, payload.options)
        except Exception as exc:
            logger.exception("Retrieval error for question %r", payload.question)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Retrieval failed: {exc}",
            ) from exc

        return RetrieveResponse(
            question=trace.query,
            mode=trace.mode,
            total_corpus_chunks=trace.total_corpus_chunks,
            dense_candidates=trace.dense_candidates,
            bm25_candidates=trace.bm25_candidates,
            fused_candidates=trace.fused_candidates,
            reranked_candidates=trace.reranked_candidates,
            returned_candidates=trace.returned_candidates,
            excluded_candidates=trace.excluded_candidates,
            reranker_model_used=trace.reranker_model_used,
            reranker_fallback_used=trace.reranker_fallback_used,
            reranker_warning=trace.reranker_warning,
            evidence_counts=trace.evidence_counts,
            filter_summary=trace.filter_summary,
            latency=LatencyBreakdown(
                total_ms=round(trace.latency_ms_total, 2),
                dense_ms=round(trace.latency_ms_dense, 2),
                bm25_ms=round(trace.latency_ms_bm25, 2),
                fusion_ms=round(trace.latency_ms_fusion, 2),
                rerank_ms=round(trace.latency_ms_rerank, 2),
                filter_ms=round(trace.latency_ms_filter, 2),
            ),
            results=[_candidate_to_evidence_item(c) for c in trace.candidates],
            filtered_out=[_candidate_to_evidence_item(c) for c in trace.filtered_out],
        )

    @application.post(
        "/query",
        response_model=QueryResponse,
        tags=["retrieval"],
    )
    async def query(
        payload: QueryRequest,
        svc: Annotated[PaperQABiomedService, Depends(get_service)],
    ) -> QueryResponse:
        if not svc.docs.docs:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No documents ingested yet. Use POST /documents/ingest first.",
            )
        try:
            result = await svc.query(
                payload.question,
                payload.options,
                generate_answer=payload.generate_answer,
            )
        except Exception as exc:
            logger.exception("Query error for question %r", payload.question)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Query failed: {exc}",
            ) from exc
        return QueryResponse(**result)

    return application


app = create_app()
