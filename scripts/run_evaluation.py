"""Reproducible retrieval evaluation harness: Baseline PaperQA2 vs Upgraded Pipeline.

Evaluates on the exact same 14 open-access biomedical PDFs, identical chunking,
identical embedding model (st-all-mpnet-base-v2), and identical 45 biomedical
questions in data/eval_questions.csv.

Runs four configurations:
1. baseline_mmr      — Original PaperQA2 MMR dense retrieval (RetrievalSettings.enabled=False)
2. hybrid_only       — Okapi BM25 + dense + weighted RRF (no rerank, no filter)
3. hybrid_rerank     — Hybrid + CrossEncoder reranking (MedCPT primary, fallback if needed)
4. upgraded_full     — Hybrid + CrossEncoder reranking + Evidence Classification/Filtering

Outputs (real measured values only; zero fabrication):
- results/baseline_results.csv
- results/upgraded_results.csv
- results/comparison.csv
- results/ablation_summary.json
- results/error_analysis_candidates.json

Note: No LLM API key is configured in this environment, so Answer Accuracy and
Unsupported Claim Rate are explicitly reported as PENDING_LLM_API_KEY.

Usage:
    .venv\\Scripts\\python.exe scripts\\run_evaluation.py
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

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
)
from paperqa.settings import RetrievalSettings, Settings
from paperqa.types import DocDetails

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPERS_DIR = REPO_ROOT / "data" / "papers"
MANIFEST_PATH = PAPERS_DIR / "manifest.csv"
QUESTIONS_PATH = REPO_ROOT / "data" / "eval_questions.csv"
RESULTS_DIR = REPO_ROOT / "results"

EMBEDDING_MODEL = os.environ.get("PQA_EMBEDDING_MODEL", "st-all-mpnet-base-v2")
RERANKER_MODEL = os.environ.get("PQA_RERANKER_MODEL", DEFAULT_RERANKER_MODEL)
FALLBACK_RERANKER = os.environ.get(
    "PQA_RERANKER_FALLBACK_MODEL", DEFAULT_FALLBACK_RERANKER_MODEL
)
LOCAL_ONLY = os.environ.get("PQA_RERANKER_LOCAL_ONLY", "false").lower() in {
    "1",
    "true",
    "yes",
}
CHUNK_CHARS = 2500
CHUNK_OVERLAP = 250
TOP_K = 5


async def build_docs_corpus() -> tuple[Docs, dict[str, str], dict[str, dict[str, str]]]:
    """Ingest all 14 PDFs once with local embeddings (no LLM required)."""
    settings = Settings(
        embedding=EMBEDDING_MODEL,
        parsing={
            "use_doc_details": False,
            "multimodal": False,
            "reader_config": {"chunk_chars": CHUNK_CHARS, "overlap": CHUNK_OVERLAP},
        },
        retrieval=RetrievalSettings(enabled=False),
    )
    emb = settings.get_embedding_model()
    docs = Docs(name="biomed_eval")

    gt_evidence_by_file: dict[str, str] = {}
    manifest_rows: dict[str, dict[str, str]] = {}

    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    print(f"Ingesting {len(rows)} PDFs with embedding={EMBEDDING_MODEL}...", flush=True)
    t0 = time.perf_counter()
    for row in rows:
        fname = row["file_location"]
        path = PAPERS_DIR / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing paper PDF: {path}")
        manifest_rows[fname] = row
        # Store ground truth ONLY in external dict for scoring — NEVER on Doc/DocDetails!
        gt_evidence_by_file[fname] = row["ground_truth_evidence_type"]

        content_hash = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
        authors = [a.strip() for a in row["authors"].split(";") if a.strip()] or ["Unknown"]
        pub_types = [p.strip() for p in row["pub_types"].split(";") if p.strip()]
        citation = (
            f"{authors[0]} et al. ({row['year']}). {row['title']}. "
            f"{row['journal']}. doi:{row['doi']}"
        )
        doc = DocDetails(
            docname=fname,
            dockey=content_hash,
            content_hash=content_hash,
            title=row["title"],
            authors=authors,
            year=row["year"],
            journal=row["journal"],
            doi=row["doi"],
            citation=citation,
            other={"pub_types": pub_types, "pmcid": row["pmcid"]},
            fields_to_overwrite_from_metadata=set(),
        )
        texts = await read_doc(
            path,
            doc,
            page_size_limit=settings.parsing.page_size_limit,
            parse_media=False,
            parse_pdf=settings.parsing.parse_pdf,
            chunk_chars=CHUNK_CHARS,
            overlap=CHUNK_OVERLAP,
        )
        await docs.aadd_texts(texts=texts, doc=doc, settings=settings, embedding_model=emb)
        print(f"  Indexed {fname}: {len(texts)} chunks", flush=True)

    # Pre-build vector index once so query latency measures retrieval fairly
    await docs._build_texts_index(emb, with_enrichment=False)
    elapsed = time.perf_counter() - t0
    print(f"Corpus ready: {len(docs.docs)} docs, {len(docs.texts)} chunks in {elapsed:.1f}s\n", flush=True)
    return docs, gt_evidence_by_file, manifest_rows


def evaluate_evidence_classifier(
    docs: Docs, gt_evidence_by_file: dict[str, str]
) -> dict[str, Any]:
    """Measure document-level evidence classification accuracy without ground-truth leakage."""
    clf = EvidenceClassifier()
    chunks_by_doc: dict[str, list[Any]] = {}
    for t in docs.texts:
        chunks_by_doc.setdefault(t.doc.docname, []).append(t)

    per_doc: list[dict[str, Any]] = []
    correct = 0
    for fname, gt in sorted(gt_evidence_by_file.items()):
        chunks = chunks_by_doc.get(fname, [])
        # Use first 2 chunks (title + abstract + early methods) as document overview
        overview = "\n".join(c.text for c in chunks[:2])[:5000]
        pred = clf.classify(chunks[0], doc_overview_text=overview)
        is_ok = pred.evidence_type.value == gt
        correct += int(is_ok)
        per_doc.append(
            {
                "file_location": fname,
                "ground_truth": gt,
                "predicted": pred.evidence_type.value,
                "correct": is_ok,
                "confidence": pred.confidence,
                "source": pred.source,
                "matched_signals": pred.matched_signals[:12],
                "notes": pred.notes,
            }
        )
    accuracy = correct / len(per_doc) if per_doc else 0.0
    return {
        "total_docs": len(per_doc),
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "per_doc": per_doc,
    }


def _score_query_results(
    question_row: dict[str, str],
    candidates: list[Any],
    gt_evidence_by_file: dict[str, str],
    clf: EvidenceClassifier,
    doc_overviews: dict[str, str],
) -> dict[str, Any]:
    expected_docs = {
        d.strip() for d in question_row["expected_docs"].split(";") if d.strip()
    }
    docnames = [c.docname for c in candidates]
    top3_docs = docnames[:3]
    top1_hit = int(bool(docnames) and docnames[0] in expected_docs)
    top3_hit = int(any(d in expected_docs for d in top3_docs))
    top5_hit = int(any(d in expected_docs for d in docnames[:5]))
    top3_precision = (
        sum(1 for d in top3_docs if d in expected_docs) / 3.0 if top3_docs else 0.0
    )

    mrr = 0.0
    first_rank: int | None = None
    for idx, d in enumerate(docnames, start=1):
        if d in expected_docs:
            mrr = 1.0 / idx
            first_rank = idx
            break

    # Predicted evidence types for transparency; true evidence type from manifest for fair metric
    true_ev_types = [gt_evidence_by_file.get(d, "unknown") for d in docnames]
    pred_ev_types = [
        (
            c.evidence.evidence_type.value
            if c.evidence.evidence_type != EvidenceType.UNKNOWN
            or c.filter_decision is not None
            else clf.classify(c.text, doc_overview_text=doc_overviews.get(c.dockey)).evidence_type.value
        )
        for c in candidates
    ]

    top1_true_ev = true_ev_types[0] if true_ev_types else "none"
    top3_ev_match = (
        sum(
            1
            for e in true_ev_types[:3]
            if e == question_row["expected_evidence_type"]
        )
        / 3.0
        if true_ev_types[:3]
        else 0.0
    )
    top1_ev_match = int(top1_true_ev == question_row["expected_evidence_type"])

    return {
        "expected_docs": ";".join(sorted(expected_docs)),
        "top1_doc": docnames[0] if docnames else "",
        "top3_docs": ";".join(top3_docs),
        "top5_docs": ";".join(docnames[:5]),
        "top1_chunk": candidates[0].chunk_id if candidates else "",
        "top1_snippet": (candidates[0].text.text[:260].replace("\n", " ") if candidates else ""),
        "first_relevant_rank": first_rank if first_rank is not None else "",
        "hit_at_1": top1_hit,
        "hit_at_3": top3_hit,
        "hit_at_5": top5_hit,
        "top3_citation_precision": round(top3_precision, 4),
        "mrr": round(mrr, 4),
        "top1_true_evidence_type": top1_true_ev,
        "top1_pred_evidence_type": pred_ev_types[0] if pred_ev_types else "none",
        "top1_evidence_match": top1_ev_match,
        "top3_evidence_precision": round(top3_ev_match, 4),
        "top1_dense_score": candidates[0].dense_score if candidates else None,
        "top1_bm25_score": candidates[0].bm25_score if candidates else None,
        "top1_rrf_score": candidates[0].rrf_score if candidates else None,
        "top1_rerank_score": candidates[0].rerank_score if candidates else None,
        "top1_final_score": round(candidates[0].final_score, 6) if candidates else None,
    }


def _summarize(mode: str, rows: list[dict[str, Any]], extra: dict[str, Any]) -> dict[str, Any]:
    latencies = [float(r["latency_ms_total"]) for r in rows]
    human_rows = [r for r in rows if r["expected_evidence_type"] == "human_clinical_trial"]
    cross_rows = [r for r in rows if r["query_type"] == "cross_evidence"]
    exact_rows = [r for r in rows if r["query_type"] == "exact_id"]

    def _mean(items: list[dict[str, Any]], key: str) -> float:
        return round(statistics.mean(float(x[key]) for x in items), 4) if items else 0.0

    p95_idx = min(len(latencies) - 1, int(round(0.95 * (len(latencies) - 1))))
    return {
        "mode": mode,
        "num_questions": len(rows),
        "top3_citation_precision": _mean(rows, "top3_citation_precision"),
        "hit_at_1": _mean(rows, "hit_at_1"),
        "hit_at_3": _mean(rows, "hit_at_3"),
        "hit_at_5": _mean(rows, "hit_at_5"),
        "mrr": _mean(rows, "mrr"),
        "top1_evidence_match_all": _mean(rows, "top1_evidence_match"),
        "top3_evidence_precision_all": _mean(rows, "top3_evidence_precision"),
        "human_trial_top1_rate": _mean(human_rows, "top1_evidence_match"),
        "human_trial_top3_precision": _mean(human_rows, "top3_evidence_precision"),
        "cross_evidence_hit_at_1": _mean(cross_rows, "hit_at_1"),
        "cross_evidence_mrr": _mean(cross_rows, "mrr"),
        "exact_id_hit_at_1": _mean(exact_rows, "hit_at_1"),
        "exact_id_mrr": _mean(exact_rows, "mrr"),
        "latency_mean_ms": round(statistics.mean(latencies), 2),
        "latency_median_ms": round(statistics.median(latencies), 2),
        "latency_p95_ms": round(sorted(latencies)[p95_idx], 2),
        "answer_accuracy": "PENDING_LLM_API_KEY",
        "unsupported_claim_rate": "PENDING_LLM_API_KEY",
        **extra,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


async def run_mode(
    mode_name: str,
    docs: Docs,
    questions: list[dict[str, str]],
    gt_evidence_by_file: dict[str, str],
    emb: Any,
    settings: Settings,
    doc_overviews: dict[str, str],
    pipeline: BiomedicalRetrievalPipeline | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    clf = EvidenceClassifier()
    results: list[dict[str, Any]] = []
    reranker_models_seen: set[str] = set()
    fallback_any = False
    warnings_seen: set[str] = set()

    print(f"Running mode: {mode_name} ({len(questions)} questions)...", flush=True)
    t_start = time.perf_counter()
    for i, q in enumerate(questions, start=1):
        trace = await docs.retrieve_candidates(
            query=q["question"],
            k=TOP_K,
            settings=settings,
            embedding_model=emb,
            retrieval_pipeline=pipeline,
        )
        if trace.reranker_model_used:
            reranker_models_seen.add(trace.reranker_model_used)
        if trace.reranker_fallback_used:
            fallback_any = True
        if trace.reranker_warning:
            warnings_seen.add(trace.reranker_warning)

        scored = _score_query_results(q, trace.candidates, gt_evidence_by_file, clf, doc_overviews)
        row = {
            "question_id": q["question_id"],
            "category": q["category"],
            "query_type": q["query_type"],
            "expected_evidence_type": q["expected_evidence_type"],
            "question": q["question"],
            "mode": trace.mode,
            **scored,
            "latency_ms_total": round(trace.latency_ms_total, 2),
            "latency_ms_dense": round(trace.latency_ms_dense, 2),
            "latency_ms_bm25": round(trace.latency_ms_bm25, 2),
            "latency_ms_fusion": round(trace.latency_ms_fusion, 2),
            "latency_ms_rerank": round(trace.latency_ms_rerank, 2),
            "latency_ms_filter": round(trace.latency_ms_filter, 2),
            "reranker_model_used": trace.reranker_model_used or "",
            "reranker_fallback_used": trace.reranker_fallback_used,
            "answer_accuracy": "PENDING_LLM_API_KEY",
            "unsupported_claim_rate": "PENDING_LLM_API_KEY",
        }
        results.append(row)
        if i % 10 == 0 or i == len(questions):
            print(f"  [{mode_name}] {i}/{len(questions)} done ({time.perf_counter() - t_start:.1f}s)", flush=True)

    summary = _summarize(
        mode_name,
        results,
        {
            "reranker_model_used": ";".join(sorted(reranker_models_seen)) or "none",
            "reranker_fallback_used": fallback_any,
            "reranker_warning": " | ".join(sorted(warnings_seen)) or "",
        },
    )
    print(
        f"  => Hit@1={summary['hit_at_1']:.3f} | Top3Prec={summary['top3_citation_precision']:.3f} "
        f"| MRR={summary['mrr']:.3f} | HumanTop1={summary['human_trial_top1_rate']:.3f} "
        f"| MedLat={summary['latency_median_ms']:.1f}ms\n",
        flush=True,
    )
    return results, summary


async def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with QUESTIONS_PATH.open("r", encoding="utf-8", newline="") as f:
        questions = list(csv.DictReader(f))

    docs, gt_evidence_by_file, _ = await build_docs_corpus()
    settings = Settings(
        embedding=EMBEDDING_MODEL,
        parsing={
            "use_doc_details": False,
            "multimodal": False,
            "reader_config": {"chunk_chars": CHUNK_CHARS, "overlap": CHUNK_OVERLAP},
        },
        retrieval=RetrievalSettings(enabled=False),
    )
    emb = settings.get_embedding_model()

    # Evaluate document-level evidence classifier (zero ground-truth leakage)
    ev_eval = evaluate_evidence_classifier(docs, gt_evidence_by_file)
    print(
        f"Evidence Classifier Document Accuracy: {ev_eval['correct']}/{ev_eval['total_docs']} "
        f"({ev_eval['accuracy'] * 100:.1f}%)\n",
        flush=True,
    )

    doc_overviews: dict[str, str] = {}
    for t in docs.texts:
        dk = str(t.doc.dockey)
        if dk not in doc_overviews:
            doc_overviews[dk] = (t.text or "")[:3500]

    # Shared warm reranker so CrossEncoder weights load only once
    shared_reranker = BiomedicalReranker(
        model_name=RERANKER_MODEL,
        fallback_model_name=FALLBACK_RERANKER,
        batch_size=16,
        max_length=512,
        local_files_only=LOCAL_ONLY,
        allow_passthrough_fallback=True,
    )
    shared_reranker.load()
    print(
        f"Reranker loaded: model={shared_reranker.loaded_model_name}, "
        f"fallback_used={shared_reranker.fallback_used}\n",
        flush=True,
    )

    # 1. Baseline original PaperQA2 MMR
    baseline_rows, baseline_sum = await run_mode(
        "baseline_mmr", docs, questions, gt_evidence_by_file, emb, settings, doc_overviews, pipeline=None
    )

    # 2. Hybrid only (BM25 + dense + weighted RRF)
    hybrid_pipe = BiomedicalRetrievalPipeline(
        hybrid_retriever=HybridRetriever(bm25_weight=0.5, dense_weight=0.5, rrf_k=60),
        enable_hybrid=True,
        enable_reranking=False,
        enable_evidence_filter=False,
        hybrid_top_k=20,
    )
    hybrid_rows, hybrid_sum = await run_mode(
        "hybrid_only", docs, questions, gt_evidence_by_file, emb, settings, doc_overviews, pipeline=hybrid_pipe
    )

    # 3. Hybrid + Biomedical Rerank
    rerank_pipe = BiomedicalRetrievalPipeline(
        hybrid_retriever=HybridRetriever(bm25_weight=0.5, dense_weight=0.5, rrf_k=60),
        reranker=shared_reranker,
        enable_hybrid=True,
        enable_reranking=True,
        enable_evidence_filter=False,
        hybrid_top_k=20,
        rerank_top_k=15,
    )
    rerank_rows, rerank_sum = await run_mode(
        "hybrid_rerank", docs, questions, gt_evidence_by_file, emb, settings, doc_overviews, pipeline=rerank_pipe
    )

    # 4. Full Upgraded (Hybrid + Rerank + Evidence Filter)
    full_pipe = BiomedicalRetrievalPipeline(
        hybrid_retriever=HybridRetriever(bm25_weight=0.5, dense_weight=0.5, rrf_k=60),
        reranker=shared_reranker,
        evidence_filter=EvidenceFilter(
            mode="prioritize",
            classifier=EvidenceClassifier(min_confidence=0.28),
            multipliers={
                EvidenceType.HUMAN_CLINICAL_TRIAL: 1.35,
                EvidenceType.UNKNOWN: 1.0,
                EvidenceType.PRECLINICAL: 0.78,
                EvidenceType.ANIMAL_STUDY: 0.72,
            },
            logit_bonuses={
                EvidenceType.HUMAN_CLINICAL_TRIAL: 1.5,
                EvidenceType.UNKNOWN: 0.0,
                EvidenceType.PRECLINICAL: -1.0,
                EvidenceType.ANIMAL_STUDY: -1.25,
            },
        ),
        enable_hybrid=True,
        enable_reranking=True,
        enable_evidence_filter=True,
        hybrid_top_k=20,
        rerank_top_k=15,
    )
    upgraded_rows, upgraded_sum = await run_mode(
        "upgraded_full", docs, questions, gt_evidence_by_file, emb, settings, doc_overviews, pipeline=full_pipe
    )

    # Save raw CSV outputs
    _write_csv(RESULTS_DIR / "baseline_results.csv", baseline_rows)
    _write_csv(RESULTS_DIR / "hybrid_only_results.csv", hybrid_rows)
    _write_csv(RESULTS_DIR / "hybrid_rerank_results.csv", rerank_rows)
    _write_csv(RESULTS_DIR / "upgraded_results.csv", upgraded_rows)
    _write_csv(
        RESULTS_DIR / "comparison.csv",
        [baseline_sum, hybrid_sum, rerank_sum, upgraded_sum],
    )

    # Extract genuine error analysis examples (where upgraded improved over baseline)
    improved: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    for b, u in zip(baseline_rows, upgraded_rows, strict=True):
        delta_mrr = round(float(u["mrr"]) - float(b["mrr"]), 4)
        delta_ev = int(u["top1_evidence_match"]) - int(b["top1_evidence_match"])
        delta_p3 = round(
            float(u["top3_citation_precision"]) - float(b["top3_citation_precision"]), 4
        )
        entry = {
            "question_id": b["question_id"],
            "query_type": b["query_type"],
            "expected_evidence_type": b["expected_evidence_type"],
            "expected_docs": b["expected_docs"],
            "question": b["question"],
            "baseline_top1_doc": b["top1_doc"],
            "baseline_top1_ev": b["top1_true_evidence_type"],
            "baseline_top3_docs": b["top3_docs"],
            "baseline_mrr": b["mrr"],
            "baseline_top1_snippet": b["top1_snippet"],
            "upgraded_top1_doc": u["top1_doc"],
            "upgraded_top1_ev": u["top1_true_evidence_type"],
            "upgraded_top1_pred_ev": u["top1_pred_evidence_type"],
            "upgraded_top3_docs": u["top3_docs"],
            "upgraded_mrr": u["mrr"],
            "upgraded_top1_snippet": u["top1_snippet"],
            "delta_mrr": delta_mrr,
            "delta_top3_precision": delta_p3,
            "delta_top1_evidence_match": delta_ev,
        }
        if delta_mrr > 0 or delta_ev > 0 or delta_p3 > 0:
            improved.append(entry)
        elif delta_mrr < 0 or delta_ev < 0:
            regressed.append(entry)

    improved.sort(
        key=lambda x: (x["delta_top1_evidence_match"], x["delta_mrr"], x["delta_top3_precision"]),
        reverse=True,
    )

    (RESULTS_DIR / "ablation_summary.json").write_text(
        json.dumps(
            {
                "config": {
                    "embedding_model": EMBEDDING_MODEL,
                    "reranker_primary": RERANKER_MODEL,
                    "reranker_fallback": FALLBACK_RERANKER,
                    "reranker_actual_used": shared_reranker.loaded_model_name,
                    "reranker_fallback_used": shared_reranker.fallback_used,
                    "chunk_chars": CHUNK_CHARS,
                    "chunk_overlap": CHUNK_OVERLAP,
                    "top_k": TOP_K,
                    "corpus_docs": len(docs.docs),
                    "corpus_chunks": len(docs.texts),
                    "num_questions": len(questions),
                    "llm_api_key_configured": False,
                },
                "evidence_classifier": ev_eval,
                "summaries": [baseline_sum, hybrid_sum, rerank_sum, upgraded_sum],
                "improved_count": len(improved),
                "regressed_count": len(regressed),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (RESULTS_DIR / "error_analysis_candidates.json").write_text(
        json.dumps(
            {"improved": improved, "regressed": regressed},
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Saved evaluation outputs to {RESULTS_DIR}")
    print(f"Improved queries: {len(improved)} | Regressed queries: {len(regressed)}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
