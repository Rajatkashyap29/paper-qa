# PaperQA2 Biomedical Retrieval Pipeline Architecture

## 1. Overview

This repository upgrades [PaperQA2](https://github.com/Future-House/paper-qa) (`c692d0d`) into a biomedical research retrieval system while keeping **100% backward compatibility** with the upstream PaperQA2 pipeline. All upgraded stages are modular and opt-in via `Settings.retrieval` (`enabled=False` by default).

```text
                      ┌─────────────────────────────────────────┐
                      │  Open-Access PDFs / Uploads / Directory │
                      └────────────────────┬────────────────────┘
                                           ▼
                      ┌─────────────────────────────────────────┐
                      │   PyMuPDF Reader + Chunking (readers.py)│
                      │   Metadata (DOI, title, authors,        │
                      │   pub_types, pmcid, client_source)      │
                      └────────────────────┬────────────────────┘
                                           ▼
                      ┌─────────────────────────────────────────┐
                      │  Local Dense Embeddings (st-all-mpnet)  │
                      │  + NumpyVectorStore (docs.texts_index)  │
                      └────────────────────┬────────────────────┘
                                           │
                          ┌────────────────┴────────────────┐
                          │ Query (Docs.retrieve_candidates)│
                          └────────────────┬────────────────┘
                                           │
               ┌───────────────────────────┴───────────────────────────┐
               │ settings.retrieval.enabled == False                   │ settings.retrieval.enabled == True
               ▼                                                       ▼
  ┌────────────────────────┐                        ┌─────────────────────────────────────┐
  │ Baseline PaperQA2 MMR  │                        │ Stage 1: Hybrid Retrieval           │
  │ VectorStore search     │                        │  ├─ Dense Cosine (NumpyVectorStore) │
  │ (unchanged upstream)   │                        │  ├─ Pure-Python Okapi BM25          │
  └────────────────────────┘                        │  └─ Weighted RRF Fusion             │
                                                    └──────────────────┬──────────────────┘
                                                                       ▼
                                                    ┌─────────────────────────────────────┐
                                                    │ Stage 2: Biomedical Reranking       │
                                                    │  ├─ Primary: ncbi/MedCPT-Cross-Enc. │
                                                    │  ├─ Fallback: ms-marco-MiniLM-L-6   │
                                                    │  └─ Safe pass-through on load error │
                                                    └──────────────────┬──────────────────┘
                                                                       ▼
                                                    ┌─────────────────────────────────────┐
                                                    │ Stage 3: Evidence Classification    │
                                                    │  ├─ Metadata-first (CT.gov, pubtype)│
                                                    │  ├─ Title & guarded body signals    │
                                                    │  ├─ Human > Unknown > Preclin > Anim│
                                                    │  └─ Traceable FilterDecision log    │
                                                    └──────────────────┬──────────────────┘
                                                                       ▼
                                                    ┌─────────────────────────────────────┐
                                                    │ RetrievalTrace / FastAPI / Optional │
                                                    │ LLM Answer Generation (PQASession)  │
                                                    └─────────────────────────────────────┘
```

## 2. Module Layout

| File | Responsibility |
| :--- | :--- |
| `src/paperqa/retrieval/models.py` | Typed Pydantic models: `EvidenceType`, `FilterAction`, `EvidenceClassification`, `FilterDecision`, `RetrievalCandidate`, `RetrievalTrace`. |
| `src/paperqa/retrieval/hybrid.py` | Biomedical-aware tokenizer (`biomedical_tokenize`), pure-Python Okapi BM25 (`BM25Index`), weighted `reciprocal_rank_fusion()`, and `HybridRetriever`. |
| `src/paperqa/retrieval/reranker.py` | `BiomedicalReranker` lazy-loading `ncbi/MedCPT-Cross-Encoder` with fallback to `cross-encoder/ms-marco-MiniLM-L-6-v2` and pass-through warning mode. |
| `src/paperqa/retrieval/evidence_filter.py` | `EvidenceClassifier` (metadata-first + background-mention discounting) and `EvidenceFilter` (`prioritize` and safe `strict_human` modes). |
| `src/paperqa/retrieval/pipeline.py` | `BiomedicalRetrievalPipeline` orchestrating Stage 1 → 2 → 3 and attaching strictly **hashable** metadata extras onto PaperQA `Text` instances. |
| `src/paperqa/settings.py` | Added `RetrievalSettings` (default `enabled=False`) inside `Settings`. |
| `src/paperqa/docs.py` | Added `Docs.retrieve_candidates()`; extended `Docs.retrieve_texts()` (delegates only when enabled); fixed Windows temp-file locking in `Docs.aadd_file()`. |
| `src/paperqa/api/` | FastAPI service (`schemas.py`, `service.py`, `app.py`) exposing `/health`, `/documents`, `/documents/ingest`, `/documents/ingest-directory`, `/retrieve`, and `/query`. |

## 3. Design Decisions & Justifications

### Why Pure-Python Okapi BM25 Instead of `lmi.SparseEmbeddingModel`?
PaperQA's upstream `lmi.SparseEmbeddingModel` implements a 256-dim modulo-hashed token-frequency vector without IDF or length normalization, and `HybridEmbeddingModel` concatenates dense + sparse vectors instead of fusing ranks. Our `BM25Index`:
- Computes smoothed Robertson–Sparck Jones IDF and Okapi length normalization ($k_1 = 1.5, b = 0.75$).
- Preserves biomedical identifiers (`NCT04707534`, `IL-6`, `CYP3A4`, `mg/kg`, `COVID-19`, `HepG2`) while also indexing constituent sub-tokens.
- Adds zero external dependencies and safely handles empty corpora/queries.

### Why Weighted Reciprocal Rank Fusion (RRF)?
Cosine similarity ($[-1, 1]$) and BM25 scores ($[0, \infty)$) lie on incomparable scales. Weighted RRF combines 1-indexed ranks robustly:

$$\text{RRF}(d) = \frac{w_{\text{dense}}}{k + r_{\text{dense}}(d)} + \frac{w_{\text{bm25}}}{k + r_{\text{bm25}}(d)}$$

with default $k=60, w_{\text{dense}}=0.5, w_{\text{bm25}}=0.5$, all adjustable through `RetrievalSettings` or FastAPI `RetrievalOptions`.

### Why `ncbi/MedCPT-Cross-Encoder`?
- ~109M parameters (PubMedBERT-based), trained directly on PubMed query–article click logs.
- Much better biomedical relevance and far faster on CPU-only hardware (`torch 2.10.0+cpu`) than 560M+ general rerankers such as `BAAI/bge-reranker-large`.
- Configurable fallback to `cross-encoder/ms-marco-MiniLM-L-6-v2` (cached locally), plus safe pass-through if neither model can load.

### Why Hashable Metadata Extras on `Text`?
`paperqa.types.Text.__hash__()` rejects unhashable values in `model_extra` (used by `VectorStore.__contains__` and `aget_evidence()`). `BiomedicalRetrievalPipeline.attach_metadata_to_text()` stores scalar fields (`evidence_type`, `evidence_confidence`, `filter_action`, `retrieval_final_score`) plus a sorted JSON string (`retrieval_metadata_json`), preserving full provenance without breaking PaperQA2 internals.

### Evidence Classification Without Silent Evidence Loss
- Structured metadata is checked first (`client_source == "clinicaltrials.gov"`, `pub_types`, title/citation/journal).
- Passing background references in body text (e.g., *"previous studies in mice"*, *"animal data suggest"*) are explicitly detected and discounted so human clinical trials are not misclassified as animal studies.
- Default `prioritize` mode keeps **all** candidates, boosting `human_clinical_trial`, leaving `unknown` neutral, and demoting `preclinical` and `animal_study` with full confidence, matched signals, and `FilterDecision` reasons.
- `strict_human` mode falls back to retaining non-human candidates whenever fewer than `min_retained` human trials are found.

## 4. Windows Compatibility Notes

1. **`Docs.aadd_file()` temp file lock**: Upstream used `with tempfile.NamedTemporaryFile(...) as f:` and reopened `f.name` while `f` was open, which raises `PermissionError` on Windows. Updated to close before reopening (`delete=False` + `finally: unlink(missing_ok=True)`).
2. **`PQA_HOME` & Tantivy**: Tests/CLI resolve index directories via `PQA_HOME`; Windows path casing (`C:\` vs `c:\`) can affect string assertions.
3. **Pytest plugin note**: The pre-installed `pytest-timer 1.0.0` plugin raises `AttributeError: 'Namespace' object has no attribute 'timer_no_color'` at session teardown on pytest 9.0.2; all test logic executes normally prior to teardown.
4. **CPU-only inference**: On Windows without CUDA, `torch 2.10.0+cpu` runs CrossEncoder inference on CPU; keeping `hybrid_top_k=20` and `rerank_top_k=15` balances quality and latency.
5. **Linux/Docker differences**: Inside the Docker image (`python:3.13-slim`), paths use POSIX `/` separators, models cache under `/data/hf_cache`, and persisted API state resides under `/data/api_store`.
