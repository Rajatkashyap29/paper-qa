# Evaluation Methodology

## 1. Objective

Evaluate the retrieval quality, evidence-prioritization behavior, and runtime latency of the upgraded PaperQA2 biomedical retrieval pipeline against the unmodified PaperQA2 baseline under strictly identical corpus, chunking, embedding, and question conditions.

## 2. Corpus Construction (`data/papers/`)

- **Source**: 14 open-access CC-BY research articles downloaded reproducibly via the official PLOS Search API (`scripts/download_papers.py` + `scripts/finalize_corpus.py`) and enriched with Europe PMC/PubMed metadata (`pmcid`, `pmid`, `pub_types`, `cited_by_count`).
- **Balance across evidence types**:
  - **6 `human_clinical_trial` papers** (all randomized clinical trials; 4 include verified ClinicalTrials.gov IDs: `NCT01205503`, `NCT01366976`, `NCT02526524`, `NCT04707534`).
  - **4 `animal_study` papers** (mouse/rat in vivo pharmacology & toxicology).
  - **4 `preclinical` papers** (in vitro cell-line/macrophage/hepatoma/cardiomyocyte studies; note `doxo_preclinical_0064526.pdf` is a mixed in vivo rat + in vitro H9c2 study, explicitly documented in `data/eval_questions.csv`).
- **Topic overlap**: Four core drugs (`doxorubicin`, `acetaminophen`, `metformin`, `dexamethasone`) are represented across all three evidence categories so cross-species and cross-study-design confusion occurs naturally.
- **Data integrity**: Each paper's SHA-256 checksum, page count, character count, DOI, and source URL are recorded in `data/papers/manifest.csv`. Ground-truth evidence labels are kept **strictly external** during retrieval and classification (never injected into `DocDetails`).

## 3. Question Set (`data/eval_questions.csv`)

45 reproducible biomedical questions grounded directly in the 14 PDFs:
- `human_clinical_priority` & `cross_evidence_safety`: clinical trial questions including broad drug-safety queries where animal/preclinical papers compete with human RCTs.
- `animal_specific`: questions answerable only by the animal studies (verifies filtering does not silently discard needed animal evidence).
- `preclinical_specific`: questions answerable only by the in vitro/preclinical studies.
- `exact_id`: queries referencing exact NCT IDs, doses, biomarkers, strains, or cell lines.
- `semantic`: paraphrased conceptual queries.

## 4. Controlled Experimental Setup

All four configurations run on the exact same in-memory `Docs` index built once per run:
- **Chunking**: `chunk_chars=2500`, `overlap=250` (PyMuPDF reader, text-only).
- **Embeddings**: `st-all-mpnet-base-v2` (local SentenceTransformers).
- **Top-K returned**: `k=5`.
- **Configurations compared**:
  1. `baseline_mmr`: Original PaperQA2 MMR dense retrieval (`RetrievalSettings(enabled=False)`).
  2. `hybrid_only`: Pure-Python Okapi BM25 + dense cosine + weighted RRF (`bm25_weight=0.5`, `dense_weight=0.5`, `rrf_k=60`, `hybrid_top_k=20`).
  3. `hybrid_rerank`: Hybrid + CrossEncoder reranking (`ncbi/MedCPT-Cross-Encoder` primary, fallback to `cross-encoder/ms-marco-MiniLM-L-6-v2` if unavailable).
  4. `upgraded_full`: Hybrid + CrossEncoder reranking + `EvidenceFilter(mode="prioritize")`.

## 5. Metrics

| Metric | Definition | Status |
| :--- | :--- | :--- |
| **Top-3 Citation Precision** | Fraction of top-3 retrieved chunks originating from the expected ground-truth document(s), averaged across questions. | Measured |
| **Hit@1 / Hit@3 / Hit@5** | Fraction of questions where a ground-truth document appears within the top 1/3/5 results. | Measured |
| **MRR** | Mean Reciprocal Rank of the first ground-truth document in the top-5 results. | Measured |
| **Human-Trial Top-1 Rate** | On queries expecting human clinical trial evidence, fraction whose rank-1 result comes from a true human clinical trial. | Measured |
| **Human-Trial Top-3 Precision** | On queries expecting human clinical trial evidence, fraction of top-3 results coming from true human clinical trials. | Measured |
| **Evidence Classifier Accuracy** | Document-level accuracy comparing `EvidenceClassifier` predictions against `manifest.csv` ground truth (no label leakage). | Measured |
| **Query Latency (mean / median / p95 ms)** | Wall-clock per-query retrieval latency across all stages on the local host. | Measured |
| **Answer Accuracy** | End-to-end LLM answer correctness against reference facts. | `PENDING_LLM_API_KEY` |
| **Unsupported Claim Rate** | Fraction of generated claims unsupported by cited passages. | `PENDING_LLM_API_KEY` |

## 6. Limitations

1. **No LLM API key configured**: End-to-end answer synthesis and LLM-judged metrics (`Answer Accuracy`, `Unsupported Claim Rate`) cannot be executed honestly until an API key or local OpenAI-compatible LLM server (`PQA_LLM_BASE_URL`) is supplied. They are reported as `PENDING_LLM_API_KEY` in all CSV outputs.
2. **Corpus size**: 14 open-access PLOS papers provides a controlled, reproducible benchmark for cross-evidence confusion, but is smaller than full-scale clinical literature search.
3. **Mixed-design paper**: `doxo_preclinical_0064526.pdf` conducts both in vivo rat and in vitro H9c2 experiments, making boundary classification genuinely challenging.
4. **CPU latency**: CrossEncoder reranking runs on CPU (`torch 2.10.0+cpu`); GPU acceleration will substantially lower Stage 2 latency.
