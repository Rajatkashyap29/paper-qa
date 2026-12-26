# Retrieval Error Analysis

All examples below are taken **verbatim** from the real 45-question evaluation run stored in:
- [`results/baseline_results.csv`](../results/baseline_results.csv)
- [`results/hybrid_only_results.csv`](../results/hybrid_only_results.csv)
- [`results/hybrid_rerank_results.csv`](../results/hybrid_rerank_results.csv)
- [`results/upgraded_results.csv`](../results/upgraded_results.csv)
- [`results/error_analysis_candidates.json`](../results/error_analysis_candidates.json)

No examples are fabricated. We report **6 genuine improvements** across clinical, cross-evidence, exact-ID, and preclinical queries, **1 ablation case where evidence filtering specifically rescued reranking**, and **1 genuine regression** exposing a clear future improvement.

---

## Summary of Real Improvements & Trade-offs

### Example 1 — Q11: Preclinical Study Ranked Ahead of Human RCT (Cross-Evidence)
- **Question**: *"What interventions reduce doxorubicin-induced toxicity and oxidative damage in clinical trials?"*
- **Expected**: `doxo_human_0124988.pdf` (`human_clinical_trial`)
- **Retrieved evidence (baseline)**: Rank 1 = `doxo_preclinical_0064526.pdf` (`preclinical`; snippet from reference list / apoptotic pathway discussion); `MRR = 0.50`, `Top-3 Precision = 0.3333`. (In `hybrid_only`, rank 1 was even worse: `doxo_animal_0048398.pdf`, `MRR = 0.20`.)
- **Why baseline was misleading**: Dense similarity matched generic doxorubicin/oxidative-damage wording in the in vivo rat + H9c2 study ahead of the actual human randomized crossover trial (`NCT01205503`).
- **How the upgraded pipeline handled it**: Stage 2 CrossEncoder reranking lifted `doxo_human_0124988.pdf` to rank 1 (`Top-3 Precision = 0.6667`), and Stage 3 evidence prioritization (`metadata:pub_types=clinical_trial` + trial cues vs. preclinical cues) promoted `doxo_human_0124988.pdf` to **all 3 top-3 slots**.
- **Relevant evidence category**: `human_clinical_trial`
- **Final outcome**: `MRR: 0.50 → 1.00`, `Top-3 Precision: 0.3333 → 1.0000`, `Top-1 Evidence Match: 0 → 1`.

### Example 2 — Q25: Wrong Drug Returned Across All Top-3 Baseline Slots (Cross-Evidence)
- **Question**: *"How safe and effective is acetaminophen in randomized controlled trials compared with placebo?"*
- **Expected**: `apap_human_0117625.pdf` (`human_clinical_trial`)
- **Retrieved evidence (baseline)**: All 3 top-3 slots came from `ibuprofen_human_0104473.pdf` (`MRR = 0.25`, `Top-3 Precision = 0.0000`) because both papers share boilerplate phrases about randomized crossover safety/efficacy vs. placebo.
- **Why baseline was insufficient**: Embedding similarity prioritized generic trial-design language over the specific drug entity (`acetaminophen`).
- **How the upgraded pipeline handled it**: Hybrid BM25 + dense candidate generation surfaced `apap_human_0117625.pdf` inside the candidate pool, and CrossEncoder reranking decisively preferred the acetaminophen CPB trial passages.
- **Relevant evidence category**: `human_clinical_trial`
- **Final outcome**: `MRR: 0.25 → 1.00`, `Top-3 Precision: 0.0000 → 1.0000`.

### Example 3 — Q24: Evidence Filtering Rescued CrossEncoder Confusion (Cross-Evidence)
- **Question**: *"What adverse effects or inflammatory cytokine responses occur in patients receiving doxorubicin chemotherapy?"*
- **Expected**: `doxo_human_0124988.pdf` (`human_clinical_trial`)
- **Retrieved evidence**:
  - `baseline_mmr`: Rank 3 leaked `doxo_animal_0048398.pdf` (`Top-3 Precision = 0.6667`).
  - `hybrid_rerank` (without evidence filter): Dropped sharply to rank 1 = `doxo_preclinical_0064526.pdf` (`MRR = 0.3333`, `Top-3 Precision = 0.3333`)!
- **Why un-filtered retrieval was misleading**: Preclinical cardiotoxicity papers share overlapping cytokine and toxicity phrasing, fooling both dense retrieval (rank 3) and the general-purpose MiniLM fallback reranker (rank 1).
- **How the upgraded pipeline handled it**: Stage 3 classified `doxo_human_0124988.pdf` as `human_clinical_trial` (`confidence=0.69`, `source=metadata+text`) and demoted `doxo_preclinical_0064526.pdf` (`preclinical`), restoring the human adverse-event table to rank 1 and filling all top-3 slots with the human trial.
- **Relevant evidence category**: `human_clinical_trial`
- **Final outcome**: `Top-3 Precision: 0.6667 (baseline) / 0.3333 (hyb+rr) → 1.0000 (upgraded)`.

### Example 4 — Q06: Irrelevant Trial Leaked into Top-3 on Exact NCT Query (`exact_id`)
- **Question**: *"What primary outcome on the WHO-Ordinal Scale for Clinical Improvement was used in NCT04707534?"*
- **Expected**: `dex_human_0275217.pdf` (`human_clinical_trial`)
- **Retrieved evidence (baseline)**: Rank 2 came from `ibuprofen_human_0104473.pdf` (`Top-3 Precision = 0.6667`).
- **Why baseline was insufficient**: Dense embeddings diluted the exact registry identifier `NCT04707534` with generic "primary outcome" semantics shared across trials.
- **How the upgraded pipeline handled it**: Biomedical-aware BM25 tokenization preserved `nct04707534` verbatim, and reranking + evidence prioritization yielded 3/3 chunks from `dex_human_0275217.pdf`.
- **Relevant evidence category**: `human_clinical_trial`
- **Final outcome**: `Top-3 Precision: 0.6667 → 1.0000`, `MRR = 1.00`.

### Example 5 — Q07: Animal Study Displaced by Human RCT Between Intermediate & Final Stages
- **Question**: *"What are the clinical outcomes and safety of dexamethasone treatment for lung inflammation and pneumonia?"*
- **Expected**: `dex_human_0275217.pdf` (`human_clinical_trial`)
- **Retrieved evidence**: `hybrid_only` placed `dex_animal_0058275.pdf` (rat bleomycin lung injury immunoliposome study) at rank 1 (`MRR = 0.50`, `Top-3 Precision = 0.6667`); `hybrid_rerank` still had a non-human chunk in top-3 (`Top-3 Precision = 0.6667`).
- **Why intermediate stages were insufficient**: Both studies extensively discuss dexamethasone, lung injury/inflammation, and safety.
- **How the upgraded pipeline handled it**: Stage 3 recognized `dex_human_0275217.pdf` via structured metadata (`pub_types=clinical_trial`) + title/cohort cues (`confidence=1.00`) and demoted `dex_animal_0058275.pdf` (`animal_study`, `confidence=1.00`).
- **Relevant evidence category**: `human_clinical_trial`
- **Final outcome**: `MRR: 0.50 (hybrid) → 1.00 (upgraded)`, `Top-3 Precision: 0.6667 → 1.0000`.

### Example 6 — Q36 & Q39: Preclinical Queries Preserved Without Silent Evidence Loss
- **Q36**: *"How did acetaminophen cytotoxicity compare between mouse macrophage J774.2 cells and human hepatoma HepG2 cells?"*
  - Expected: `apap_preclinical_0145965.pdf` (`preclinical`).
  - Baseline leaked `apap_animal_0191353.pdf` into rank 3 (`Top-3 Precision = 0.6667`).
  - Upgraded pipeline **retained** the preclinical chunks (did not discard them) and lifted all top-3 slots to `apap_preclinical_0145965.pdf` (`Top-3 Precision = 1.0000`).
- **Q39**: *"Which intracellular apoptotic signaling pathways mediate cardioprotection against doxorubicin in H9c2 cells?"*
  - Expected: `doxo_preclinical_0064526.pdf` (`preclinical`).
  - Baseline leaked `doxo_animal_0048398.pdf` into rank 2 (`Top-3 Precision = 0.6667`).
  - Upgraded pipeline achieved `Top-3 Precision = 1.0000` with the actual Western blot / H9c2 signaling passage at rank 1.
- **Final outcome**: Confirms that `prioritize` mode improves clinical queries **without** destroying preclinical retrieval when no human trial matches.

---

## Genuine Regression Observed

### Example 7 — Q43: Unconditional Human-Trial Bonus Over-Promoted Unrelated Human Study
- **Question**: *"What cytokine profile (TNF-alpha, IFN-gamma, IL-10) characterizes host-derived macrophages in skin graft-versus-host disease?"*
- **Expected**: `dex_preclinical_0096252.pdf` (`preclinical`)
- **Retrieved evidence**:
  - `baseline_mmr`: `Top-3 Precision = 1.0000`, `MRR = 1.00` (all 3 from `dex_preclinical_0096252.pdf`).
  - `hybrid_rerank`: `Top-3 Precision = 0.6667`, `MRR = 1.00` (`dex_preclinical_0096252.pdf` still rank 1).
  - `upgraded_full`: `doxo_human_0124988.pdf` jumped to ranks 1–2 (`MRR = 0.3333`, `Top-3 Precision = 0.3333`)!
- **Why this regression occurred**: `doxo_human_0124988.pdf` discusses `TNF-alpha` levels in cancer patients, so the MiniLM reranker gave it a competitive score; our **query-agnostic** additive bonus (`+1.5` human clinical trial vs. `-1.0` preclinical, a `2.5` logit gap) pushed the wrong paper ahead of the GVHD macrophage study.
- **Actionable takeaway for future work**: Make the evidence-type bonus **query-intent-aware** (reduce or disable the human-trial boost when the question explicitly references preclinical/cell/animal entities such as `macrophages`, `HepG2`, `H9c2`, `mice`, `rats`, or `in vitro`) and tighten the default logit bonus gap.

---

## Classifier Error Note (`13/14 = 92.9%`)

Only one paper was not matched to its ground-truth label:
- **`metformin_preclinical_0206764.pdf`** (ground truth: `preclinical`, predicted: `unknown`, `confidence=0.0`, `source=fallback_unknown`).
- **Reason**: Its title and first two chunks emphasize *"metformin reveals a mitochondrial copper addiction of mesenchymal cancer cells"* and chemical probe design without explicitly containing our lexicon's narrower cell-line/assay terms (`in vitro`, `HepG2`, `MTT assay`, etc.).
- **Safety property verified**: It safely fell back to **`unknown`** rather than being misclassified as `human_clinical_trial` or `animal_study`.
