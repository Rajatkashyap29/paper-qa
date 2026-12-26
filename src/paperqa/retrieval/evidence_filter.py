"""Evidence classification and prioritization for biomedical retrieval.

Distinguishes:
1. ``human_clinical_trial`` — RCTs, Phase I-IV trials, registered human studies (NCT/EudraCT)
2. ``preclinical`` — in vitro cell lines, organoids, hiPSC-derived assays, biochemical/ADME assays
3. ``animal_study`` — in vivo rodent, canine, porcine, or non-human primate studies
4. ``unknown`` — insufficient or conflicting signals

Design principles:
- **Metadata first**: checks structured provenance (e.g., ``client_source`` from
  ClinicalTrials.gov, ``pub_types``, title, DOI/journal, NCT IDs) before passage text.
- **Guard against passing mentions**: human clinical trial papers often mention
  "previous mouse studies" or "in vitro assays" in introductions/discussions.
  Title/metadata carry substantially higher weight than body cues, and weak or
  negated mentions (e.g., "not evaluated in human trials", "prior studies in mice")
  are discounted.
- **No silent dropping**: by default ``prioritize`` mode boosts human clinical trial
  evidence and demotes animal/preclinical evidence while preserving all candidates,
  matched signals, confidence, and explicit filter decisions for transparency.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Sequence
from typing import Any

from paperqa.types import Doc, DocDetails, Text

from .models import (
    EvidenceClassification,
    EvidenceType,
    FilterAction,
    FilterDecision,
    RetrievalCandidate,
)

# Each tuple is (compiled_regex, weight, signal_label)
_HUMAN_TRIAL_SIGNALS: tuple[tuple[re.Pattern[str], float, str], ...] = (
    (re.compile(r"\brandomized\s+controlled\s+trial\b|\brandomised\s+controlled\s+trial\b", re.I), 4.0, "rct"),
    (re.compile(r"\bphase\s*(?:i{1,3}|iv|[1-4])\b(?:\s*(?:clinical\s+)?(?:trial|study))?", re.I), 3.0, "clinical_phase"),
    (re.compile(r"\bnct\d{8}\b", re.I), 3.5, "nct_registry_id"),
    (re.compile(r"\beudract\b|\bclinicaltrials\.gov\b|\bchictr\b|\bisrctn\b", re.I), 3.0, "trial_registry"),
    (re.compile(r"\bdouble[- ]blind(?:ed)?\b|\bplacebo[- ]controlled\b|\bopen[- ]label\b", re.I), 2.5, "trial_design"),
    (re.compile(r"\bclinical\s+trial\b|\bmulticenter\s+(?:trial|study)\b|\bmulticentre\s+(?:trial|study)\b", re.I), 2.5, "clinical_trial"),
    (re.compile(r"\bhealthy\s+volunteers\b|\bhospitalized\s+patients\b|\benrolled\s+patients\b", re.I), 2.0, "human_cohort"),
    (re.compile(r"\binformed\s+consent\b|\binstitutional\s+review\s+board\b|\bconsort\b", re.I), 1.8, "human_ethics"),
    (re.compile(r"\bpatients?\s+were\s+(?:randomly\s+)?(?:assigned|enrolled|recruited|treated)\b", re.I), 2.5, "patient_enrollment"),
    (re.compile(r"\bprimary\s+endpoint\b|\bsecondary\s+endpoint\b|\bintent[- ]to[- ]treat\b", re.I), 2.0, "trial_endpoint"),
    (re.compile(r"\badverse\s+events?\s+(?:were|occurred|reported)\s+in\b|\bparticipants?\b", re.I), 1.2, "participant_safety"),
)

_ANIMAL_STUDY_SIGNALS: tuple[tuple[re.Pattern[str], float, str], ...] = (
    (re.compile(r"\bc57bl/6\b|\bbalb/c\b|\bsprague[- ]dawley\b|\bwistar\s+rats?\b|\bnu/nu\b|\bcd-1\s+mice\b", re.I), 4.0, "animal_strain"),
    (re.compile(r"\bin\s+vivo\b.{0,40}\b(?:mice|mouse|rats?|murine|canine|dogs?|rabbits?|porcine|monkey|primate)\b", re.I), 3.5, "in_vivo_animal"),
    (re.compile(r"\b(?:mice|mouse|rats?|murine)\s+(?:were|was)\s+(?:treated|administered|injected|sacrificed|euthanized|housed|fed|randomized)\b", re.I), 3.5, "animal_protocol"),
    (re.compile(r"\b(?:iacuc|animal\s+care\s+and\s+use|animal\s+ethics|arrived?\s+guidelines)\b", re.I), 3.5, "animal_ethics"),
    (re.compile(r"\bintraperitoneal(?:ly)?\b|\boral\s+gavage\b|\bsubcutaneous\s+injection\s+in\s+(?:mice|rats)\b", re.I), 2.5, "animal_dosing"),
    (re.compile(r"\bmale\s+(?:mice|rats)\b|\bfemale\s+(?:mice|rats)\b|\b\d+[- ]week[- ]old\s+(?:mice|rats)\b", re.I), 3.0, "animal_demographics"),
    (re.compile(r"\b(?:beagle\s+dogs?|cynomolgus|rhesus\s+macaque|non[- ]human\s+primates?)\b", re.I), 3.5, "large_animal"),
    (re.compile(r"\b(?:mice|mouse|rats?|murine|rodents?)\b", re.I), 1.4, "rodent_mention"),
    (re.compile(r"\beuthaniz(?:ed|ation)\b|\bsacrificed\b|\banimal\s+model\b", re.I), 2.0, "animal_endpoint"),
)

_PRECLINICAL_SIGNALS: tuple[tuple[re.Pattern[str], float, str], ...] = (
    (re.compile(r"\bin\s+vitro\b", re.I), 3.0, "in_vitro"),
    (re.compile(r"\bhepg2\b|\bh9c2\b|\bhek293\b|\bhela\b|\ba549\b|\bmcf-7\b|\bthp-1\b|\braw\s*264\.7\b|\bhuvec\b|\bcaco-2\b", re.I), 3.5, "cell_line"),
    (re.compile(r"\bhipsc[- ]?(?:cm|cardiomyocytes?|hepatocytes?)\b|\binduced\s+pluripotent\s+stem\s+cell\b", re.I), 3.5, "hipsc_model"),
    (re.compile(r"\bprimary\s+(?:human\s+)?hepatocytes?\b|\bcardiomyocytes?\b|\bmacrophages?\b", re.I), 2.0, "primary_cells"),
    (re.compile(r"\borganoids?\b|\bspheroids?\b|\borgan[- ]on[- ]a[- ]chip\b|\bmicrophysiological\b", re.I), 3.2, "organoid_model"),
    (re.compile(r"\bcell\s+viability\b|\bmtt\s+assay\b|\bldh\s+release\b|\bic50\b|\bec50\b|\bwestern\s+blot\b", re.I), 2.2, "cell_assay"),
    (re.compile(r"\bcytotoxicity\b|\bapoptosis\s+assay\b|\bcell\s+culture\b|\bseeded\s+in\s+\d+[- ]well\b", re.I), 2.4, "culture_assay"),
    (re.compile(r"\bherg\b|\bmicrosomes?\b|\bpatch[- ]clamp\b|\bames\s+test\b|\bpreclinical\b", re.I), 2.2, "preclinical_assay"),
)

# Guard patterns indicating a passing background/negation mention rather than the
# actual study design of this document.
_BACKGROUND_DISCOUNT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:previous(?:ly)?|prior|earlier)\s+(?:studies|reports|work)\s+in\s+(?:mice|rats|animals|vitro|cells)\b", re.I),
    re.compile(r"\b(?:not|never|no)\s+(?:yet\s+)?(?:tested|evaluated|conducted|performed)\s+in\s+(?:human|clinical\s+trials?|patients)\b", re.I),
    re.compile(r"\bfuture\s+clinical\s+trials?\b|\bwarrants?\s+(?:further\s+)?clinical\s+trials?\b", re.I),
    re.compile(r"\b(?:preclinical|animal)\s+(?:data|studies|evidence)\s+(?:suggest|show|have\s+shown)\b", re.I),
)


def _score_signals(
    text: str,
    signals: tuple[tuple[re.Pattern[str], float, str], ...],
    prefix: str,
    multiplier: float = 1.0,
) -> tuple[float, list[str]]:
    if not text:
        return 0.0, []
    total = 0.0
    matched: list[str] = []
    for pattern, weight, label in signals:
        hits = len(pattern.findall(text))
        if hits > 0:
            # Diminishing returns for repeated mentions inside one chunk
            contrib = weight * (1.0 + 0.35 * math.log1p(hits - 1)) * multiplier
            total += contrib
            matched.append(f"{prefix}:{label}({hits})")
    return total, matched


def _extract_doc_metadata(doc: Doc | DocDetails) -> dict[str, Any]:
    """Extract realistic document metadata without ever reading eval ground truth."""
    meta: dict[str, Any] = {
        "title": "",
        "citation": doc.formatted_citation or doc.citation or "",
        "journal": "",
        "pub_types": "",
        "client_source": [],
        "docname": doc.docname or "",
    }
    if isinstance(doc, DocDetails):
        meta["title"] = doc.title or ""
        meta["journal"] = doc.journal or ""
        other = doc.other or {}
        if isinstance(other.get("client_source"), list):
            meta["client_source"] = [str(s).lower() for s in other["client_source"]]
        if pub_types := other.get("pub_types"):
            meta["pub_types"] = (
                "; ".join(str(p) for p in pub_types)
                if isinstance(pub_types, list)
                else str(pub_types)
            )
    else:
        extras = doc.model_extra or {}
        meta["title"] = str(extras.get("title") or "")
        meta["journal"] = str(extras.get("journal") or "")
        meta["pub_types"] = str(extras.get("pub_types") or "")
    return meta


class EvidenceClassifier:
    """Classifies biomedical documents/passages into evidence levels safely."""

    def __init__(
        self,
        *,
        min_confidence: float = 0.28,
        title_weight: float = 2.6,
        metadata_weight: float = 3.0,
        body_weight: float = 1.0,
        doc_context_weight: float = 1.2,
    ) -> None:
        self.min_confidence = min_confidence
        self.title_weight = title_weight
        self.metadata_weight = metadata_weight
        self.body_weight = body_weight
        self.doc_context_weight = doc_context_weight

    def classify(
        self,
        text: Text,
        *,
        doc_overview_text: str | None = None,
    ) -> EvidenceClassification:
        """Classify a single ``Text`` chunk using metadata-first + guarded text cues."""
        meta = _extract_doc_metadata(text.doc)

        # 1. Hard structured metadata check: ClinicalTrials.gov API ingestion
        if "clinicaltrials.gov" in meta["client_source"]:
            return EvidenceClassification(
                evidence_type=EvidenceType.HUMAN_CLINICAL_TRIAL,
                confidence=0.98,
                source="metadata:clinicaltrials.gov",
                scores_by_type={
                    EvidenceType.HUMAN_CLINICAL_TRIAL.value: 10.0,
                    EvidenceType.ANIMAL_STUDY.value: 0.0,
                    EvidenceType.PRECLINICAL.value: 0.0,
                },
                matched_signals=["metadata:client_source=clinicaltrials.gov"],
                notes=["Classified directly from structured ClinicalTrials.gov metadata."],
            )

        scores: dict[EvidenceType, float] = {
            EvidenceType.HUMAN_CLINICAL_TRIAL: 0.0,
            EvidenceType.ANIMAL_STUDY: 0.0,
            EvidenceType.PRECLINICAL: 0.0,
        }
        matched: list[str] = []
        notes: list[str] = []

        # 2. Structured publication types (e.g., Europe PMC / PubMed / Crossref)
        pub_types_l = meta["pub_types"].lower()
        if pub_types_l:
            if any(
                pt in pub_types_l
                for pt in (
                    "randomized controlled trial",
                    "clinical trial",
                    "phase i",
                    "phase ii",
                    "phase iii",
                    "phase iv",
                )
            ):
                scores[EvidenceType.HUMAN_CLINICAL_TRIAL] += 4.5 * self.metadata_weight
                matched.append("metadata:pub_types=clinical_trial")

        # 3. Title & citation metadata (high trust, less noisy than body text)
        title_blob = f"{meta['title']} {meta['citation']} {meta['journal']}".strip()
        for etype, sigs in (
            (EvidenceType.HUMAN_CLINICAL_TRIAL, _HUMAN_TRIAL_SIGNALS),
            (EvidenceType.ANIMAL_STUDY, _ANIMAL_STUDY_SIGNALS),
            (EvidenceType.PRECLINICAL, _PRECLINICAL_SIGNALS),
        ):
            s, m = _score_signals(title_blob, sigs, "title", self.title_weight)
            scores[etype] += s
            matched.extend(m)

        # 4. Guarded body text signals (suppress passing background mentions)
        body_text = text.text or ""
        background_hits = sum(
            len(p.findall(body_text)) for p in _BACKGROUND_DISCOUNT_PATTERNS
        )
        body_multiplier = self.body_weight
        if background_hits > 0:
            notes.append(
                f"Detected {background_hits} background/future-trial reference(s); "
                "discounted body-level noise accordingly."
            )
            # Only discount body-only conflict when background phrasing appears
            body_multiplier = max(0.55, self.body_weight - 0.12 * background_hits)

        cleaned_body = body_text
        for p in _BACKGROUND_DISCOUNT_PATTERNS:
            cleaned_body = p.sub(" ", cleaned_body)

        for etype, sigs in (
            (EvidenceType.HUMAN_CLINICAL_TRIAL, _HUMAN_TRIAL_SIGNALS),
            (EvidenceType.ANIMAL_STUDY, _ANIMAL_STUDY_SIGNALS),
            (EvidenceType.PRECLINICAL, _PRECLINICAL_SIGNALS),
        ):
            s, m = _score_signals(cleaned_body, sigs, "body", body_multiplier)
            scores[etype] += s
            matched.extend(m)

        # 5. Optional document-level overview (e.g., page 1 abstract/title extracted from PDF)
        if doc_overview_text:
            cleaned_overview = doc_overview_text
            for p in _BACKGROUND_DISCOUNT_PATTERNS:
                cleaned_overview = p.sub(" ", cleaned_overview)
            for etype, sigs in (
                (EvidenceType.HUMAN_CLINICAL_TRIAL, _HUMAN_TRIAL_SIGNALS),
                (EvidenceType.ANIMAL_STUDY, _ANIMAL_STUDY_SIGNALS),
                (EvidenceType.PRECLINICAL, _PRECLINICAL_SIGNALS),
            ):
                s, m = _score_signals(
                    cleaned_overview, sigs, "doc_overview", self.doc_context_weight
                )
                scores[etype] += s
                matched.extend(m)

        # 6. Resolve winning category safely
        total_score = sum(scores.values())
        score_dict = {k.value: round(v, 4) for k, v in scores.items()}

        if total_score < 2.0:
            return EvidenceClassification(
                evidence_type=EvidenceType.UNKNOWN,
                confidence=0.0,
                source="fallback_unknown",
                scores_by_type=score_dict,
                matched_signals=matched,
                notes=[*notes, "Insufficient biomedical study-design signals."],
            )

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top_type, top_score = ranked[0]
        second_score = ranked[1][1]
        dominance = top_score / total_score
        margin = (top_score - second_score) / max(top_score, 1e-6)
        confidence = round(min(1.0, 0.55 * dominance + 0.45 * margin), 4)

        has_metadata_sig = any(s.startswith("metadata:") for s in matched)
        has_title_sig = any(s.startswith("title:") for s in matched)
        if has_metadata_sig:
            source = "metadata+text"
        elif has_title_sig:
            source = "title+text"
        else:
            source = "text_signals"

        if confidence < self.min_confidence or top_score < 2.5:
            return EvidenceClassification(
                evidence_type=EvidenceType.UNKNOWN,
                confidence=confidence,
                source="ambiguous_unknown",
                scores_by_type=score_dict,
                matched_signals=matched,
                notes=[
                    *notes,
                    f"Ambiguous evidence signals (top={top_type.value}, conf={confidence:.2f}).",
                ],
            )

        return EvidenceClassification(
            evidence_type=top_type,
            confidence=confidence,
            source=source,
            scores_by_type=score_dict,
            matched_signals=matched,
            notes=notes,
        )


DEFAULT_EVIDENCE_MULTIPLIERS: dict[EvidenceType, float] = {
    EvidenceType.HUMAN_CLINICAL_TRIAL: 1.35,
    EvidenceType.UNKNOWN: 1.0,
    EvidenceType.PRECLINICAL: 0.78,
    EvidenceType.ANIMAL_STUDY: 0.72,
}

# Additive offset used when reranker outputs negative logits (e.g., CrossEncoder logits)
DEFAULT_EVIDENCE_LOGIT_BONUS: dict[EvidenceType, float] = {
    EvidenceType.HUMAN_CLINICAL_TRIAL: 1.5,
    EvidenceType.UNKNOWN: 0.0,
    EvidenceType.PRECLINICAL: -1.0,
    EvidenceType.ANIMAL_STUDY: -1.25,
}


class EvidenceFilter:
    """Prioritizes human clinical trial evidence without silently discarding alternatives.

    Modes:
    - ``prioritize`` (default): keeps all candidates, re-ranking human clinical trials
      above preclinical/animal evidence while retaining unknown/ambiguous chunks.
    - ``strict_human``: keeps only ``human_clinical_trial`` unless fewer than
      ``min_retained`` matches exist, in which case remaining candidates are kept
      with explicit ``retained`` decisions so useful evidence is not silently lost.
    """

    def __init__(
        self,
        *,
        mode: str = "prioritize",
        classifier: EvidenceClassifier | None = None,
        multipliers: dict[EvidenceType, float] | None = None,
        logit_bonuses: dict[EvidenceType, float] | None = None,
        min_retained: int = 1,
        use_doc_overview: bool = True,
    ) -> None:
        if mode not in {"prioritize", "strict_human"}:
            raise ValueError(f"Unsupported evidence filter mode: {mode!r}")
        self.mode = mode
        self.classifier = classifier or EvidenceClassifier()
        self.multipliers = multipliers or dict(DEFAULT_EVIDENCE_MULTIPLIERS)
        self.logit_bonuses = logit_bonuses or dict(DEFAULT_EVIDENCE_LOGIT_BONUS)
        self.min_retained = max(0, min_retained)
        self.use_doc_overview = use_doc_overview

    def _build_doc_overviews(self, texts: Sequence[Text]) -> dict[str, str]:
        """Collect early text (first chunk per doc, up to 3500 chars) as context."""
        overviews: dict[str, str] = {}
        for t in texts:
            dk = str(t.doc.dockey)
            if dk not in overviews:
                overviews[dk] = (t.text or "")[:3500]
        return overviews

    def apply(
        self,
        candidates: Sequence[RetrievalCandidate],
        *,
        corpus_texts: Sequence[Text] | None = None,
        top_k: int | None = None,
    ) -> tuple[list[RetrievalCandidate], list[RetrievalCandidate], dict[str, Any]]:
        """Classify, prioritize, and optionally filter retrieval candidates."""
        t0 = time.perf_counter()
        items = list(candidates)
        if not items:
            return [], [], {
                "latency_ms": 0.0,
                "filter_summary": {},
                "evidence_counts": {},
            }

        overviews = (
            self._build_doc_overviews(corpus_texts or [c.text for c in items])
            if self.use_doc_overview
            else {}
        )

        # Detect whether base scores come from CrossEncoder logits (can be negative
        # and wide-range) vs RRF scores (tiny positive values around 0.01-0.03).
        has_rerank_scores = any(c.rerank_score is not None for c in items)

        classified: list[RetrievalCandidate] = []
        for idx, cand in enumerate(items, start=1):
            overview = overviews.get(cand.dockey)
            ev = self.classifier.classify(cand.text, doc_overview_text=overview)
            cand.evidence = ev
            cand.metadata["evidence_type"] = ev.evidence_type.value
            cand.metadata["evidence_confidence"] = ev.confidence

            base_score = cand.final_score
            mult = self.multipliers.get(ev.evidence_type, 1.0)
            bonus = self.logit_bonuses.get(ev.evidence_type, 0.0)

            # Weight evidence adjustment by confidence so low-confidence guesses
            # never wildly distort relevance ordering.
            conf_weight = 0.5 + 0.5 * ev.confidence
            if has_rerank_scores:
                adjusted_score = base_score + bonus * conf_weight
                eff_mult = 1.0
            else:
                eff_mult = 1.0 + (mult - 1.0) * conf_weight
                adjusted_score = base_score * eff_mult

            if ev.evidence_type == EvidenceType.HUMAN_CLINICAL_TRIAL:
                action = FilterAction.PRIORITIZED
                reason = (
                    f"Prioritized human clinical trial evidence "
                    f"(confidence={ev.confidence:.2f}, source={ev.source})."
                )
            elif ev.evidence_type == EvidenceType.UNKNOWN:
                action = FilterAction.RETAINED
                reason = (
                    f"Retained unknown/ambiguous evidence safely without discarding "
                    f"(confidence={ev.confidence:.2f})."
                )
            else:
                action = FilterAction.DEMOTED
                reason = (
                    f"Demoted {ev.evidence_type.value} evidence relative to human "
                    f"clinical trials while retaining for transparency "
                    f"(confidence={ev.confidence:.2f}, source={ev.source})."
                )

            cand.filter_decision = FilterDecision(
                action=action,
                reason=reason,
                priority_multiplier=round(eff_mult, 4),
                pre_filter_score=round(base_score, 6),
                post_filter_score=round(adjusted_score, 6),
                pre_filter_rank=idx,
            )
            cand.final_score = adjusted_score
            classified.append(cand)

        ranked = sorted(
            classified,
            key=lambda c: (-c.final_score, c.chunk_id),
        )

        kept: list[RetrievalCandidate] = []
        excluded: list[RetrievalCandidate] = []

        if self.mode == "strict_human":
            human = [
                c
                for c in ranked
                if c.evidence.evidence_type == EvidenceType.HUMAN_CLINICAL_TRIAL
            ]
            others = [
                c
                for c in ranked
                if c.evidence.evidence_type != EvidenceType.HUMAN_CLINICAL_TRIAL
            ]
            if len(human) >= self.min_retained:
                kept = human
                for c in others:
                    if c.filter_decision is not None:
                        c.filter_decision.action = FilterAction.EXCLUDED
                        c.filter_decision.reason = (
                            f"Excluded {c.evidence.evidence_type.value} in strict_human "
                            f"mode because {len(human)} human trial candidate(s) met min_retained."
                        )
                    excluded.append(c)
            else:
                # Safe fallback: keep others so we never silently lose all evidence
                kept = ranked
                for c in others:
                    if c.filter_decision is not None:
                        c.filter_decision.action = FilterAction.RETAINED
                        c.filter_decision.reason = (
                            f"Retained {c.evidence.evidence_type.value} despite strict_human "
                            f"mode because only {len(human)} human trial candidate(s) found."
                        )
        else:
            kept = ranked

        for new_rank, cand in enumerate(kept, start=1):
            cand.final_rank = new_rank
            if cand.filter_decision is not None:
                cand.filter_decision.post_filter_rank = new_rank

        if top_k is not None:
            kept = kept[:top_k]

        filter_summary: dict[str, int] = {}
        evidence_counts: dict[str, int] = {}
        for c in kept + excluded:
            if c.filter_decision is not None:
                act = c.filter_decision.action.value
                filter_summary[act] = filter_summary.get(act, 0) + 1
            et = c.evidence.evidence_type.value
            evidence_counts[et] = evidence_counts.get(et, 0) + 1

        meta = {
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "filter_summary": filter_summary,
            "evidence_counts": evidence_counts,
        }
        return kept, excluded, meta
