"""Download open-access biomedical PDFs via PLOS Search API + Europe PMC metadata.

Uses PLOS's official open-access CC-BY PDF endpoints (no scraping or bot bypass)
and enriches each document with Europe PMC / PubMed metadata (`pmcid`, `pmid`,
`pub_types`, citations).

Corpus design (14 target papers across overlapping drug-safety topics):
- 6 human_clinical_trial PDFs (doxorubicin, acetaminophen, metformin, dexamethasone,
  semaglutide/GLP-1, ibuprofen)
- 4 animal_study PDFs (doxorubicin, acetaminophen, metformin, dexamethasone)
- 4 preclinical PDFs (doxorubicin, acetaminophen, metformin, dexamethasone)

Overlapping drugs across study types allow genuine cross-species and
cross-study-design retrieval & evidence-filtering error analysis.

Usage:
    .venv\\Scripts\\python.exe scripts\\download_papers.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import fitz  # pymupdf
import httpx

PLOS_SEARCH_URL = "https://api.plos.org/search"
EUROPEPMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
REPO_ROOT = Path(__file__).resolve().parent.parent
PAPERS_DIR = REPO_ROOT / "data" / "papers"
MANIFEST_PATH = PAPERS_DIR / "manifest.csv"
METADATA_JSON_PATH = PAPERS_DIR / "corpus_metadata.json"

_PLOS_JOURNAL_PATH: dict[str, str] = {
    "PLoS ONE": "plosone",
    "PLOS ONE": "plosone",
    "PLOS One": "plosone",
    "PLoS Medicine": "plosmedicine",
    "PLOS Medicine": "plosmedicine",
    "PLoS Biology": "plosbiology",
    "PLOS Biology": "plosbiology",
    "PLoS Genetics": "plosgenetics",
    "PLOS Genetics": "plosgenetics",
    "PLoS Pathogens": "plospathogens",
    "PLOS Pathogens": "plospathogens",
    "PLoS Computational Biology": "ploscompbiol",
    "PLOS Computational Biology": "ploscompbiol",
    "PLoS Neglected Tropical Diseases": "plosntds",
    "PLOS Neglected Tropical Diseases": "plosntds",
}


@dataclass(frozen=True)
class TopicSpec:
    slot_id: str
    topic: str
    evidence_label: str
    plos_query: str
    must_match_title: tuple[str, ...]
    must_match_any: tuple[str, ...]
    avoid_title: tuple[str, ...] = ("meta-analysis", "systematic review", "protocol", "mice", "rats")
    min_pages: int = 4
    max_pages: int = 35


TOPIC_SPECS: list[TopicSpec] = [
    # --- Human Clinical Trials (6) ---
    TopicSpec(
        slot_id="doxo_human",
        topic="doxorubicin_cardiotoxicity",
        evidence_label="human_clinical_trial",
        plos_query='title:doxorubicin AND (abstract:randomized OR abstract:trial OR abstract:"clinical trial") AND (abstract:cardiotoxicity OR abstract:cardiac OR abstract:heart) AND doc_type:full',
        must_match_title=("doxorubicin",),
        must_match_any=("randomized", "clinical trial", "patients", "phase"),
        avoid_title=("meta-analysis", "systematic review", "protocol", "mice", "mouse", "rats", "rat", "murine", "in vitro", "h9c2", "cell"),
    ),
    TopicSpec(
        slot_id="apap_human",
        topic="acetaminophen_hepatotoxicity",
        evidence_label="human_clinical_trial",
        plos_query='(title:acetaminophen OR title:paracetamol) AND (abstract:randomized OR abstract:"clinical trial") AND (abstract:liver OR abstract:hepatotoxicity OR abstract:hepatic OR abstract:overdose) AND doc_type:full',
        must_match_title=("acetaminophen", "paracetamol"),
        must_match_any=("randomized", "clinical trial", "patients", "volunteers"),
        avoid_title=("meta-analysis", "systematic review", "protocol", "mice", "mouse", "rats", "rat", "murine", "in vitro", "hepg2", "zebrafish"),
    ),
    TopicSpec(
        slot_id="metformin_human",
        topic="metformin_safety",
        evidence_label="human_clinical_trial",
        plos_query='title:metformin AND (title:randomized OR title:trial OR title:safety) AND abstract:patients AND doc_type:full',
        must_match_title=("metformin",),
        must_match_any=("randomized", "placebo", "clinical trial", "patients"),
        avoid_title=("meta-analysis", "systematic review", "protocol", "mice", "mouse", "rats", "rat", "murine", "in vitro", "cell"),
    ),
    TopicSpec(
        slot_id="dex_human",
        topic="dexamethasone_safety",
        evidence_label="human_clinical_trial",
        plos_query='title:dexamethasone AND (title:trial OR title:randomized OR title:COVID-19 OR title:safety) AND abstract:patients AND doc_type:full',
        must_match_title=("dexamethasone",),
        must_match_any=("randomized", "clinical trial", "patients", "placebo"),
        avoid_title=("meta-analysis", "systematic review", "protocol", "mice", "mouse", "rats", "rat", "murine", "in vitro", "rabbits", "canine"),
    ),
    TopicSpec(
        slot_id="aspirin_human",
        topic="aspirin_safety",
        evidence_label="human_clinical_trial",
        plos_query='title:aspirin AND (title:randomized OR title:trial OR title:bleeding OR title:safety) AND abstract:patients AND doc_type:full',
        must_match_title=("aspirin",),
        must_match_any=("randomized", "clinical trial", "patients", "placebo"),
        avoid_title=("meta-analysis", "systematic review", "protocol", "mice", "mouse", "rats", "rat", "murine", "in vitro"),
    ),
    TopicSpec(
        slot_id="ibuprofen_human",
        topic="ibuprofen_safety",
        evidence_label="human_clinical_trial",
        plos_query='title:ibuprofen AND (abstract:randomized OR abstract:"clinical trial") AND (abstract:adverse OR abstract:safety OR abstract:pain OR abstract:renal) AND doc_type:full',
        must_match_title=("ibuprofen",),
        must_match_any=("randomized", "clinical trial", "patients", "placebo"),
        avoid_title=("meta-analysis", "systematic review", "protocol", "mice", "mouse", "rats", "rat", "murine", "in vitro", "dog", "canine", "horse"),
    ),
    # --- Animal Studies (4) ---
    TopicSpec(
        slot_id="doxo_animal",
        topic="doxorubicin_cardiotoxicity",
        evidence_label="animal_study",
        plos_query='title:doxorubicin AND (title:cardiotoxicity OR title:cardiac) AND (title:mice OR title:rats OR title:rat OR title:mouse) AND doc_type:full',
        must_match_title=("doxorubicin",),
        must_match_any=("mice", "mouse", "rats", "rat", "murine"),
        avoid_title=("meta-analysis", "systematic review", "randomized", "clinical trial", "patient"),
    ),
    TopicSpec(
        slot_id="apap_animal",
        topic="acetaminophen_hepatotoxicity",
        evidence_label="animal_study",
        plos_query='(title:acetaminophen OR title:paracetamol) AND (title:hepatotoxicity OR title:liver) AND (title:mice OR title:rats OR title:rat OR title:mouse) AND doc_type:full',
        must_match_title=("acetaminophen", "paracetamol"),
        must_match_any=("mice", "mouse", "rats", "rat", "murine"),
        avoid_title=("meta-analysis", "systematic review", "randomized", "clinical trial", "patient"),
    ),
    TopicSpec(
        slot_id="metformin_animal",
        topic="metformin_safety",
        evidence_label="animal_study",
        plos_query='title:metformin AND (title:mice OR title:rats OR title:rat OR title:mouse) AND (abstract:liver OR abstract:kidney OR abstract:toxicity OR abstract:safety OR abstract:heart) AND doc_type:full',
        must_match_title=("metformin",),
        must_match_any=("mice", "mouse", "rats", "rat", "murine"),
        avoid_title=("meta-analysis", "systematic review", "randomized", "clinical trial", "patient"),
    ),
    TopicSpec(
        slot_id="dex_animal",
        topic="dexamethasone_safety",
        evidence_label="animal_study",
        plos_query='title:dexamethasone AND (title:mice OR title:rats OR title:rat OR title:mouse) AND (abstract:lung OR abstract:toxicity OR abstract:inflammation OR abstract:injury) AND doc_type:full',
        must_match_title=("dexamethasone",),
        must_match_any=("mice", "mouse", "rats", "rat", "murine"),
        avoid_title=("meta-analysis", "systematic review", "randomized", "clinical trial", "patient"),
    ),
    # --- Preclinical / In Vitro Studies (4) ---
    TopicSpec(
        slot_id="doxo_preclinical",
        topic="doxorubicin_cardiotoxicity",
        evidence_label="preclinical",
        plos_query='title:doxorubicin AND (title:cardiomyocytes OR title:H9c2 OR title:"in vitro" OR title:cardiotoxicity) AND (abstract:"in vitro" OR abstract:H9c2 OR abstract:hiPSC OR abstract:cytotoxicity) AND doc_type:full',
        must_match_title=("doxorubicin",),
        must_match_any=("in vitro", "cardiomyocyte", "h9c2", "hipsc", "cytotoxicity", "cell viability"),
        avoid_title=("meta-analysis", "systematic review", "randomized", "clinical trial", "patients", "mice", "rats"),
    ),
    TopicSpec(
        slot_id="apap_preclinical",
        topic="acetaminophen_hepatotoxicity",
        evidence_label="preclinical",
        plos_query='(title:acetaminophen OR title:paracetamol) AND (title:hepatocytes OR title:HepG2 OR title:"in vitro" OR title:organoid OR title:toxicity) AND (abstract:HepG2 OR abstract:hepatocytes OR abstract:"in vitro" OR abstract:cytotoxicity) AND doc_type:full',
        must_match_title=("acetaminophen", "paracetamol"),
        must_match_any=("in vitro", "hepg2", "hepatocyte", "organoid", "cytotoxicity", "cell"),
        avoid_title=("meta-analysis", "systematic review", "randomized", "clinical trial", "patients", "mice", "rats"),
    ),
    TopicSpec(
        slot_id="metformin_preclinical",
        topic="metformin_safety",
        evidence_label="preclinical",
        plos_query='title:metformin AND (title:"in vitro" OR title:hepatocytes OR title:cells OR title:mitochondrial OR title:cytotoxicity) AND (abstract:"in vitro" OR abstract:viability OR abstract:mitochondrial OR abstract:apoptosis) AND doc_type:full',
        must_match_title=("metformin",),
        must_match_any=("in vitro", "cell", "hepatocyte", "mitochondrial", "cytotoxicity"),
        avoid_title=("meta-analysis", "systematic review", "randomized", "clinical trial", "patients", "mice", "rats"),
    ),
    TopicSpec(
        slot_id="dex_preclinical",
        topic="dexamethasone_safety",
        evidence_label="preclinical",
        plos_query='title:dexamethasone AND (title:"in vitro" OR title:macrophages OR title:cells OR title:organoid OR title:cytotoxicity) AND (abstract:"in vitro" OR abstract:macrophage OR abstract:cytokine OR abstract:cell) AND doc_type:full',
        must_match_title=("dexamethasone",),
        must_match_any=("in vitro", "macrophage", "organoid", "cell", "cytokine"),
        avoid_title=("meta-analysis", "systematic review", "randomized", "clinical trial", "patients", "mice", "rats"),
    ),
]


def _plos_pdf_url(doi: str, journal: str) -> str:
    slug = _PLOS_JOURNAL_PATH.get(journal, "plosone")
    return f"https://journals.plos.org/{slug}/article/file?id={doi}&type=printable"


def _search_plos(client: httpx.Client, spec: TopicSpec) -> list[dict[str, Any]]:
    resp = client.get(
        PLOS_SEARCH_URL,
        params={
            "q": spec.plos_query,
            "fl": "id,title_display,author_display,journal,publication_date,abstract,article_type,score",
            "rows": 30,
            "wt": "json",
            "fq": 'article_type:"Research Article"',
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    docs = resp.json().get("response", {}).get("docs", [])
    out: list[dict[str, Any]] = []
    for d in docs:
        doi = str(d.get("id") or "")
        if not doi.startswith("10.1371/journal."):
            continue
        title = str(d.get("title_display") or "").strip()
        abstract = " ".join(d.get("abstract") or []) if isinstance(d.get("abstract"), list) else str(d.get("abstract") or "")
        title_l = title.lower()
        blob = f"{title_l} {abstract.lower()}"
        if not any(m in title_l for m in spec.must_match_title):
            continue
        if any(b in title_l for b in spec.avoid_title):
            continue
        if not any(g in blob for g in spec.must_match_any):
            continue
        out.append(
            {
                "doi": doi,
                "title": title,
                "authors": d.get("author_display") or [],
                "journal": str(d.get("journal") or "PLOS ONE"),
                "year": str(d.get("publication_date") or "")[:4],
                "abstract": abstract.strip(),
            }
        )
    return out


def _enrich_europepmc(client: httpx.Client, doi: str) -> dict[str, Any]:
    try:
        resp = client.get(
            EUROPEPMC_SEARCH_URL,
            params={"query": f'DOI:"{doi}"', "format": "json", "resultType": "core", "pageSize": 1},
            timeout=20.0,
        )
        if resp.status_code != 200:
            return {}
        results = resp.json().get("resultList", {}).get("result", [])
        if not results:
            return {}
        item = results[0]
        pub_types = (
            item.get("pubTypeList", {}).get("pubType", [])
            if isinstance(item.get("pubTypeList"), dict)
            else []
        )
        return {
            "pmcid": item.get("pmcid") or "",
            "pmid": item.get("pmid") or "",
            "pub_types": "; ".join(pub_types) if isinstance(pub_types, list) else str(pub_types),
            "cited_by_count": item.get("citedByCount") or 0,
        }
    except Exception:
        return {}


def _download_pdf(client: httpx.Client, url: str, dest: Path) -> bool:
    try:
        resp = client.get(url, follow_redirects=True, timeout=45.0)
        if resp.status_code != 200:
            return False
        data = resp.content
        if not data.startswith(b"%PDF-") or len(data) < 30_000:
            return False
        dest.write_bytes(data)
        return True
    except httpx.HTTPError:
        return False


def _validate_pdf(path: Path, min_pages: int, max_pages: int) -> tuple[bool, int, int]:
    try:
        doc = fitz.open(path)
        page_count = doc.page_count
        if page_count < min_pages or page_count > max_pages:
            doc.close()
            return False, page_count, 0
        total_chars = sum(len(page.get_text("text") or "") for page in doc)
        doc.close()
        if total_chars < 8_000:
            return False, page_count, total_chars
        return True, page_count, total_chars
    except Exception:
        return False, 0, 0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    used_dois: set[str] = set()

    with httpx.Client(timeout=45.0) as client:
        for spec in TOPIC_SPECS:
            print(f"[{spec.slot_id}] Searching PLOS ({spec.evidence_label} / {spec.topic})...")
            try:
                candidates = _search_plos(client, spec)
            except httpx.HTTPError as exc:
                print(f"  ERROR searching PLOS: {exc}")
                continue

            print(f"  Found {len(candidates)} filtered candidate(s)")
            selected = False
            for item in candidates:
                doi = item["doi"]
                if doi in used_dois:
                    continue
                short_id = doi.rsplit(".", maxsplit=1)[-1]
                filename = f"{spec.slot_id}_{short_id}.pdf"
                dest = PAPERS_DIR / filename
                url = _plos_pdf_url(doi, item["journal"])

                if not dest.exists():
                    if not _download_pdf(client, url, dest):
                        continue
                valid, page_count, total_chars = _validate_pdf(
                    dest, spec.min_pages, spec.max_pages
                )
                if not valid:
                    dest.unlink(missing_ok=True)
                    continue

                epmc = _enrich_europepmc(client, doi)
                authors_str = "; ".join(item["authors"]) if isinstance(item["authors"], list) else str(item["authors"])
                rec = {
                    "slot_id": spec.slot_id,
                    "file_location": filename,
                    "doi": doi,
                    "pmcid": epmc.get("pmcid", ""),
                    "pmid": epmc.get("pmid", ""),
                    "title": item["title"].rstrip("."),
                    "authors": authors_str,
                    "year": item["year"],
                    "journal": item["journal"],
                    "topic": spec.topic,
                    "ground_truth_evidence_type": spec.evidence_label,
                    "pub_types": epmc.get("pub_types", ""),
                    "cited_by_count": epmc.get("cited_by_count", 0),
                    "page_count": page_count,
                    "text_chars": total_chars,
                    "file_size_bytes": dest.stat().st_size,
                    "sha256": _sha256(dest),
                    "source_url": url,
                    "license": "CC-BY (PLOS Open Access)",
                    "abstract": item["abstract"],
                }
                records.append(rec)
                used_dois.add(doi)
                selected = True
                print(
                    f"  OK {filename} | {page_count}p | {total_chars} chars | "
                    f"year={rec['year']} | {rec['title'][:72]}"
                )
                time.sleep(0.25)
                break

            if not selected:
                print(f"  WARN: No valid PDF downloaded for slot {spec.slot_id}")

    if records:
        fieldnames = [
            "file_location",
            "title",
            "doi",
            "authors",
            "year",
            "journal",
            "pmcid",
            "pmid",
            "slot_id",
            "topic",
            "ground_truth_evidence_type",
            "pub_types",
            "cited_by_count",
            "page_count",
            "text_chars",
            "file_size_bytes",
            "sha256",
            "source_url",
            "license",
        ]
        with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in records:
                writer.writerow({k: r[k] for k in fieldnames})

        METADATA_JSON_PATH.write_text(
            json.dumps(
                {
                    "specs": [asdict(s) for s in TOPIC_SPECS],
                    "documents": records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nSaved {len(records)} open-access PDFs to {PAPERS_DIR}")
        print(f"Manifest: {MANIFEST_PATH}")
        return 0 if len(records) >= 10 else 1

    print("ERROR: No PDFs were downloaded.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
