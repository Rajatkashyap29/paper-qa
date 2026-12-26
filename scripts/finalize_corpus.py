"""Finalize the 14-paper open-access PLOS biomedical corpus.

Replaces the two non-RCT human search hits with verified PLOS randomized
clinical trials and adds the verified doxorubicin randomized clinical trial,
ensuring all four core drugs (doxorubicin, acetaminophen, metformin,
dexamethasone) have matched human RCT, animal, and preclinical papers.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import fitz  # pymupdf
import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPERS_DIR = REPO_ROOT / "data" / "papers"
MANIFEST_PATH = PAPERS_DIR / "manifest.csv"
METADATA_JSON_PATH = PAPERS_DIR / "corpus_metadata.json"

TO_REMOVE = (
    "apap_human_0233806.pdf",
    "aspirin_human_0134670.pdf",
)

TO_ADD = [
    {
        "slot_id": "doxo_human",
        "topic": "doxorubicin_cardiotoxicity",
        "ground_truth_evidence_type": "human_clinical_trial",
        "doi": "10.1371/journal.pone.0124988",
        "filename": "doxo_human_0124988.pdf",
    },
    {
        "slot_id": "apap_human",
        "topic": "acetaminophen_hepatotoxicity",
        "ground_truth_evidence_type": "human_clinical_trial",
        "doi": "10.1371/journal.pone.0117625",
        "filename": "apap_human_0117625.pdf",
    },
    {
        "slot_id": "aspirin_human",
        "topic": "aspirin_safety",
        "ground_truth_evidence_type": "human_clinical_trial",
        "doi": "10.1371/journal.pone.0178444",
        "filename": "aspirin_human_0178444.pdf",
    },
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_plos_meta(client: httpx.Client, doi: str) -> dict[str, Any]:
    r = client.get(
        "https://api.plos.org/search",
        params={
            "q": f'id:"{doi}"',
            "fl": "id,title_display,author_display,journal,publication_date,abstract",
            "rows": 1,
            "wt": "json",
        },
        timeout=25.0,
    )
    r.raise_for_status()
    docs = r.json().get("response", {}).get("docs", [])
    if not docs:
        raise RuntimeError(f"DOI not found in PLOS API: {doi}")
    d = docs[0]
    abstract = (
        " ".join(d.get("abstract") or [])
        if isinstance(d.get("abstract"), list)
        else str(d.get("abstract") or "")
    )
    return {
        "title": str(d.get("title_display") or "").strip().rstrip("."),
        "authors": "; ".join(d.get("author_display") or []),
        "journal": str(d.get("journal") or "PLOS ONE"),
        "year": str(d.get("publication_date") or "")[:4],
        "abstract": abstract.strip(),
    }


def _fetch_epmc(client: httpx.Client, doi: str) -> dict[str, Any]:
    r = client.get(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
        params={"query": f'DOI:"{doi}"', "format": "json", "resultType": "core", "pageSize": 1},
        timeout=25.0,
    )
    if r.status_code != 200:
        return {}
    res = r.json().get("resultList", {}).get("result", [])
    if not res:
        return {}
    item = res[0]
    pt = (
        item.get("pubTypeList", {}).get("pubType", [])
        if isinstance(item.get("pubTypeList"), dict)
        else []
    )
    return {
        "pmcid": item.get("pmcid") or "",
        "pmid": item.get("pmid") or "",
        "pub_types": "; ".join(pt) if isinstance(pt, list) else str(pt),
        "cited_by_count": item.get("citedByCount") or 0,
    }


def main() -> int:
    meta_data = json.loads(METADATA_JSON_PATH.read_text(encoding="utf-8"))
    docs = [d for d in meta_data["documents"] if d["file_location"] not in TO_REMOVE]

    for fname in TO_REMOVE:
        (PAPERS_DIR / fname).unlink(missing_ok=True)
        print(f"Removed non-RCT file: {fname}")

    existing_files = {d["file_location"] for d in docs}
    with httpx.Client(timeout=45.0) as client:
        for spec in TO_ADD:
            if spec["filename"] in existing_files:
                continue
            doi = spec["doi"]
            url = f"https://journals.plos.org/plosone/article/file?id={doi}&type=printable"
            dest = PAPERS_DIR / spec["filename"]
            print(f"Downloading {spec['filename']} ({doi})...")
            r = client.get(url, follow_redirects=True, timeout=45.0)
            r.raise_for_status()
            if not r.content.startswith(b"%PDF-"):
                raise RuntimeError(f"Non-PDF response for {doi}")
            dest.write_bytes(r.content)

            pdf = fitz.open(dest)
            pages = pdf.page_count
            chars = sum(len(p.get_text("text") or "") for p in pdf)
            pdf.close()

            pm = _fetch_plos_meta(client, doi)
            ep = _fetch_epmc(client, doi)
            rec = {
                "slot_id": spec["slot_id"],
                "file_location": spec["filename"],
                "doi": doi,
                "pmcid": ep.get("pmcid", ""),
                "pmid": ep.get("pmid", ""),
                "title": pm["title"],
                "authors": pm["authors"],
                "year": pm["year"],
                "journal": pm["journal"],
                "topic": spec["topic"],
                "ground_truth_evidence_type": spec["ground_truth_evidence_type"],
                "pub_types": ep.get("pub_types", ""),
                "cited_by_count": ep.get("cited_by_count", 0),
                "page_count": pages,
                "text_chars": chars,
                "file_size_bytes": dest.stat().st_size,
                "sha256": _sha256(dest),
                "source_url": url,
                "license": "CC-BY (PLOS Open Access)",
                "abstract": pm["abstract"],
            }
            docs.append(rec)
            print(f"  OK {spec['filename']} | {pages}p | {chars} chars | {pm['title'][:70]}")

    # Stable ordering: human RCTs, animal studies, preclinical
    order = {"human_clinical_trial": 0, "animal_study": 1, "preclinical": 2}
    docs.sort(key=lambda d: (order.get(d["ground_truth_evidence_type"], 9), d["slot_id"]))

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
        for r in docs:
            writer.writerow({k: r[k] for k in fieldnames})

    meta_data["documents"] = docs
    METADATA_JSON_PATH.write_text(json.dumps(meta_data, indent=2), encoding="utf-8")
    print(f"\nFinalized corpus: {len(docs)} verified open-access PDFs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
