"""Fetch verifiable metadata and abstracts from arXiv and CrossRef/OpenAlex APIs."""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "results" / "literature_raw.json"

ARXIV_IDS = [
    "2404.16000",  # MedIMeta
    "2408.08058",  # Woerner & Baumgartner few-shot MedIMeta
    "2001.07685",  # FixMatch
    "1911.09785",  # ReMixMatch (Distribution Alignment)
    "2205.07246",  # FreeMatch
    "2401.10815",  # RAD-DINO
    "2303.00915",  # BiomedCLIP
    "2312.02366",  # DINOv2 on radiology benchmarks
    "2109.14433",  # Rajaraman pediatric pneumonia
    "1706.04599",  # Guo et al. calibration / temperature scaling
]

DOIS = [
    "10.1038/s41597-025-04866-4",  # MedIMeta Scientific Data 2025
    "10.1016/j.cell.2018.02.010",  # Kermany et al. Cell 2018
    "10.1007/978-3-658-36932-3_61",  # Zenk et al. BVM 2022 FixMatch imbalanced medical
    "10.1038/s42256-021-00338-7",  # DeGrave et al. Nature MI 2021 CXR shortcuts
]


def _get_json(url: str) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "CS320-P06-LitFetch/1.0 (mailto:rayyanaiza74@gmail.com)"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_arxiv(ids: List[str]) -> List[Dict[str, Any]]:
    url = f"https://export.arxiv.org/api/query?id_list={','.join(ids)}&max_results={len(ids)}"
    req = urllib.request.Request(url, headers={"User-Agent": "CS320-P06-LitFetch/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    out = []
    for entry in root.findall("atom:entry", ns):
        entry_id = entry.findtext("atom:id", default="", namespaces=ns).strip()
        title = " ".join(entry.findtext("atom:title", default="", namespaces=ns).split())
        summary = " ".join(entry.findtext("atom:summary", default="", namespaces=ns).split())
        published = entry.findtext("atom:published", default="", namespaces=ns).strip()
        authors = [a.findtext("atom:name", default="", namespaces=ns).strip() for a in entry.findall("atom:author", ns)]
        out.append(
            {
                "id": entry_id,
                "title": title,
                "authors": authors,
                "published": published,
                "abstract": summary,
            }
        )
    return out


def fetch_crossref_and_openalex(dois: List[str]) -> List[Dict[str, Any]]:
    results = []
    for doi in dois:
        rec: Dict[str, Any] = {"doi": doi, "url": f"https://doi.org/{doi}"}
        try:
            cr = _get_json(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}")["message"]
            rec["title"] = (cr.get("title") or [""])[0]
            rec["venue"] = (cr.get("container-title") or [""])[0]
            rec["published_year"] = (cr.get("published-print") or cr.get("published-online") or cr.get("issued") or {}).get("date-parts", [[None]])[0][0]
            rec["authors"] = [
                f"{a.get('given', '')} {a.get('family', '')}".strip()
                for a in cr.get("author", [])[:8]
            ]
            rec["crossref_abstract"] = cr.get("abstract", "")
        except Exception as exc:
            rec["crossref_error"] = f"{type(exc).__name__}: {exc}"

        try:
            oa = _get_json(f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(doi)}")
            inv = oa.get("abstract_inverted_index")
            if isinstance(inv, dict) and inv:
                max_pos = max(p for positions in inv.values() for p in positions)
                words = [""] * (max_pos + 1)
                for w, positions in inv.items():
                    for p in positions:
                        words[p] = w
                rec["openalex_abstract"] = " ".join(words).strip()
            else:
                rec["openalex_abstract"] = ""
            rec["cited_by_count"] = oa.get("cited_by_count")
        except Exception as exc:
            rec["openalex_error"] = f"{type(exc).__name__}: {exc}"

        results.append(rec)
        time.sleep(0.3)
    return results


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    arxiv_records = fetch_arxiv(ARXIV_IDS)
    doi_records = fetch_crossref_and_openalex(DOIS)
    payload = {
        "arxiv": arxiv_records,
        "dois": doi_records,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}: {len(arxiv_records)} arXiv + {len(doi_records)} DOI records.")


if __name__ == "__main__":
    main()
