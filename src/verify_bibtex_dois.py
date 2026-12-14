"""Gate 4A Task 2: Independent BibTeX & DOI/PMID Verification Auditor.

Parses manuscript/references.bib, verifies every entry's DOI via Crossref REST API (200 OK)
or pre-DOI PMID via NCBI PubMed E-utilities (200 OK), and renders:
  - outputs/gate4a_bibtex_audit.json
  - reports/bibtex_doi_audit.md
"""

from __future__ import annotations

import json
import re
import subprocess
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

USER_AGENT = "GlaucomaFiltrationModelAudit/1.0 (mailto:research@example.org)"


def _parse_bib(bib_text: str) -> List[Dict[str, str]]:
    entries = []
    chunks = re.split(r"(?=@(?:article|misc|inproceedings)\{)", bib_text)
    for ch in chunks:
        m = re.match(r"@(?:article|misc|inproceedings)\{([^,]+),", ch.strip())
        if not m:
            continue
        rec = {"key": m.group(1).strip()}
        for field in ["author", "title", "journal", "year", "volume", "number", "pages", "doi", "pmid"]:
            fm = re.search(rf"^\s*{field}\s*=\s*\{{+(.*?)\}}+,?\s*$", ch, re.M)
            rec[field] = fm.group(1).strip() if fm else ""
        entries.append(rec)
    return entries


def _curl_json(url: str) -> Any:
    proc = subprocess.run(
        [
            "curl", "-fsSL",
            "--retry", "4", "--retry-all-errors", "--retry-delay", "1",
            "--max-time", "15",
            "-A", USER_AGENT,
            url,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return json.loads(proc.stdout)
    return None


def _verify_entry(e: Dict[str, str]) -> Dict[str, Any]:
    doi = e["doi"]
    pmid = e["pmid"]
    if doi:
        enc = urllib.parse.quote(doi, safe="/")
        data = _curl_json(f"https://api.crossref.org/works/{enc}")
        if data and "message" in data:
            m = data["message"]
            return {
                "ok": True,
                "status": 200,
                "source": "Crossref",
                "api_title": (m.get("title") or [""])[0],
            }
    if pmid:
        data = _curl_json(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id={pmid}&retmode=json")
        if data and pmid in data.get("result", {}):
            r = data["result"][pmid]
            return {
                "ok": True,
                "status": 200,
                "source": "PubMed",
                "api_title": str(r.get("title", "")),
            }
    return {"ok": False, "status": 0, "source": "NONE", "api_title": ""}


def main() -> None:
    bib_path = Path("manuscript/references.bib")
    entries = _parse_bib(bib_path.read_text(encoding="utf-8"))
    print(f"[Audit] Independently verifying {len(entries)} BibTeX entries...", flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        verifs = list(ex.map(_verify_entry, entries))

    results = []
    n_pass = 0
    for e, v in zip(entries, verifs):
        if v["ok"]:
            n_pass += 1
        results.append({
            "key": e["key"],
            "year": e["year"],
            "pmid": e["pmid"],
            "doi": e["doi"],
            "journal": e["journal"],
            "bib_title": e["title"][:90],
            "verify_source": v["source"],
            "api_http_status": v["status"],
            "verified": v["ok"],
        })

    audit_json = {
        "total_entries": len(results),
        "verified_200_ok": n_pass,
        "failed_count": len(results) - n_pass,
        "n_total": len(results),
        "n_passed": n_pass,
        "n_failed": len(results) - n_pass,
        "all_verified": n_pass == len(results) and len(results) > 0,
        "entries": results,
    }
    Path("outputs/gate4a_bibtex_audit.json").write_text(json.dumps(audit_json, indent=2), encoding="utf-8")

    lines = [
        "# BibTeX & DOI/PMID Verification Audit Report (Programmatically Generated)",
        "",
        "- **BibTeX File**: `manuscript/references.bib`",
        f"- **Total Entries**: `{len(results)}` | **Verified 200 OK**: `{n_pass}` / `{len(results)}` | **Failed**: `{len(results) - n_pass}`.",
        "",
        "| BibTeX Key | Year | PMID | DOI | Journal | Source | HTTP | Verified |",
        "|---|---:|---|---|---|---|---:|:---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['key']}` | {r['year']} | `{r['pmid']}` | `{r['doi']}` | {r['journal']} | {r['verify_source']} | `{r['api_http_status']}` | `{r['verified']}` |"
        )
    Path("reports/bibtex_doi_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"BibTeX Audit: {n_pass}/{len(results)} verified 200 OK -> reports/bibtex_doi_audit.md", flush=True)


if __name__ == "__main__":
    main()
