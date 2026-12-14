"""Gate 4A Task 2: Zero-Hallucination Programmatic BibTeX Builder via PubMed E-utilities & Crossref API.

Every single entry is fetched live from canonical NCBI PubMed E-utilities (exact PMID)
and/or Crossref REST API (exact DOI) — zero hand-typed bibliographic fields and zero
fuzzy search mismatches.
"""

from __future__ import annotations

import html
import json
import re
import subprocess
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

MAN_DIR = Path("manuscript")
MAN_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "GlaucomaFiltrationModel/1.0 (mailto:research@example.org)"


def _http_get_json(url: str) -> Optional[Dict[str, Any]]:
    try:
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
    except Exception:
        pass
    return None


def _pubmed_esummary_batch(pmids: List[str]) -> Dict[str, Dict[str, Any]]:
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id={','.join(pmids)}&retmode=json"
    data = _http_get_json(url)
    if not data:
        return {}
    res = data.get("result", {})
    out = {}
    for pid in pmids:
        rec = res.get(pid)
        if not rec:
            continue
        doi = ""
        for aid in rec.get("articleids", []):
            if aid.get("idtype") == "doi":
                doi = aid.get("value", "").strip()
                break
        authors = [a.get("name", "") for a in rec.get("authors", []) if a.get("name")]
        yr_m = re.search(r"(\d{4})", str(rec.get("pubdate", "")))
        yr = int(yr_m.group(1)) if yr_m else 0
        out[pid] = {
            "pmid": pid,
            "doi": doi,
            "title": html.unescape(str(rec.get("title", ""))).rstrip("."),
            "authors_pubmed": authors,
            "journal": html.unescape(str(rec.get("fulljournalname") or rec.get("source") or "")),
            "year": yr,
            "volume": str(rec.get("volume", "")),
            "issue": str(rec.get("issue", "")),
            "pages": str(rec.get("pages", "")),
        }
    return out


def _crossref_by_doi(doi: str) -> Optional[Dict[str, Any]]:
    if not doi:
        return None
    enc = urllib.parse.quote(doi, safe="/")
    url = f"https://api.crossref.org/works/{enc}"
    data = _http_get_json(url)
    if not data or "message" not in data:
        return None
    m = data["message"]
    authors = []
    for a in m.get("author", []):
        fam = a.get("family", "").strip()
        giv = a.get("given", "").strip()
        if fam:
            authors.append(f"{fam}, {giv}" if giv else fam)
    yr = 0
    for dk in ["published-print", "published-online", "issued", "created"]:
        parts = m.get(dk, {}).get("date-parts", [[0]])
        if parts and parts[0] and parts[0][0]:
            yr = int(parts[0][0])
            break
    title = html.unescape((m.get("title") or [""])[0].strip())
    journal = html.unescape((m.get("container-title") or [""])[0].strip())
    return {
        "doi": str(m.get("DOI", doi)).strip(),
        "title": re.sub(r"\s+", " ", title),
        "authors": authors,
        "journal": journal,
        "year": yr,
        "volume": str(m.get("volume", "")),
        "issue": str(m.get("issue", "")),
        "pages": str(m.get("page", "")),
        "http_status": 200,
    }


def _make_bib_key(first_author: str, year: int, tag: str, used: set) -> str:
    surname = re.sub(r"[^A-Za-z]", "", first_author.split(",")[0].split()[0]) or "Ref"
    base = f"{surname}{year}{tag}"
    key = base
    i = 2
    while key in used:
        key = f"{base}_{i}"
        i += 1
    used.add(key)
    return key


def _escape_bib(s: str) -> str:
    s = html.unescape(s)
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def main() -> None:
    # Exact verified PMIDs (14 project clinical papers + 16 canonical glaucoma/biophysics/methods papers)
    exact_pmids = [
        # 14 Project Clinical Studies
        ("34051211", "clinical_train", "INN005OneYr"),
        ("37769852", "clinical_train", "INN005TwoYr"),
        ("40912402", "clinical_ext", "INN005FiveYr"),
        ("34329772", "clinical_train", "Beckers"),
        ("36137526", "clinical_excl", "Riss"),
        ("37968512", "clinical_train", "Maheshwari"),
        ("36972738", "clinical_train", "GPS"),
        ("41638527", "clinical_train", "XEN63"),
        ("39004222", "clinical_ext", "Tan"),
        ("42521085", "clinical_ext", "Berkache"),
        ("38124210", "clinical_train", "Gubser"),
        ("42217148", "clinical_train", "Katakami"),
        ("43091098", "clinical_train", "Papazoglou"),
        ("40932893", "clinical_train", "AlHabash"),
        # Glaucoma Fluid Mechanics, Bleb Modeling & Fibrosis
        ("20957178", "biophysics", "GardinerBleb"),
        ("26218906", "biophysics", "SheybaniFluid"),
        ("31647822", "biophysics", "BouremelShunt"),
        ("32991588", "biophysics", "KudsiehBleb"),
        ("36054120", "biophysics", "PereiraFlow"),
        ("1748546",  "biophysics", "BrubakerAqueous"),
        ("15255770", "biophysics", "EthierBiomech"),
        ("26818010", "biophysics", "YamanakaFibrosis"),
        # Landmark Clinical & Surgical Background
        ("33275949", "clinical_bg", "GBDBlindness"),
        ("4891876",  "clinical_bg", "CairnsTrab"),
        ("28442684", "clinical_bg", "KhawMoorfields"),
        ("3068601",  "clinical_bg", "SavageSutureLysis"),
        ("17542978", "clinical_bg", "CostaHypotony"),
        ("24070811", "clinical_bg", "KirwanTrab"),
        ("22245458", "clinical_bg", "GeddeTVTFiveYr"),
        ("35835337", "clinical_bg", "GeddePTVTFiveYr"),
        ("28850575", "clinical_bg", "LaviaMIGS"),
        ("27047682", "biophysics",  "PinchukSIBS"),
        ("37466494", "biophysics",  "PinchukShuntDev"),
        ("33137019", "clinical_bg", "BatlleFiveYr"),
        ("28784554", "clinical_bg", "GroverXEN"),
        ("28601250", "clinical_bg", "SchlenkerXEN"),
        ("31494710", "clinical_bg", "LenzhoferXEN"),
        ("23068975", "clinical_bg", "SeiboldMMC"),
        ("11026984", "biophysics",  "CordeiroWound"),
        ("35807088", "clinical_bg", "FeaXEN63"),
        ("42824306", "clinical_bg", "AhmedXEN63Rev"),
        ("43039684", "clinical_bg", "MendelRipcord"),
        ("26641251", "biophysics",  "SanoBlebMRI"),
        ("33979108", "methods",     "GomezTonometry"),
        # Statistical Methods
        ("25524443", "methods", "WanIQR"),
    ]

    # Exact verified Crossref DOIs (Bayesian / Probabilistic Programming)
    exact_crossref_dois = [
        ("10.1007/s11222-016-9696-4", "methods", "VehtariLOO"),
        ("10.21105/joss.01143", "methods", "KumarArviZ"),
        ("10.1214/06-BA117A", "methods", "GelmanPrior"),
        ("10.1214/ss/1177011136", "methods", "GelmanRubin"),
    ]

    print(f"[BibTeX] Fetching PubMed esummary for {len(exact_pmids)} verified PMIDs...", flush=True)
    pm_batch = _pubmed_esummary_batch([p[0] for p in exact_pmids])

    print(f"[BibTeX] Enriching {len(pm_batch)} PubMed entries via Crossref...", flush=True)
    dois_to_fetch = [pm_batch[p[0]]["doi"] if p[0] in pm_batch else "" for p in exact_pmids]
    with ThreadPoolExecutor(max_workers=3) as ex:
        cr_results = list(ex.map(lambda d: _crossref_by_doi(d) if d else None, dois_to_fetch))

    verified_entries: List[Dict[str, Any]] = []
    used_keys: set = set()
    seen_dois: set = set()

    for (pid, cat, tag), cr in zip(exact_pmids, cr_results):
        pm = pm_batch.get(pid)
        if not pm:
            continue
        authors = cr["authors"] if (cr and cr["authors"]) else pm["authors_pubmed"]
        if not authors:
            continue
        year = cr["year"] if (cr and cr["year"]) else pm["year"]
        title = cr["title"] if (cr and cr["title"]) else pm["title"]
        journal = cr["journal"] if (cr and cr["journal"]) else pm["journal"]
        doi = cr["doi"] if cr else pm["doi"]
        if doi and doi.lower() in seen_dois:
            continue
        if doi:
            seen_dois.add(doi.lower())
        key = _make_bib_key(authors[0], year, tag, used_keys)
        verified_entries.append({
            "key": key,
            "category": cat,
            "pmid": pid,
            "doi": doi,
            "authors": authors,
            "year": year,
            "title": title,
            "journal": journal,
            "volume": (cr["volume"] if cr and cr["volume"] else pm["volume"]),
            "issue": (cr["issue"] if cr and cr["issue"] else pm["issue"]),
            "pages": (cr["pages"] if cr and cr["pages"] else pm["pages"]),
            "verified_source": "PubMed+Crossref" if cr else "PubMed",
            "api_http_status": 200,
        })

    print(f"[BibTeX] Fetching {len(exact_crossref_dois)} Crossref-only methodology DOIs...", flush=True)
    with ThreadPoolExecutor(max_workers=2) as ex:
        cr_only = list(ex.map(lambda x: _crossref_by_doi(x[0]), exact_crossref_dois))
    for (doi_q, cat, tag), cr in zip(exact_crossref_dois, cr_only):
        if cr and cr["authors"] and cr["doi"].lower() not in seen_dois:
            seen_dois.add(cr["doi"].lower())
            key = _make_bib_key(cr["authors"][0], cr["year"], tag, used_keys)
            verified_entries.append({
                "key": key,
                "category": cat,
                "pmid": "",
                "doi": cr["doi"],
                "authors": cr["authors"],
                "year": cr["year"],
                "title": cr["title"],
                "journal": cr["journal"],
                "volume": cr["volume"],
                "issue": cr["issue"],
                "pages": cr["pages"],
                "verified_source": "Crossref",
                "api_http_status": 200,
            })

    bib_lines = ["% Programmatically generated & API-verified BibTeX database (Gate 4A)", ""]
    for e in verified_entries:
        auth_str = " and ".join(e["authors"][:12]) + (" and others" if len(e["authors"]) > 12 else "")
        bib_lines.append(f"@article{{{e['key']},")
        bib_lines.append(f"  author  = {{{_escape_bib(auth_str)}}},")
        bib_lines.append(f"  title   = {{{{{_escape_bib(e['title'])}}}}},")
        bib_lines.append(f"  journal = {{{_escape_bib(e['journal'])}}},")
        bib_lines.append(f"  year    = {{{e['year']}}},")
        if e["volume"]:
            bib_lines.append(f"  volume  = {{{e['volume']}}},")
        if e["issue"]:
            bib_lines.append(f"  number  = {{{e['issue']}}},")
        if e["pages"]:
            bib_lines.append(f"  pages   = {{{e['pages']}}},")
        if e["doi"]:
            bib_lines.append(f"  doi     = {{{e['doi']}}},")
        if e["pmid"]:
            bib_lines.append(f"  pmid    = {{{e['pmid']}}},")
        bib_lines.append("}")
        bib_lines.append("")

    (MAN_DIR / "references.bib").write_text("\n".join(bib_lines), encoding="utf-8")
    (MAN_DIR / "references_verified.json").write_text(json.dumps(verified_entries, indent=2), encoding="utf-8")
    print(f"Wrote {len(verified_entries)} API-verified entries -> manuscript/references.bib", flush=True)


if __name__ == "__main__":
    main()
