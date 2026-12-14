"""Systematic literature retrieval via PubMed E-utilities & Europe PMC REST API,
plus Open-Access full-text XML harvesting and table parsing for Gate 2A.

STRICT ZERO-HALLUCINATION GUARDRAIL:
- Every PMID, PMCID, DOI, title, abstract, and table comes directly from live API responses.
- Non-OA Tier 1/2 studies are queued in data/raw_papers/manual_fetch_queue.csv without guessing values.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

PUBMED_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
EPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EPMC_FULLTEXT = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"

SEARCH_BLOCKS: Dict[str, Dict[str, str]] = {
    "Block_A_PreserFlo": {
        "label": "PreserFlo vs Trabeculectomy & MMC dose contrast",
        "pubmed_query": (
            '("PreserFlo"[Title/Abstract] OR "MicroShunt"[Title/Abstract] OR "InnFocus"[Title/Abstract]) '
            'AND ("trabeculectomy"[Title/Abstract] OR "mitomycin"[Title/Abstract] OR "0.2 mg/mL"[Title/Abstract] OR "0.4 mg/mL"[Title/Abstract]) '
            'AND ("intraocular pressure"[Title/Abstract])'
        ),
        "epmc_query": (
            '("PreserFlo" OR "MicroShunt" OR "InnFocus") '
            'AND ("trabeculectomy" OR "mitomycin" OR "0.2 mg/mL" OR "0.4 mg/mL") '
            'AND ("intraocular pressure")'
        ),
    },
    "Block_B_XEN45": {
        "label": "XEN 45 vs Trabeculectomy / PreserFlo",
        "pubmed_query": (
            '("XEN 45"[Title/Abstract] OR "XEN45"[Title/Abstract] OR "XEN gel stent"[Title/Abstract]) '
            'AND ("trabeculectomy"[Title/Abstract] OR "PreserFlo"[Title/Abstract] OR "randomized"[Title/Abstract] OR "prospective"[Title/Abstract]) '
            'AND ("intraocular pressure"[Title/Abstract])'
        ),
        "epmc_query": (
            '("XEN 45" OR "XEN45" OR "XEN gel stent") '
            'AND ("trabeculectomy" OR "PreserFlo" OR "randomized" OR "prospective") '
            'AND ("intraocular pressure")'
        ),
    },
    "Block_C_XEN63": {
        "label": "XEN 63 lumen contrast",
        "pubmed_query": (
            '("XEN 63"[Title/Abstract] OR "XEN63"[Title/Abstract]) '
            'AND ("intraocular pressure"[Title/Abstract]) '
            'AND ("12 months"[Title/Abstract] OR "24 months"[Title/Abstract] OR "1-year"[Title/Abstract] OR "2-year"[Title/Abstract] OR "12-month"[Title/Abstract])'
        ),
        "epmc_query": (
            '("XEN 63" OR "XEN63") '
            'AND ("intraocular pressure") '
            'AND ("12 months" OR "24 months" OR "1-year" OR "2-year" OR "12-month")'
        ),
    },
    "Block_D_Trab_MMC": {
        "label": "Trabeculectomy MMC dose/route RCTs",
        "pubmed_query": (
            '("trabeculectomy"[Title/Abstract]) AND ("mitomycin"[Title/Abstract]) '
            'AND (("0.2"[Title/Abstract] AND "0.4"[Title/Abstract]) OR ("sponge"[Title/Abstract] AND "injection"[Title/Abstract])) '
            'AND ("randomized"[Title/Abstract] OR "randomised"[Title/Abstract])'
        ),
        "epmc_query": (
            '("trabeculectomy") AND ("mitomycin") '
            'AND (("0.2" AND "0.4") OR ("sponge" AND "injection")) '
            'AND ("randomized" OR "randomised")'
        ),
    },
}

EXCLUDE_TYPES = {
    "review",
    "systematic review",
    "meta-analysis",
    "editorial",
    "letter",
    "comment",
    "case reports",
    "case report",
    "published erratum",
    "erratum",
    "news",
}

EXCLUDE_TITLE_PATTERNS = [
    r"\breview\b",
    r"\bmeta-analysis\b",
    r"\bsystematic review\b",
    r"\bcase report\b",
    r"\bcommentary\b",
    r"\beditorial\b",
    r"\bletter to\b",
    r"\berratum\b",
    r"\bcorrigendum\b",
    r"\brabbit\b",
    r"\bporcine\b",
    r"\bin vitro\b",
    r"\bex vivo\b",
    r"\bprotocol\b",
    r"\bcost-effectiveness\b",
    r"\bpediatric\b",
    r"\bpaediatric\b",
    r"\bcongenital\b",
    r"\buveitic\b",
    r"\bneovascular\b",
    r"\bangle-closure\b",
]


def _http_get_text(url: str, params: Optional[Dict[str, Any]] = None, timeout: int = 30, retries: int = 8) -> str:
    full_url = f"{url}?{urllib.parse.urlencode(params)}" if params else url
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                full_url,
                headers={"User-Agent": "GlaucomaFiltrationModel/1.0 (Academic Research)"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception as exc:
            last_err = exc
            time.sleep(min(0.6 * (attempt + 1), 3.0))
    raise RuntimeError(f"HTTP GET failed after {retries} retries for {full_url[:120]}: {last_err}")


def _http_get_json(url: str, params: Optional[Dict[str, Any]] = None, timeout: int = 30, retries: int = 8) -> Dict[str, Any]:
    return json.loads(_http_get_text(url, params=params, timeout=timeout, retries=retries))


def _clean_xml_text(elem: Optional[ET.Element]) -> str:
    if elem is None:
        return ""
    txt = "".join(elem.itertext())
    return re.sub(r"\s+", " ", txt).strip()


def query_pubmed_block(query: str, retmax: int = 120) -> Tuple[int, List[str]]:
    data = _http_get_json(
        PUBMED_ESEARCH,
        {"db": "pubmed", "term": query, "retmode": "json", "retmax": retmax, "sort": "relevance"},
    )
    res = data.get("esearchresult", {})
    return int(res.get("count", 0)), list(res.get("idlist", []))


def query_epmc_hit_count(query: str) -> Optional[int]:
    try:
        data = _http_get_json(EPMC_SEARCH, {"query": query, "format": "json", "pageSize": 1}, timeout=15, retries=3)
        return int(data.get("hitCount", 0))
    except Exception:
        return None


def fetch_pubmed_records(pmids: List[str]) -> List[Dict[str, Any]]:
    """Batch-fetch PubMed XML records via efetch (100 PMIDs per call)."""
    records: List[Dict[str, Any]] = []
    batch_size = 80
    for i in range(0, len(pmids), batch_size):
        batch = pmids[i : i + batch_size]
        xml_text = _http_get_text(
            PUBMED_EFETCH,
            {"db": "pubmed", "id": ",".join(batch), "retmode": "xml"},
            timeout=45,
        )
        root = ET.fromstring(xml_text)
        for art in root.findall(".//PubmedArticle"):
            pmid = _clean_xml_text(art.find(".//MedlineCitation/PMID"))
            title = _clean_xml_text(art.find(".//Article/ArticleTitle"))
            abstract_parts = [_clean_xml_text(ab) for ab in art.findall(".//Article/Abstract/AbstractText")]
            abstract = " ".join(p for p in abstract_parts if p)
            journal = _clean_xml_text(art.find(".//Article/Journal/ISOAbbreviation")) or _clean_xml_text(
                art.find(".//Article/Journal/Title")
            )
            year_txt = (
                _clean_xml_text(art.find(".//Article/Journal/JournalIssue/PubDate/Year"))
                or _clean_xml_text(art.find(".//Article/Journal/JournalIssue/PubDate/MedlineDate"))[:4]
            )
            year = int(re.sub(r"[^0-9]", "", year_txt)[:4] or 0)
            first_author = _clean_xml_text(art.find(".//Article/AuthorList/Author[1]/LastName"))
            pub_types = [_clean_xml_text(pt) for pt in art.findall(".//Article/PublicationTypeList/PublicationType")]

            pmcid = ""
            doi = ""
            for aid in art.findall(".//PubmedData/ArticleIdList/ArticleId"):
                id_type = aid.attrib.get("IdType", "")
                val = (aid.text or "").strip()
                if id_type == "pmc" and val:
                    pmcid = val if val.startswith("PMC") else f"PMC{val}"
                elif id_type == "doi" and val:
                    doi = val

            records.append(
                {
                    "pmid": pmid,
                    "pmcid": pmcid,
                    "doi": doi,
                    "title": title,
                    "first_author": first_author,
                    "journal": journal,
                    "year": year,
                    "is_open_access": "Y" if pmcid else "N",
                    "pub_types": pub_types,
                    "abstract": abstract,
                }
            )
        time.sleep(0.35)
    return records


def _detect_procedures(text: str) -> List[str]:
    t = text.lower()
    procs = []
    if any(k in t for k in ["preserflo", "microshunt", "innfocus"]):
        procs.append("PreserFlo")
    if any(k in t for k in ["xen 45", "xen45", "xen-45", "xen gel stent", "xen® 45"]):
        procs.append("XEN45")
    if any(k in t for k in ["xen 63", "xen63", "xen-63", "xen® 63"]):
        procs.append("XEN63")
    if "trabeculectomy" in t:
        procs.append("Trab")
    return procs


def _has_12m_followup(text: str) -> bool:
    t = text.lower()
    patterns = [
        r"\b12[\s-]*month",
        r"\b24[\s-]*month",
        r"\b36[\s-]*month",
        r"\b1[\s-]*year",
        r"\b2[\s-]*year",
        r"\b3[\s-]*year",
        r"\btwo[\s-]*year",
        r"\bone[\s-]*year",
    ]
    return any(re.search(p, t) for p in patterns)


def _classify_study(title: str, abstract: str, pub_types: List[str], procs: List[str]) -> Tuple[int, str, str]:
    text = f"{title} {abstract}".lower()
    pt_lower = {p.lower() for p in pub_types}

    is_rct = (
        "randomized controlled trial" in pt_lower
        or "randomized" in text
        or "randomised" in text
        or "randomly assigned" in text
    )
    has_mmc_dose_contrast = (
        ("0.2" in text and "0.4" in text and "mitomycin" in text)
        or ("0.2 mg/ml" in text and "0.4 mg/ml" in text)
    )
    has_mmc_route_contrast = ("sponge" in text and "injection" in text and "mitomycin" in text)
    is_prospective = "prospective" in text or "multicenter" in text or "multicentre" in text
    is_multi_arm = len(procs) >= 2 or has_mmc_dose_contrast or has_mmc_route_contrast

    reasons = []
    if is_rct:
        reasons.append("RCT")
    if has_mmc_dose_contrast:
        reasons.append("MMC 0.2 vs 0.4 mg/mL contrast")
    if has_mmc_route_contrast:
        reasons.append("MMC sponge vs injection contrast")
    if len(procs) >= 2:
        reasons.append(f"Head-to-head ({' vs '.join(procs)})")
    if "XEN63" in procs:
        reasons.append("XEN 63 lumen-resistance contrast")

    if is_rct and (is_multi_arm or "PreserFlo" in procs or "XEN45" in procs or "XEN63" in procs):
        return 1, "RCT", "; ".join(reasons) or "Core RCT"
    if has_mmc_dose_contrast or has_mmc_route_contrast:
        return 1, "RCT" if is_rct else "Prospective", "; ".join(reasons)
    if is_prospective and (len(procs) >= 2 or "XEN63" in procs):
        return 2, "Prospective", "; ".join(reasons) or "Prospective comparative cohort"
    if is_prospective:
        return 3, "Prospective", "; ".join(reasons) or "Prospective single-arm cohort"
    if len(procs) >= 2 or "XEN63" in procs:
        return 2, "Retrospective_or_Unclear", "; ".join(reasons) or "Comparative multi-arm cohort"
    return 3, "Retrospective_or_Unclear", "; ".join(reasons) or "Single-arm cohort"


def parse_pmc_xml_tables(xml_path: Path, out_dir: Path) -> Dict[str, Any]:
    """Parse all <table-wrap> elements from a PMC JATS XML into Markdown and JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pmcid = xml_path.stem
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError as exc:
        return {"pmcid": pmcid, "n_tables": 0, "has_body": False, "error": str(exc)}

    has_body = root.find(".//body") is not None
    tables_json: List[Dict[str, Any]] = []
    md_lines: List[str] = [f"# Parsed Tables for {pmcid}\n"]

    title_el = root.find(".//article-title")
    doi_el = root.find(".//article-id[@pub-id-type='doi']")
    pmid_el = root.find(".//article-id[@pub-id-type='pmid']")
    md_lines.append(f"- **Title**: {_clean_xml_text(title_el)}")
    md_lines.append(f"- **PMID**: {_clean_xml_text(pmid_el)} | **DOI**: {_clean_xml_text(doi_el)}\n")

    for idx, tw in enumerate(root.findall(".//table-wrap"), start=1):
        label = _clean_xml_text(tw.find("label")) or f"Table {idx}"
        caption = _clean_xml_text(tw.find("caption"))
        rows_data: List[List[str]] = []

        for table in tw.findall(".//table"):
            for tr in table.findall(".//tr"):
                cells = [_clean_xml_text(c) for c in tr if c.tag in {"th", "td"}]
                if cells:
                    rows_data.append(cells)

        if not rows_data:
            continue

        max_cols = max(len(r) for r in rows_data)
        norm_rows = [r + [""] * (max_cols - len(r)) for r in rows_data]

        tables_json.append(
            {
                "table_index": idx,
                "label": label,
                "caption": caption,
                "n_rows": len(norm_rows),
                "n_cols": max_cols,
                "rows": norm_rows,
            }
        )

        md_lines.append(f"## {label}: {caption}\n")
        header = norm_rows[0]
        md_lines.append("| " + " | ".join(c.replace("|", "/") for c in header) + " |")
        md_lines.append("| " + " | ".join(["---"] * max_cols) + " |")
        for row in norm_rows[1:]:
            md_lines.append("| " + " | ".join(c.replace("|", "/") for c in row) + " |")
        md_lines.append("")

    if tables_json:
        (out_dir / f"{pmcid}_tables.md").write_text("\n".join(md_lines), encoding="utf-8")
        (out_dir / f"{pmcid}_tables.json").write_text(json.dumps(tables_json, indent=2), encoding="utf-8")

    return {"pmcid": pmcid, "n_tables": len(tables_json), "has_body": has_body}


def download_pmc_fulltext(pmcid: str, xml_file: Path) -> bool:
    """Download PMC JATS full-text XML via NCBI efetch (with Europe PMC fallback)."""
    if xml_file.exists() and xml_file.stat().st_size > 2000:
        return True
    try:
        xml_text = _http_get_text(
            PUBMED_EFETCH,
            {"db": "pmc", "id": pmcid, "retmode": "xml"},
            timeout=45,
            retries=6,
        )
        if "<article" in xml_text and "<body" in xml_text:
            xml_file.write_text(xml_text, encoding="utf-8")
            return True
    except Exception:
        pass

    try:
        xml_text = _http_get_text(EPMC_FULLTEXT.format(pmcid=pmcid), timeout=30, retries=3)
        if "<article" in xml_text and "<body" in xml_text:
            xml_file.write_text(xml_text, encoding="utf-8")
            return True
    except Exception:
        pass
    return False


def run_lit_search_and_harvest(
    raw_dir: Path | str = "data/raw_papers",
    max_oa_downloads: int = 25,
) -> Dict[str, Any]:
    raw_path = Path(raw_dir)
    xml_dir = raw_path / "pmc_xml"
    tables_dir = raw_path / "parsed_tables"
    xml_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    block_stats: Dict[str, Any] = {}
    pmid_blocks: Dict[str, set] = {}

    for block_id, cfg in SEARCH_BLOCKS.items():
        print(f"Searching {block_id}: {cfg['label']}...")
        pm_count, pm_ids = query_pubmed_block(cfg["pubmed_query"], retmax=120)
        epmc_count = query_epmc_hit_count(cfg["epmc_query"])
        block_stats[block_id] = {
            "label": cfg["label"],
            "pubmed_hits": pm_count,
            "pubmed_fetched_ids": len(pm_ids),
            "epmc_hits": epmc_count,
        }
        for pid in pm_ids:
            pmid_blocks.setdefault(pid, set()).add(block_id)
        time.sleep(0.35)

    all_pmids = list(pmid_blocks.keys())
    print(f"Deduplicated PMIDs across 4 blocks: {len(all_pmids)}. Fetching PubMed XML metadata...")
    records = fetch_pubmed_records(all_pmids)

    screened_rows: List[Dict[str, Any]] = []
    for rec in records:
        title_l = rec["title"].lower()
        pt_l = {p.lower() for p in rec["pub_types"]}

        if pt_l & EXCLUDE_TYPES:
            continue
        if any(re.search(pat, title_l) for pat in EXCLUDE_TITLE_PATTERNS):
            continue

        full_text = f"{rec['title']} {rec['abstract']}"
        procs = _detect_procedures(full_text)
        if not procs:
            continue
        if not _has_12m_followup(full_text):
            continue
        if rec["year"] < 2010:
            continue

        tier, design_guess, why_needed = _classify_study(
            rec["title"], rec["abstract"], rec["pub_types"], procs
        )
        if procs == ["Trab"] and tier > 1:
            continue

        author_clean = re.sub(r"[^A-Za-z]", "", rec["first_author"]).upper() or "STUDY"
        study_id = f"{author_clean}_{rec['year']}_{rec['pmid']}"

        screened_rows.append(
            {
                "study_id": study_id,
                "priority_tier": tier,
                "design_guess": design_guess,
                "first_author": rec["first_author"],
                "year": rec["year"],
                "journal": rec["journal"],
                "pmid": rec["pmid"],
                "pmcid": rec["pmcid"],
                "doi": rec["doi"],
                "is_open_access": rec["is_open_access"],
                "procedures_covered": ";".join(procs),
                "blocks_matched": ";".join(sorted(pmid_blocks.get(rec["pmid"], set()))),
                "why_needed": why_needed,
                "title": rec["title"],
                "abstract": rec["abstract"][:1200],
            }
        )

    df_cand = pd.DataFrame(screened_rows)
    if not df_cand.empty:
        df_cand = df_cand.sort_values(
            by=["priority_tier", "is_open_access", "year"],
            ascending=[True, False, False],
        ).reset_index(drop=True)

    df_cand.to_csv(raw_path / "candidate_studies.csv", index=False)

    # Harvest PMC OA full-text XMLs (ensure diversity across PreserFlo, XEN45, XEN63, Trab)
    oa_df = df_cand[df_cand["pmcid"].str.startswith("PMC")].copy()
    selected_oa_indices: List[int] = []
    # First pick up to 6 per procedure to guarantee multi-device OA coverage, then fill by priority
    for proc_tag in ["XEN63", "PreserFlo", "XEN45", "Trab"]:
        sub_idx = oa_df[oa_df["procedures_covered"].str.contains(proc_tag, na=False)].index.tolist()
        for idx in sub_idx[:6]:
            if idx not in selected_oa_indices:
                selected_oa_indices.append(idx)
    for idx in oa_df.index.tolist():
        if len(selected_oa_indices) >= max_oa_downloads:
            break
        if idx not in selected_oa_indices:
            selected_oa_indices.append(idx)

    oa_downloaded = []
    oa_success_pmcids = set()
    for idx in selected_oa_indices[:max_oa_downloads]:
        row = oa_df.loc[idx]
        pmcid = row["pmcid"]
        xml_file = xml_dir / f"{pmcid}.xml"
        ok = download_pmc_fulltext(pmcid, xml_file)
        if ok:
            parse_res = parse_pmc_xml_tables(xml_file, tables_dir)
            if parse_res.get("n_tables", 0) > 0:
                oa_success_pmcids.add(pmcid)
        else:
            parse_res = {"pmcid": pmcid, "n_tables": 0, "has_body": False, "note": "PMC full-text XML restricted/unavailable"}

        parse_res.update(
            {
                "study_id": row["study_id"],
                "pmid": row["pmid"],
                "doi": row["doi"],
                "priority_tier": int(row["priority_tier"]),
                "procedures_covered": row["procedures_covered"],
                "title": row["title"],
            }
        )
        oa_downloaded.append(parse_res)
        time.sleep(0.35)

    # Manual fetch queue: Tier 1 & Tier 2 studies without harvested OA full-text tables
    non_oa_mask = df_cand["priority_tier"].isin([1, 2]) & (~df_cand["pmcid"].isin(oa_success_pmcids))
    queue_cols = [
        "study_id",
        "first_author",
        "year",
        "journal",
        "pmid",
        "doi",
        "priority_tier",
        "procedures_covered",
        "why_needed",
        "title",
    ]
    df_cand.loc[non_oa_mask, queue_cols].head(30).to_csv(raw_path / "manual_fetch_queue.csv", index=False)

    stats = {
        "blocks": block_stats,
        "total_dedup_pmids": len(all_pmids),
        "total_screened_candidates": int(len(df_cand)),
        "tier1_count": int((df_cand["priority_tier"] == 1).sum()) if not df_cand.empty else 0,
        "tier2_count": int((df_cand["priority_tier"] == 2).sum()) if not df_cand.empty else 0,
        "tier3_count": int((df_cand["priority_tier"] == 3).sum()) if not df_cand.empty else 0,
        "oa_with_pmcid_count": int(len(oa_df)),
        "oa_xml_attempted": len(oa_downloaded),
        "oa_xml_with_tables": len(oa_success_pmcids),
        "manual_queue_count": int(min(30, int(non_oa_mask.sum()))),
        "oa_harvest_log": oa_downloaded,
    }
    (raw_path / "search_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "oa_harvest_log"}, indent=2))
    return stats


if __name__ == "__main__":
    run_lit_search_and_harvest()
