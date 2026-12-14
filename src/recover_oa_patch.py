"""Gate 2A-Patch Task 1: Targeted OA recovery (GPS RCT, missed OA journals, expanded Block B)
and canonical NCBI PubMed metadata caching for programmatic metadata integrity assertions.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.lit_search import (
    download_pmc_fulltext,
    fetch_pubmed_records,
    parse_pmc_xml_tables,
    query_pubmed_block,
)

# Priority PMIDs to guarantee in canonical NCBI cache (GPS RCT, missed OA journals, priority standalone queue, existing seed arms)
TARGET_PMIDS: List[str] = [
    # GPS RCT & missed OA journals
    "36972738",  # Sheybani 2023 GPS 12m RCT
    "36835831",
    "36246954",
    "35821786",
    # Priority standalone non-OA core trials
    "34051211",  # Baker 2021
    "37769852",  # Panarelli 2024
    "40912402",  # Panarelli 2026
    "34329772",  # Beckers 2022
    "36137526",  # Riss 2023
    "37968512",  # Maheshwari 2024
    "41638527",  # Ghanbarnia 2026
    "39004222",  # Tan 2024
    "42521085",  # Berkache 2026
    "32173344",  # Schlenker 2020
    # Existing OA seed arms
    "38124210",  # Gubser 2023
    "43091098",  # Papazoglou 2026
    "42217148",  # Katakami 2026
    "40932893",  # Al Habash 2025
]

EXPANDED_BLOCK_B_QUERY = (
    '("gel stent"[Title/Abstract] OR "microstent"[Title/Abstract]) '
    'AND ("trabeculectomy"[Title/Abstract]) '
    'AND ("randomized"[Title/Abstract] OR "randomised"[Title/Abstract])'
)


def run_oa_recovery(raw_dir: Path | str = "data/raw_papers") -> Dict[str, Any]:
    raw_path = Path(raw_dir)
    xml_dir = raw_path / "pmc_xml"
    tables_dir = raw_path / "parsed_tables"
    xml_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Expanded Block B query
    print("Running expanded Block B RCT query...")
    exp_count, exp_pmids = query_pubmed_block(EXPANDED_BLOCK_B_QUERY, retmax=60)
    print(f"Expanded Block B hits: {exp_count} (fetched {len(exp_pmids)} PMIDs)")

    # 2. Directly download & parse PMC11804186 (GPS POAG subgroup RCT)
    print("Downloading PMC11804186 JATS XML...")
    gps_xml = xml_dir / "PMC11804186.xml"
    gps_ok = download_pmc_fulltext("PMC11804186", gps_xml)
    gps_parse = parse_pmc_xml_tables(gps_xml, tables_dir) if gps_ok else {"pmcid": "PMC11804186", "n_tables": 0, "has_body": False}

    # Extract PMID of PMC11804186 from XML if available
    gps_sub_pmid = ""
    if gps_ok:
        import xml.etree.ElementTree as ET
        root = ET.parse(gps_xml).getroot()
        el = root.find(".//article-id[@pub-id-type='pmid']")
        if el is not None and el.text:
            gps_sub_pmid = el.text.strip()

    # 3. Collect all PMIDs to cache cleanly from live NCBI PubMed efetch
    existing_queue_pmids: List[str] = []
    q_path = raw_path / "manual_fetch_queue.csv"
    if q_path.exists():
        qdf = pd.read_csv(q_path)
        existing_queue_pmids = [str(x).strip() for x in qdf["pmid"].dropna().tolist() if str(x).strip()]

    all_pmids = sorted(set(TARGET_PMIDS + exp_pmids + existing_queue_pmids + ([gps_sub_pmid] if gps_sub_pmid else [])))
    print(f"Fetching canonical NCBI PubMed XML for {len(all_pmids)} PMIDs...")
    records = fetch_pubmed_records(all_pmids)
    cache_by_pmid = {r["pmid"]: r for r in records if r.get("pmid")}

    cache_path = raw_path / "ncbi_metadata_cache.json"
    cache_path.write_text(json.dumps(cache_by_pmid, indent=2), encoding="utf-8")

    # 4. Attempt PMC JATS XML harvest for any target/expanded/missed PMID that has a PMCID
    oa_recovery_log: List[Dict[str, Any]] = [
        {
            "pmcid": "PMC11804186",
            "pmid": gps_sub_pmid,
            "doi": cache_by_pmid.get(gps_sub_pmid, {}).get("doi", ""),
            "title": cache_by_pmid.get(gps_sub_pmid, {}).get("title", ""),
            "downloaded": gps_ok,
            "n_tables": gps_parse.get("n_tables", 0),
            "source": "targeted_gps_poag_rct",
        }
    ]

    check_pmids = sorted(set(["36972738", "36835831", "36246954", "35821786"] + exp_pmids))
    for pid in check_pmids:
        rec = cache_by_pmid.get(pid)
        if not rec:
            continue
        pmcid = rec.get("pmcid", "")
        if pmcid and pmcid != "PMC11804186":
            xml_file = xml_dir / f"{pmcid}.xml"
            ok = download_pmc_fulltext(pmcid, xml_file)
            pres = parse_pmc_xml_tables(xml_file, tables_dir) if ok else {"n_tables": 0, "has_body": False}
            oa_recovery_log.append(
                {
                    "pmcid": pmcid,
                    "pmid": pid,
                    "doi": rec.get("doi", ""),
                    "title": rec.get("title", ""),
                    "downloaded": ok,
                    "n_tables": pres.get("n_tables", 0),
                    "source": "missed_oa_or_expanded_block_b",
                }
            )
            time.sleep(0.3)
        elif not pmcid:
            oa_recovery_log.append(
                {
                    "pmcid": "",
                    "pmid": pid,
                    "doi": rec.get("doi", ""),
                    "title": rec.get("title", ""),
                    "downloaded": False,
                    "n_tables": 0,
                    "source": "no_pmcid_in_pubmed",
                }
            )

    summary = {
        "expanded_block_b_query": EXPANDED_BLOCK_B_QUERY,
        "expanded_block_b_hits": exp_count,
        "expanded_block_b_fetched": len(exp_pmids),
        "ncbi_cache_total_pmids": len(cache_by_pmid),
        "gps_poag_pmc11804186_downloaded": gps_ok,
        "gps_poag_pmc11804186_tables": gps_parse.get("n_tables", 0),
        "oa_recovery_log": oa_recovery_log,
    }
    (raw_path / "oa_recovery_patch_log.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "oa_recovery_log"}, indent=2))
    for item in oa_recovery_log:
        if item["downloaded"] or item["pmid"] in {"36972738", "36835831", "36246954", "35821786"}:
            print(f"  PMID={item['pmid']:9s} | PMC={item['pmcid']:12s} | dl={item['downloaded']} | tables={item['n_tables']} | {item['title'][:85]}")
    return summary


if __name__ == "__main__":
    run_oa_recovery()
