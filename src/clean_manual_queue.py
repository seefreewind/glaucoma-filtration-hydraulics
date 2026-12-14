"""Strict Standalone Adult OAG Eligibility Filter for Manual Fetch Queue (Gate 2A-Patch Task 2).

All metadata fields (first_author, year, journal, pmid, doi, title) are rendered strictly
from canonical NCBI PubMed XML cache (data/raw_papers/ncbi_metadata_cache.json).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.lit_search import _classify_study, _detect_procedures

# Ordered priority anchors (PMID -> (marginal_value_rank, blind_spot_resolved))
PRIORITY_STANDALONE_ANCHORS: Dict[str, Tuple[int, str]] = {
    "34051211": (1, "Pivotal FDA multicenter RCT: PreserFlo 0.2 mg/mL vs Trab 0.2 mg/mL (1-yr dense visits + washout)"),
    "37769852": (2, "Pivotal FDA multicenter RCT 2-yr follow-up: anchors asymptotic R_max and 24-month meds"),
    "40912402": (3, "Pivotal FDA multicenter RCT 5-yr follow-up: external long-term trajectory validation"),
    "34329772": (4, "Within-study PreserFlo 0.2 vs 0.4 mg/mL MMC dose contrast (2-yr prospective)"),
    "36137526": (5, "RCT head-to-head PreserFlo 0.2 vs 0.4 mg/mL MMC (2-yr)"),
    "37968512": (6, "RCT head-to-head Trab MMC Sponge vs Subconjunctival Injection (breaks route/procedure collinearity)"),
    "36972738": (7, "Multicenter RCT (Gold-Standard Pathway Study): Standalone XEN 45 vs Trab (12-mo)"),
    "41638527": (8, "International multicenter XEN 63 vs XEN 45 head-to-head lumen-resistance contrast"),
    "39004222": (9, "Standalone XEN 45 vs Trab comparative cohort with MMC dose contrast"),
    "42521085": (10, "Standalone XEN 45 / PreserFlo / Trab multi-arm comparison"),
    "32173344": (11, "Large prospective standalone PreserFlo 0.2 vs 0.4 mg/mL MMC cohort"),
}

EXCLUSION_RULES: List[Tuple[str, List[str]]] = [
    ("excluded_pediatric", [r"\bchildhood\b", r"\bpediatric\b", r"\bpaediatric\b", r"\bcongenital\b"]),
    ("excluded_secondary_syndrome", [r"sturge[\s-]*weber", r"port[\s-]*wine", r"\buveitic\b", r"\bneovascular\b", r"\bangle[\s-]*closure\b"]),
    ("excluded_ppv", [r"\bvitrectomy\b", r"\bppv\b", r"pars plana", r"silicone oil"]),
    ("excluded_endothelial_endpoint", [r"corneal endothelial", r"endothelial cell"]),
    ("excluded_case_series", [r"\bcase series\b", r"\bcase report\b"]),
    (
        "excluded_phaco_combined",
        [
            r"phaco[\s-]*trabeculectomy",
            r"phaco[\s-]*xen",
            r"in combination with phaco",
            r"combined with phaco",
            r"combined phaco",
            r"impact of phacoemulsification combined",
        ],
    ),
]


def _check_exclusion(title: str, abstract: str) -> Optional[str]:
    t_low = title.lower()
    for reason, pats in EXCLUSION_RULES:
        if any(re.search(p, t_low) for p in pats):
            return reason
    # Also check abstract for Sturge-Weber / PPV / childhood
    a_low = abstract.lower()
    for reason, pats in EXCLUSION_RULES[:3]:
        if any(re.search(p, a_low) for p in pats):
            return reason
    return None


def clean_manual_fetch_queue(raw_dir: Path | str = "data/raw_papers") -> Dict[str, Any]:
    raw_path = Path(raw_dir)
    cache: Dict[str, Dict[str, Any]] = json.loads((raw_path / "ncbi_metadata_cache.json").read_text(encoding="utf-8"))
    tables_dir = raw_path / "parsed_tables"
    harvested_pmcids = {
        p.stem.replace("_tables", "")
        for p in tables_dir.glob("PMC*_tables.json")
        if not p.name.startswith("._")
    }

    # Combine PMIDs from existing manual_fetch_queue.csv + PRIORITY_STANDALONE_ANCHORS
    q_old = pd.read_csv(raw_path / "manual_fetch_queue.csv", dtype={"pmid": str})
    cand_pmids = sorted(set(q_old["pmid"].dropna().str.strip().tolist() + list(PRIORITY_STANDALONE_ANCHORS.keys())))

    clean_rows: List[Dict[str, Any]] = []
    excluded_rows: List[Dict[str, Any]] = []

    for pid in cand_pmids:
        rec = cache.get(pid)
        if not rec:
            continue

        pmcid = rec.get("pmcid", "")
        if pmcid and pmcid in harvested_pmcids:
            excluded_rows.append(
                {
                    "pmid": pid,
                    "first_author": rec.get("first_author", ""),
                    "year": rec.get("year", 0),
                    "exclusion_reason": "already_harvested_oa_xml",
                    "title": rec.get("title", ""),
                }
            )
            continue

        title = rec.get("title", "")
        abstract = rec.get("abstract", "")
        excl = _check_exclusion(title, abstract)
        if excl and pid not in PRIORITY_STANDALONE_ANCHORS:
            excluded_rows.append(
                {
                    "pmid": pid,
                    "first_author": rec.get("first_author", ""),
                    "year": rec.get("year", 0),
                    "exclusion_reason": excl,
                    "title": title,
                }
            )
            continue

        procs = _detect_procedures(f"{title} {abstract}")
        tier, design_guess, why_auto = _classify_study(title, abstract, rec.get("pub_types", []), procs)

        author_clean = re.sub(r"[^A-Za-z]", "", rec.get("first_author", "")).upper() or "STUDY"
        study_id = f"{author_clean}_{rec.get('year', 0)}_{pid}"

        if pid in PRIORITY_STANDALONE_ANCHORS:
            rank, why_needed = PRIORITY_STANDALONE_ANCHORS[pid]
        else:
            rank = 50 + tier * 10
            why_needed = why_auto

        clean_rows.append(
            {
                "priority_rank": rank,
                "study_id": study_id,
                "first_author": rec.get("first_author", ""),
                "year": int(rec.get("year", 0)),
                "journal": rec.get("journal", ""),
                "pmid": pid,
                "pmcid": pmcid,
                "doi": rec.get("doi", ""),
                "priority_tier": tier,
                "design": design_guess,
                "procedures_covered": ";".join(procs),
                "why_needed": why_needed,
                "title": title,
            }
        )

    df_clean = pd.DataFrame(clean_rows).sort_values(
        by=["priority_rank", "priority_tier", "year"], ascending=[True, True, False]
    ).reset_index(drop=True)
    df_excl = pd.DataFrame(excluded_rows).sort_values(by=["exclusion_reason", "year"], ascending=[True, False]).reset_index(drop=True)

    df_clean.to_csv(raw_path / "manual_fetch_queue_clean.csv", index=False)
    df_excl.to_csv(raw_path / "manual_queue_exclusions.csv", index=False)

    res = {
        "clean_queue_count": len(df_clean),
        "excluded_count": len(df_excl),
        "exclusion_breakdown": df_excl["exclusion_reason"].value_counts().to_dict() if not df_excl.empty else {},
        "top_10_study_ids": df_clean["study_id"].head(10).tolist(),
    }
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    clean_manual_fetch_queue()
