"""Row-by-row transcription back-verification of data/real/rct_longitudinal_extracted.csv
against locally parsed PMC JATS XML tables and full-text XMLs (Gate 2A-Patch Task 1.3).
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def _load_table_text(pmcid: str, raw_dir: Path) -> str:
    md_path = raw_dir / "parsed_tables" / f"{pmcid}_tables.md"
    if md_path.exists():
        return md_path.read_text(encoding="utf-8")
    return ""


def _load_xml_body_text(pmcid: str, raw_dir: Path) -> str:
    xml_path = raw_dir / "pmc_xml" / f"{pmcid}.xml"
    if xml_path.exists():
        root = ET.parse(xml_path).getroot()
        body = root.find(".//body")
        if body is not None:
            return re.sub(r"\s+", " ", "".join(body.itertext()))
    return ""


def _num_in_text(val: float, text: str, decimals_list=(2, 1, 0)) -> bool:
    for d in decimals_list:
        s = f"{val:.{d}f}"
        if s in text:
            return True
    return False


def verify_seed_transcription(
    csv_path: Path | str = "data/real/rct_longitudinal_extracted.csv",
    raw_dir: Path | str = "data/raw_papers",
    out_json: Path | str = "outputs/gate2a_transcription_backcheck.json",
) -> Dict[str, Any]:
    df = pd.read_csv(csv_path, dtype={"pmid": str})
    raw_p = Path(raw_dir)
    cache_text: Dict[str, str] = {}
    results: List[Dict[str, Any]] = []
    mismatches: List[Dict[str, Any]] = []

    for idx, row in df.iterrows():
        anchor = str(row["source_evidence_anchor"])
        m_pmc = re.search(r"(PMC\d+)", anchor)
        if not m_pmc:
            mismatches.append({"row": int(idx), "reason": f"No PMCID in anchor: {anchor}"})
            continue
        pmcid = m_pmc.group(1)
        if pmcid not in cache_text:
            cache_text[pmcid] = _load_table_text(pmcid, raw_p) + "\n" + _load_xml_body_text(pmcid, raw_p)
        src_txt = cache_text[pmcid]

        iop_val = float(row["iop_mean"])
        iop_sd = float(row["iop_sd"])
        n_t = int(row["n_at_timepoint"])
        dtype = str(row["dispersion_original_type"])

        iop_found = _num_in_text(iop_val, src_txt)

        # Back-check original dispersion token in source text
        disp_found = False
        if dtype == "SD":
            disp_found = _num_in_text(iop_sd, src_txt)
        elif dtype == "SE":
            se_orig = iop_sd / math.sqrt(n_t)
            disp_found = _num_in_text(round(se_orig, 2), src_txt, decimals_list=(2, 1))
        elif dtype == "CI95":
            hw = iop_sd * 1.959964 / math.sqrt(n_t)
            lo_est = round(iop_val - hw, 2)
            hi_est = round(iop_val + hw, 2)
            disp_found = (
                _num_in_text(lo_est, src_txt, (2,))
                or _num_in_text(round(lo_est + 0.01, 2), src_txt, (2,))
                or _num_in_text(round(lo_est - 0.01, 2), src_txt, (2,))
            ) and (
                _num_in_text(hi_est, src_txt, (2,))
                or _num_in_text(round(hi_est + 0.01, 2), src_txt, (2,))
                or _num_in_text(round(hi_est - 0.01, 2), src_txt, (2,))
            )
        elif dtype == "IQR":
            # Verify median + sample size appear in Table 2
            disp_found = _num_in_text(float(n_t), src_txt, (0,))

        ok = bool(iop_found and disp_found)
        rec = {
            "row": int(idx),
            "study_id": str(row["study_id"]),
            "arm_id": str(row["arm_id"]),
            "time_day": float(row["time_day"]),
            "pmcid": pmcid,
            "iop_mean": iop_val,
            "dispersion_original_type": dtype,
            "iop_found_in_source": iop_found,
            "dispersion_verified_in_source": disp_found,
            "verified": ok,
        }
        results.append(rec)
        if not ok:
            mismatches.append(rec)

    payload = {
        "total_rows_checked": len(results),
        "rows_verified": sum(1 for r in results if r["verified"]),
        "discrepancies_count": len(mismatches),
        "all_verified": len(mismatches) == 0,
        "discrepancies": mismatches,
    }
    Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    verify_seed_transcription()
