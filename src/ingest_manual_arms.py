"""Standardized ingestion script for manually supplied non-OA clinical arms (Gate 2A-Patch Task 3).

Scans data/manual_uploads/*.csv (excluding manual_arms_template.csv), optionally converts
raw SE/CI95/IQR dispersion values to SD, validates with src/validate_real_data.py, and merges
with data/real/rct_longitudinal_extracted.csv into data/real/rct_longitudinal_master.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.validate_real_data import (
    OPTIONAL_GATE2A_FINAL_COLUMNS,
    REQUIRED_COLUMNS,
    convert_dispersion_to_sd,
    validate_real_dataset,
)

SUPERSEDED_OA_RULES = {
    # When full 6-visit GPS ITT RCT (Sheybani 2023) is ingested, drop the 2-visit POAG subgroup (Ahmed 2025)
    "SHEYBANI_2023_36972738": ["AHMED_2025_39915236"],
}


def _apply_raw_dispersion_conversion(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw SE / CI95 half-width / IQR in iop_sd column into SD when --convert-raw-dispersion is set."""
    out = df.copy()
    for idx, row in out.iterrows():
        dtype = str(row.get("dispersion_original_type", "SD")).strip()
        if dtype in {"SE", "CI95", "IQR"} and pd.notna(row["iop_sd"]) and pd.notna(row["n_at_timepoint"]):
            out.at[idx, "iop_sd"] = round(
                convert_dispersion_to_sd(float(row["iop_sd"]), dtype, int(row["n_at_timepoint"])), 3
            )
    return out


def ingest_and_merge(
    oa_csv: Path | str = "data/real/rct_longitudinal_extracted.csv",
    uploads_dir: Path | str = "data/manual_uploads",
    master_csv: Path | str = "data/real/rct_longitudinal_master.csv",
    convert_raw_dispersion: bool = False,
) -> Dict[str, Any]:
    oa_path = Path(oa_csv)
    up_path = Path(uploads_dir)
    master_path = Path(master_csv)

    frames: List[pd.DataFrame] = []
    if oa_path.exists():
        frames.append(pd.read_csv(oa_path, dtype={"pmid": str}))

    ingested_files: List[str] = []
    if up_path.exists():
        for csv_file in sorted(up_path.glob("*.csv")):
            if csv_file.name.startswith("._") or csv_file.name == "manual_arms_template.csv":
                continue
            df_u = pd.read_csv(csv_file, dtype={"pmid": str})
            if df_u.empty:
                continue
            if convert_raw_dispersion:
                df_u = _apply_raw_dispersion_conversion(df_u)
            frames.append(df_u)
            ingested_files.append(csv_file.name)

    if not frames:
        raise RuntimeError("No OA or manual CSV files available to merge.")

    merged = pd.concat(frames, ignore_index=True)

    # Deduplicate superseded OA subgroups (e.g., AHMED_2025 superseded by SHEYBANI_2023)
    present_studies = set(merged["study_id"].astype(str).unique())
    superseded_dropped: List[str] = []
    for superseding_sid, obsolete_list in SUPERSEDED_OA_RULES.items():
        if superseding_sid in present_studies:
            for obs in obsolete_list:
                if obs in present_studies:
                    merged = merged[merged["study_id"].astype(str) != obs].copy()
                    superseded_dropped.append(obs)

    # Backfill Gate 2A-Final washout & sensitivity columns for OA seed rows
    if "baseline_iop_is_washed_out" not in merged.columns:
        merged["baseline_iop_is_washed_out"] = ""
    if "baseline_meds_at_iop_measurement" not in merged.columns:
        merged["baseline_meds_at_iop_measurement"] = pd.NA
    if "pre_washout_meds_mean" not in merged.columns:
        merged["pre_washout_meds_mean"] = pd.NA
    if "sensitivity_flag" not in merged.columns:
        merged["sensitivity_flag"] = ""

    for idx, row in merged.iterrows():
        wo = str(row.get("baseline_iop_is_washed_out", "")).strip()
        if wo not in {"Yes", "No"}:
            wo = "Yes" if str(row.get("baseline_washout", "No")).strip() == "Yes" else "No"
            merged.at[idx, "baseline_iop_is_washed_out"] = wo
        if pd.isna(row.get("pre_washout_meds_mean")) or str(row.get("pre_washout_meds_mean")).strip() == "":
            merged.at[idx, "pre_washout_meds_mean"] = row["baseline_meds_mean"]
        if pd.isna(row.get("baseline_meds_at_iop_measurement")) or str(row.get("baseline_meds_at_iop_measurement")).strip() == "":
            merged.at[idx, "baseline_meds_at_iop_measurement"] = 0.0 if wo == "Yes" else row["baseline_meds_mean"]
        if pd.isna(row.get("sensitivity_flag")) or str(row.get("sensitivity_flag")).strip() == "":
            merged.at[idx, "sensitivity_flag"] = "clean_standalone_oag"

    # Ensure deterministic schema column order (REQUIRED_COLUMNS + OPTIONAL_GATE2A_FINAL_COLUMNS)
    ordered_cols = REQUIRED_COLUMNS + [c for c in OPTIONAL_GATE2A_FINAL_COLUMNS if c not in REQUIRED_COLUMNS]
    for col in ordered_cols:
        if col not in merged.columns:
            merged[col] = ""
    merged = merged[ordered_cols]
    merged = merged.drop_duplicates(subset=["study_id", "arm_id", "time_day"], keep="last").reset_index(drop=True)

    master_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(master_path, index=False)

    # Also keep external_validation_arm_endpoints.csv synchronized with frozen master
    try:
        from src.build_gate2a_final_datasets import build_arm_endpoints
        ep_df = build_arm_endpoints(merged)
        ep_df.to_csv("data/real/external_validation_arm_endpoints.csv", index=False)
    except Exception:
        pass

    val_report = validate_real_dataset(master_path)
    val_report["superseded_studies_dropped"] = superseded_dropped
    summary = {
        "master_csv": str(master_path),
        "manual_files_ingested": ingested_files,
        "superseded_studies_dropped": superseded_dropped,
        "total_rows": len(merged),
        "validation_passed": val_report["passed"],
        "n_studies": val_report["n_studies"],
        "n_arms": val_report["n_arms"],
        "total_eyes": val_report["total_eyes"],
        "m1b_full_rank": val_report["m1b_design_matrix"]["is_full_rank"],
        "errors": val_report["errors"],
        "warnings_count": len(val_report["warnings"]),
    }
    Path("outputs/gate2a_master_validation.json").write_text(json.dumps(val_report, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Validate and merge manual clinical arms into master CSV.")
    parser.add_argument("--convert-raw-dispersion", action="store_true", help="Convert raw SE/CI95/IQR values in uploaded files to SD.")
    args = parser.parse_args()
    res = ingest_and_merge(convert_raw_dispersion=args.convert_raw_dispersion)
    print(json.dumps(res, indent=2))
    if not res["validation_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
