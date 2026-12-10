"""Automated Pre-Fit Physical & Statistical Sanity Validator for Gate 2 real clinical data.

Enforces:
1. Schema completeness, enum constraints, and mandatory provenance (pmid/doi + source_evidence_anchor).
2. Epidemiological bounds: n(t) <= n_baseline, IOP_mean in [2, 45], IOP_sd in [0.5, 18], meds in [0, 5].
3. Physical solvability: baseline R_TM > 0 and within plausible glaucoma range [4, 40] mmHg/(uL/min).
4. Experimental design coverage matrix across [Procedure x MMC Route x MMC Dose x Timepoints]
   plus collinearity/confounding blind-spot diagnostics.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.physics import compute_baseline_rtm

REQUIRED_COLUMNS: List[str] = [
    "study_id",
    "first_author",
    "year",
    "pmid",
    "doi",
    "design",
    "arm_id",
    "procedure",
    "sample_size_baseline",
    "baseline_washout",
    "baseline_iop_mean",
    "baseline_iop_sd",
    "baseline_meds_mean",
    "mmc_conc_mg_ml",
    "mmc_dose_ug",
    "mmc_route",
    "mmc_duration_min",
    "time_day",
    "n_at_timepoint",
    "iop_mean",
    "iop_sd",
    "dispersion_original_type",
    "meds_mean",
    "meds_sd",
    "data_source",
    "source_evidence_anchor",
    "needling_rate_pct",
    "early_hypotony_rate_pct",
    "hypotony_definition",
    "complete_success_12m_pct",
    "qualified_success_12m_pct",
    "success_definition",
    "notes",
]

ALLOWED_ENUMS: Dict[str, set] = {
    "design": {"RCT", "Prospective", "Retrospective"},
    "procedure": {"XEN45", "XEN63", "PreserFlo", "Trab"},
    "baseline_washout": {"Yes", "No", "Mixed", "NR"},
    "mmc_route": {"Sponge", "Injection", "None", "NR"},
    "dispersion_original_type": {"SD", "SE", "CI95", "IQR", "Range", "NR"},
    "data_source": {"Table", "Vector_PDF_Plot", "Calibrated_Raster_Plot", "Digitized_Plot", "Text"},
}

OPTIONAL_GATE2A_FINAL_COLUMNS: List[str] = [
    "baseline_iop_is_washed_out",
    "baseline_meds_at_iop_measurement",
    "pre_washout_meds_mean",
    "sensitivity_flag",
]


def convert_dispersion_to_sd(
    value: float,
    dispersion_type: str,
    n: int,
    q25: float | None = None,
    q75: float | None = None,
) -> float:
    """Deterministic conversion of SE, 95% CI half-width, or IQR (Wan et al. 2014) to SD."""
    if n <= 1:
        raise ValueError(f"Sample size n must be > 1, got {n}")
    if dispersion_type == "SD":
        return float(value)
    if dispersion_type == "SE":
        return float(value) * math.sqrt(n)
    if dispersion_type == "CI95":
        # value = half-width (upper - lower) / 2
        return float(value) * math.sqrt(n) / 1.959964
    if dispersion_type == "IQR":
        if q25 is not None and q75 is not None:
            iqr = float(q75) - float(q25)
        else:
            iqr = float(value)
        return iqr / 1.3489795
    raise ValueError(f"Unsupported dispersion_type: {dispersion_type}")


def validate_real_dataset(csv_path: Path | str) -> Dict[str, Any]:
    """Run all hard and soft pre-fit sanity checks on an extracted real-data CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    errors: List[str] = []
    warnings: List[str] = []

    # 1. Schema completeness
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required schema columns: {missing_cols}")
        return {"passed": False, "errors": errors, "warnings": warnings}

    if df.empty:
        errors.append("Dataset contains 0 rows.")
        return {"passed": False, "errors": errors, "warnings": warnings}

    # Check primary key uniqueness
    dup_mask = df.duplicated(subset=["study_id", "arm_id", "time_day"], keep=False)
    if dup_mask.any():
        dups = df.loc[dup_mask, ["study_id", "arm_id", "time_day"]].to_dict(orient="records")
        errors.append(f"Duplicate (study_id, arm_id, time_day) keys found: {dups[:5]}")

    # Check enums & mandatory provenance
    for col, allowed in ALLOWED_ENUMS.items():
        bad = set(df[col].dropna().astype(str)) - allowed
        if bad:
            errors.append(f"Column '{col}' contains disallowed enum values: {sorted(bad)}")
        if df[col].isna().any():
            errors.append(f"Column '{col}' has missing values in {int(df[col].isna().sum())} rows.")

    for idx, row in df.iterrows():
        has_id = pd.notna(row["pmid"]) and str(row["pmid"]).strip() != ""
        has_doi = pd.notna(row["doi"]) and str(row["doi"]).strip() != ""
        if not (has_id or has_doi):
            errors.append(f"Row {idx} ({row['arm_id']}): missing both pmid and doi.")
        if pd.isna(row["source_evidence_anchor"]) or str(row["source_evidence_anchor"]).strip() == "":
            errors.append(f"Row {idx} ({row['arm_id']}): missing source_evidence_anchor.")

        # 2. Epidemiological logic checks
        n_base = row["sample_size_baseline"]
        n_t = row["n_at_timepoint"]
        if pd.isna(n_base) or n_base <= 0:
            errors.append(f"Row {idx} ({row['arm_id']}): invalid sample_size_baseline={n_base}.")
        if pd.isna(n_t) or n_t <= 0:
            errors.append(f"Row {idx} ({row['arm_id']}): invalid n_at_timepoint={n_t}.")
        elif pd.notna(n_base) and n_t > n_base:
            errors.append(f"Row {idx} ({row['arm_id']} t={row['time_day']}): n_at_timepoint ({n_t}) > sample_size_baseline ({n_base}).")

        iop_m = row["iop_mean"]
        iop_s = row["iop_sd"]
        if pd.isna(iop_m) or not (2.0 <= float(iop_m) <= 45.0):
            errors.append(f"Row {idx} ({row['arm_id']} t={row['time_day']}): iop_mean={iop_m} outside [2, 45] mmHg.")
        if pd.isna(iop_s) or not (0.5 <= float(iop_s) <= 18.0):
            errors.append(f"Row {idx} ({row['arm_id']} t={row['time_day']}): iop_sd={iop_s} outside [0.5, 18] mmHg.")

        meds_m = row["meds_mean"]
        if pd.isna(meds_m):
            warnings.append(f"Row {idx} ({row['arm_id']} t={row['time_day']}): meds_mean is missing.")
        elif not (0.0 <= float(meds_m) <= 5.0):
            errors.append(f"Row {idx} ({row['arm_id']} t={row['time_day']}): meds_mean={meds_m} outside [0, 5].")

        if pd.isna(row["time_day"]) or float(row["time_day"]) < 0.0:
            errors.append(f"Row {idx} ({row['arm_id']}): invalid time_day={row['time_day']}.")

        # Washout consistency check (when Gate 2A-Final columns are present)
        if "baseline_iop_is_washed_out" in df.columns and "baseline_meds_at_iop_measurement" in df.columns:
            wo_flag = str(row["baseline_iop_is_washed_out"]).strip()
            if wo_flag not in {"Yes", "No"}:
                errors.append(f"Row {idx} ({row['arm_id']}): baseline_iop_is_washed_out must be Yes/No, got {wo_flag}.")
            meds_at_iop = float(row["baseline_meds_at_iop_measurement"]) if pd.notna(row["baseline_meds_at_iop_measurement"]) else float("nan")
            if wo_flag == "Yes" and (not np.isfinite(meds_at_iop) or abs(meds_at_iop) > 1e-9):
                errors.append(
                    f"Row {idx} ({row['arm_id']}): washed-out baseline must have baseline_meds_at_iop_measurement == 0.0, got {meds_at_iop}."
                )

    # 3. Physical solvability pre-check per arm (baseline R_TM)
    arm_summaries: List[Dict[str, Any]] = []
    for (study_id, arm_id), grp in df.groupby(["study_id", "arm_id"], sort=True):
        grp_s = grp.sort_values("time_day")
        first = grp_s.iloc[0]
        base_iop = float(first["baseline_iop_mean"])
        if "baseline_meds_at_iop_measurement" in grp_s.columns and pd.notna(first["baseline_meds_at_iop_measurement"]):
            base_meds = float(first["baseline_meds_at_iop_measurement"])
        elif str(first["baseline_washout"]).strip() == "Yes":
            base_meds = 0.0
        else:
            base_meds = float(first["baseline_meds_mean"]) if pd.notna(first["baseline_meds_mean"]) else 0.0
        has_t0 = bool((grp_s["time_day"] == 0.0).any())
        if not has_t0:
            warnings.append(f"Arm {study_id}/{arm_id}: no explicit time_day=0 row (using baseline_iop_mean column).")

        try:
            r_tm = float(compute_baseline_rtm(base_iop, n_med_baseline=base_meds))
            r_tm_flag = "OK"
            if not (4.0 <= r_tm <= 40.0):
                r_tm_flag = "FLAG_PHYSIOLOGY_RANGE"
                warnings.append(
                    f"Arm {study_id}/{arm_id}: baseline R_TM={r_tm:.2f} mmHg/(uL/min) outside [4, 40] "
                    f"(baseline IOP={base_iop}, meds_at_iop={base_meds})."
                )
        except ValueError as exc:
            r_tm = float("nan")
            r_tm_flag = "FAIL_UNSOLVABLE"
            errors.append(f"Arm {study_id}/{arm_id}: baseline R_TM unsolvable ({exc}).")

        wo_is = (
            str(first["baseline_iop_is_washed_out"]).strip()
            if "baseline_iop_is_washed_out" in grp_s.columns and pd.notna(first["baseline_iop_is_washed_out"])
            else ("Yes" if str(first["baseline_washout"]).strip() == "Yes" else "No")
        )
        sens_flag = (
            str(first["sensitivity_flag"]).strip()
            if "sensitivity_flag" in grp_s.columns and pd.notna(first["sensitivity_flag"])
            else "clean_standalone_oag"
        )
        data_sources = sorted(grp_s["data_source"].dropna().astype(str).unique().tolist())

        arm_summaries.append(
            {
                "study_id": study_id,
                "arm_id": arm_id,
                "first_author": str(first["first_author"]),
                "year": int(first["year"]),
                "pmid": str(first["pmid"]) if pd.notna(first["pmid"]) else "",
                "doi": str(first["doi"]) if pd.notna(first["doi"]) else "",
                "design": str(first["design"]),
                "procedure": str(first["procedure"]),
                "sample_size_baseline": int(first["sample_size_baseline"]),
                "baseline_washout": str(first["baseline_washout"]),
                "baseline_iop_is_washed_out": wo_is,
                "mmc_conc_mg_ml": float(first["mmc_conc_mg_ml"]) if pd.notna(first["mmc_conc_mg_ml"]) else None,
                "mmc_route": str(first["mmc_route"]),
                "n_timepoints": int(len(grp_s)),
                "max_time_day": float(grp_s["time_day"].max()),
                "baseline_iop_mean": base_iop,
                "baseline_meds_mean": float(first["baseline_meds_mean"]) if pd.notna(first["baseline_meds_mean"]) else 0.0,
                "baseline_meds_at_iop_measurement": base_meds,
                "r_tm_est": round(r_tm, 3) if np.isfinite(r_tm) else None,
                "r_tm_status": r_tm_flag,
                "data_sources": "+".join(data_sources),
                "sensitivity_flag": sens_flag,
                "meds_observed_n": int(grp_s["meds_mean"].notna().sum()),
                "source_evidence_anchor": str(first["source_evidence_anchor"]),
            }
        )

    # 4. Experimental design coverage matrix & collinearity check
    arms_df = pd.DataFrame(arm_summaries)
    coverage = (
        arms_df.groupby(["procedure", "mmc_route", "mmc_conc_mg_ml"], dropna=False)
        .agg(
            n_arms=("arm_id", "count"),
            total_eyes=("sample_size_baseline", "sum"),
            median_timepoints=("n_timepoints", "median"),
            max_day=("max_time_day", "max"),
        )
        .reset_index()
        .to_dict(orient="records")
    )

    # Check within-procedure MMC dose contrast & route confounding
    collinearity_notes: List[str] = []
    for proc, pgrp in arms_df.groupby("procedure"):
        doses = sorted(pgrp["mmc_conc_mg_ml"].dropna().unique().tolist())
        routes = sorted(pgrp["mmc_route"].dropna().unique().tolist())
        if len(doses) < 2:
            collinearity_notes.append(
                f"{proc}: only {len(doses)} MMC concentration level(s) ({doses}); within-procedure MMC dose contrast absent."
            )
        if len(routes) == 1:
            collinearity_notes.append(
                f"{proc}: single MMC route ({routes[0]}); route effect cannot be separated within {proc} alone."
            )

    all_procs = set(arms_df["procedure"].unique())
    missing_procs = sorted({"XEN45", "XEN63", "PreserFlo", "Trab"} - all_procs)
    if missing_procs:
        collinearity_notes.append(f"Missing procedure(s) in current seed dataset: {missing_procs}.")

    # 5. Quantitative medication coverage & M1b design-matrix full-rank check
    n_total_rows = int(len(df))
    n_meds_obs = int(df["meds_mean"].notna().sum())
    postop_df = df[df["time_day"] > 0]
    n_postop_rows = int(len(postop_df))
    n_postop_meds_obs = int(postop_df["meds_mean"].notna().sum()) if n_postop_rows > 0 else 0
    missing_meds_rows = [
        {"study_id": str(r["study_id"]), "arm_id": str(r["arm_id"]), "time_day": float(r["time_day"])}
        for _, r in df[df["meds_mean"].isna()].iterrows()
    ]
    meds_coverage = {
        "overall_observed": n_meds_obs,
        "overall_total": n_total_rows,
        "overall_pct": round(100.0 * n_meds_obs / max(1, n_total_rows), 1),
        "postop_observed": n_postop_meds_obs,
        "postop_total": n_postop_rows,
        "postop_pct": round(100.0 * n_postop_meds_obs / max(1, n_postop_rows), 1),
        "missing_rows_count": len(missing_meds_rows),
        "missing_rows": missing_meds_rows,
    }

    # M1b design matrix columns: [Intercept, I(PreserFlo), I(XEN45), I(XEN63), I(Injection), MMC_conc]
    m1b_sub = arms_df[arms_df["mmc_conc_mg_ml"].notna() & arms_df["mmc_route"].isin(["Sponge", "Injection"])].copy()
    if len(m1b_sub) > 0:
        X = np.column_stack(
            [
                np.ones(len(m1b_sub)),
                (m1b_sub["procedure"] == "PreserFlo").astype(float),
                (m1b_sub["procedure"] == "XEN45").astype(float),
                (m1b_sub["procedure"] == "XEN63").astype(float),
                (m1b_sub["mmc_route"] == "Injection").astype(float),
                m1b_sub["mmc_conc_mg_ml"].astype(float),
            ]
        )
        rank = int(np.linalg.matrix_rank(X))
        n_cols = int(X.shape[1])
        cond = float(np.linalg.cond(X)) if rank == n_cols else float("inf")
        design_matrix_diag = {
            "n_arms_in_m1b": int(len(m1b_sub)),
            "n_columns": n_cols,
            "matrix_rank": rank,
            "is_full_rank": bool(rank == n_cols),
            "condition_number": round(cond, 2) if np.isfinite(cond) else None,
            "columns": ["Intercept(Trab_Sponge)", "I(PreserFlo)", "I(XEN45)", "I(XEN63)", "I(Injection)", "MMC_conc"],
        }
    else:
        design_matrix_diag = {"n_arms_in_m1b": 0, "n_columns": 6, "matrix_rank": 0, "is_full_rank": False, "condition_number": None}

    return {
        "passed": len(errors) == 0,
        "n_rows": n_total_rows,
        "n_studies": int(df["study_id"].nunique()),
        "n_arms": int(len(arm_summaries)),
        "total_eyes": int(arms_df["sample_size_baseline"].sum()),
        "errors": errors,
        "warnings": warnings,
        "arm_summaries": arm_summaries,
        "design_coverage": coverage,
        "collinearity_diagnostics": collinearity_notes,
        "meds_coverage": meds_coverage,
        "m1b_design_matrix": design_matrix_diag,
    }


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "data/real/rct_longitudinal_extracted.csv"
    report = validate_real_dataset(target)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        sys.exit(1)
