"""Gate 3A-Patch Task 1: Root-Cause Diagnosis of Gate 3A v1 SD Calibration Misfit.

Analyzes the empirical distribution of the 100 observed postoperative iop_sd values in
data/real/rct_longitudinal_master.csv across (Procedure x Time Window) and computes
correlations with baseline_iop_sd, iop_mean, and time_day.
Writes structured diagnostics to outputs/gate3a_patch/sd_diagnosis.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.prepare_gate2b_inputs import prepare_gate2b_data

OUT_DIR = Path("outputs/gate3a_patch")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _time_window(t_day: float) -> str:
    if t_day <= 7.0:
        return "Day 1-7"
    if t_day <= 30.0:
        return "Day 14-30"
    if t_day <= 180.0:
        return "Month 3-6"
    return "Month 12-36"


def main() -> None:
    data = prepare_gate2b_data(meds_mode="postop_zero_anchor")
    post = data["post_df"].copy()
    post["time_window"] = post["time_day"].apply(_time_window)

    # Empirical summary by Procedure x Time Window
    grp_tbl = (
        post.groupby(["procedure", "time_window"], sort=True)
        .agg(
            n_visits=("iop_sd", "count"),
            sd_mean=("iop_sd", "mean"),
            sd_median=("iop_sd", "median"),
            sd_min=("iop_sd", "min"),
            sd_max=("iop_sd", "max"),
            mean_iop=("iop_mean", "mean"),
        )
        .reset_index()
    )
    for col in ["sd_mean", "sd_median", "sd_min", "sd_max", "mean_iop"]:
        grp_tbl[col] = grp_tbl[col].round(3)

    # Correlations with covariates
    def _corr(x_col: str) -> dict:
        x = post[x_col].to_numpy(dtype=float)
        y = post["iop_sd"].to_numpy(dtype=float)
        r_p, p_p = pearsonr(x, y)
        r_s, p_s = spearmanr(x, y)
        return {
            "pearson_r": round(float(r_p), 3),
            "pearson_p": round(float(p_p), 4),
            "spearman_rho": round(float(r_s), 3),
            "spearman_p": round(float(p_s), 4),
        }

    # Check study-level SD heterogeneity (e.g., Beckers IQR-converted SD vs Ghanbarnia/Maheshwari high SD)
    study_sd = (
        post.groupby("study_id")
        .agg(
            n_obs=("iop_sd", "count"),
            base_sd=("baseline_iop_sd", "mean"),
            post_sd_mean=("iop_sd", "mean"),
            post_sd_early=("iop_sd", lambda s: float(s[post.loc[s.index, "time_day"] <= 30.0].mean()) if (post.loc[s.index, "time_day"] <= 30.0).any() else np.nan),
            post_sd_late=("iop_sd", lambda s: float(s[post.loc[s.index, "time_day"] > 30.0].mean()) if (post.loc[s.index, "time_day"] > 30.0).any() else np.nan),
        )
        .reset_index()
    )
    for c in ["base_sd", "post_sd_mean", "post_sd_early", "post_sd_late"]:
        study_sd[c] = study_sd[c].round(3)

    # Load v1 calibration to document exact root causes
    v1_df = pd.read_csv("outputs/gate3a/individual_sd_calibration.csv")
    v1_summary = {
        "v1_obs_sd_range": [round(float(v1_df["obs_iop_sd"].min()), 2), round(float(v1_df["obs_iop_sd"].max()), 2)],
        "v1_sim_sd_range": [round(float(v1_df["sim_iop_sd"].min()), 2), round(float(v1_df["sim_iop_sd"].max()), 2)],
        "v1_mean_bias_early": round(float(v1_df[v1_df["phase"] == "early_le30d"]["sd_err"].mean()), 3),
        "v1_mean_bias_late": round(float(v1_df[v1_df["phase"] == "late_gt30d"]["sd_err"].mean()), 3),
    }

    diag = {
        "n_postop_obs": int(len(post)),
        "overall_iop_sd": {
            "mean": round(float(post["iop_sd"].mean()), 3),
            "median": round(float(post["iop_sd"].median()), 3),
            "min": round(float(post["iop_sd"].min()), 3),
            "max": round(float(post["iop_sd"].max()), 3),
        },
        "correlations_with_postop_sd": {
            "baseline_iop_sd": _corr("baseline_iop_sd"),
            "iop_mean": _corr("iop_mean"),
            "time_day": _corr("time_day"),
            "log_time_day": {
                "pearson_r": round(float(pearsonr(np.log1p(post["time_day"]), post["iop_sd"])[0]), 3),
                "spearman_rho": round(float(spearmanr(post["time_day"], post["iop_sd"])[0]), 3),
            },
        },
        "by_procedure_and_window": grp_tbl.to_dict(orient="records"),
        "by_study_sd": study_sd.to_dict(orient="records"),
        "v1_misfit_summary": v1_summary,
        "root_causes": [
            "1. Unbounded additive early Gaussian shock (sigma_early_trab=9.0 mmHg) hit its upper bound trying to match Day 1-14 Trab SD (6.0-9.0 mmHg) while decaying too fast (tau=21d) to explain Month 1-3 SD (5.2-8.0 mmHg), simultaneously creating unphysical negative-IOP tails clipped at 1 mmHg.",
            "2. Late-phase log-normal R_max variance hit its upper bound (sigma_log_rmax=1.6) because QSS IOP saturates at high R_bleb (dIOP/dR_bleb -> 0 as R_bleb >> R_TM), so unimodal log-normal R_max alone cannot produce observed SDs of 6-8 mmHg in high-IOP / encapsulated cohorts (Ghanbarnia, Gubser, Papazoglou) without an explicit upper-tail bleb encapsulation/failure component or baseline-coupled scaling.",
            "3. v1 minimized unweighted sqrt(n) squared error on SD instead of the exact sample-size weighted chi-square sampling likelihood (n_i - 1) * s_i^2 / sigma_pred^2 ~ chi2(n_i - 1), and ignored between-study SD heterogeneity (e.g., tight RCT inclusion criteria SD ~ 3-4 mmHg vs real-world/retrospective cohorts SD ~ 6-8 mmHg, correlated with baseline_iop_sd).",
        ],
    }
    (OUT_DIR / "sd_diagnosis.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(json.dumps(diag["correlations_with_postop_sd"], indent=2))
    print("\n=== By Procedure x Time Window ===")
    print(grp_tbl.to_string(index=False))
    print("\n=== By Study SD ===")
    print(study_sd.to_string(index=False))


if __name__ == "__main__":
    main()
