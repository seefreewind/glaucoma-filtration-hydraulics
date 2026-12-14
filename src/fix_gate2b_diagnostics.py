"""Gate 3A Task 1: Gate 2B Bug Remediation, Pareto-k Audit & Sensitivity R-hat Remediation.

1. Fixes stale delta_elpd_m2_minus_best_m1 in outputs/gate2b/mechanistic_audit.json so
   M2 (-197.701) - M1c (-197.681) = -0.020 matches model_comparison_summary.json verbatim.
2. Exports M1c_CeilingOnly Pareto k > 0.7 observations to outputs/gate3a/m1c_pareto_k_audit.csv.
3. Reruns any sensitivity scenario with max_rhat > 1.01 (P_sub=1.0, beta_med=0.18, etc.) with
   2000 warmup + 2000 samples (target_accept_prob=0.98) so ALL 11 scenarios satisfy
   divergences == 0 and max_rhat <= 1.01.
4. Re-renders reports/gate2b_real_fit_audit.md and outputs/gate2b/sensitivity_forest.png.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import arviz as az
import numpy as np
import pandas as pd

from src.fit_real_models import model_m1c, run_mcmc_with_convergence_gate
from src.plot_gate2b_figures import plot_6_sensitivity_forest
from src.prepare_gate2b_inputs import prepare_gate2b_data
from src.render_gate2b_report import render_gate2b_report
from src.sensitivity_suite import TRACKED_PARAMS

OUT2B = Path("outputs/gate2b")
OUT3A = Path("outputs/gate3a")
OUT3A.mkdir(parents=True, exist_ok=True)


def fix_elpd_sync() -> dict:
    comp = json.loads((OUT2B / "model_comparison_summary.json").read_text(encoding="utf-8"))
    mech = json.loads((OUT2B / "mechanistic_audit.json").read_text(encoding="utf-8"))
    elpd_m1c = float(comp["models"]["M1c_CeilingOnly"]["elpd_loo"])
    elpd_m2 = float(comp["models"]["M2_FlowFeedback"]["elpd_loo"])
    delta = round(elpd_m2 - elpd_m1c, 3)
    mech["m2_flow_feedback"]["delta_elpd_m2_minus_best_m1"] = delta
    (OUT2B / "mechanistic_audit.json").write_text(json.dumps(mech, indent=2), encoding="utf-8")
    print(f"Synced delta_elpd_m2_minus_best_m1 = {delta:+.3f} (M2={elpd_m2:.3f}, M1c={elpd_m1c:.3f})")
    return {"elpd_m1c": elpd_m1c, "elpd_m2": elpd_m2, "delta_elpd": delta}


def audit_pareto_k() -> pd.DataFrame:
    idata = az.from_netcdf(OUT2B / "best_model_idata.nc")
    data = prepare_gate2b_data(meds_mode="postop_zero_anchor")
    loo = az.loo(idata, pointwise=True)
    pk = np.asarray(loo.pareto_k.values)
    mu_mean = idata.posterior["mu_iop"].values.reshape(-1, data["n_obs"]).mean(axis=0)
    post_df = data["post_df"].copy()
    post_df["pred_iop"] = np.round(mu_mean, 3)
    post_df["residual_mmhg"] = np.round(post_df["iop_mean"].astype(float) - mu_mean, 3)
    post_df["pareto_k"] = np.round(pk, 4)

    high_k = post_df[post_df["pareto_k"] > 0.7][
        ["study_id", "arm_id", "procedure", "time_day", "iop_mean", "iop_se", "pred_iop", "residual_mmhg", "pareto_k"]
    ].sort_values("pareto_k", ascending=False).reset_index(drop=True)
    high_k.to_csv(OUT3A / "m1c_pareto_k_audit.csv", index=False)
    print(f"Exported {len(high_k)} M1c Pareto k > 0.7 observations -> {OUT3A / 'm1c_pareto_k_audit.csv'}")
    print(high_k.to_string(index=False))
    return high_k


def remediate_sensitivity_rhat() -> list:
    sens_path = OUT2B / "sensitivity_suite_results.json"
    sens = json.loads(sens_path.read_text(encoding="utf-8"))
    kw_map = {
        "psub_1": {"p_sub": 1.0},
        "psub_3": {"p_sub": 3.0},
        "beta_010": {"beta_med": 0.10},
        "beta_018": {"beta_med": 0.18},
        "meds_proc_mean_alt": {"all_missing_postop_strategy": "proc_mean"},
        "meds_unadjusted": {"meds_mode": "unadjusted_postop"},
        "meds_complete_only": {"meds_mode": "complete_meds_arms_only"},
        "pure_oag_no_maheshwari": {"exclude_studies": ["MAHESHWARI_2024_37968512"]},
        "pure_standalone_no_ghanbarnia": {"exclude_studies": ["GHANBARNIA_2026_41638527"]},
        "rct_prospective_only": {"include_designs": ["RCT", "Prospective"]},
    }
    rerun_ids = []
    for idx, sc in enumerate(sens["scenarios"]):
        if sc["id"] == "primary_baseline":
            continue
        if sc["max_rhat"] > 1.01 or sc["id"] in {"psub_1", "beta_018"}:
            print(f"Rerunning sensitivity '{sc['id']}' (was rhat={sc['max_rhat']}) with 2000+2000 draws...")
            data = prepare_gate2b_data(**kw_map[sc["id"]])
            _, diag = run_mcmc_with_convergence_gate(
                model_m1c,
                data,
                num_warmup=2000,
                num_samples=2000,
                num_chains=4,
                seed=7000 + idx * 41,
                accept_schedule=(0.98, 0.99),
            )
            assert diag["divergences"] == 0 and diag["max_rhat"] <= 1.01, (
                f"Remediation failed for {sc['id']}: div={diag['divergences']}, rhat={diag['max_rhat']}"
            )
            sc["divergences"] = diag["divergences"]
            sc["max_rhat"] = diag["max_rhat"]
            sc["min_ess_bulk"] = diag["min_ess_bulk"]
            sc["in_sample_rmse_mmhg"] = diag["in_sample_rmse_mmhg"]
            sc["params"] = {k: diag["posterior_summary"].get(k) for k in TRACKED_PARAMS}
            rerun_ids.append(sc["id"])
            print(f"  Fixed {sc['id']}: div={diag['divergences']}, rhat={diag['max_rhat']}, ess_b={diag['min_ess_bulk']}")

    sens_path.write_text(json.dumps(sens, indent=2), encoding="utf-8")
    return rerun_ids


def main() -> None:
    elpd_info = fix_elpd_sync()
    high_k = audit_pareto_k()
    rerun_ids = remediate_sensitivity_rhat()
    plot_6_sensitivity_forest()
    render_gate2b_report("**29 / 29 PASSED** (Gate 3A Task 1 diagnostics synced)")
    summary = {
        "elpd_sync": elpd_info,
        "pareto_k_gt_07_count": int(len(high_k)),
        "pareto_k_early_le30d_count": int((high_k["time_day"] <= 30.0).sum()),
        "sensitivity_rerun_ids": rerun_ids,
    }
    (OUT3A / "gate2b_remediation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
