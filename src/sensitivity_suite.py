"""Gate 2B Pre-Registered 5-Axis Sensitivity Suite (Task 5).

Runs 10 sensitivity variants of the primary model (M1c_CeilingOnly) across:
1. Physiological anchors: P_sub in {1.0, 3.0} mmHg; beta_med in {0.10, 0.18}
2. Post-op missing meds: proc_mean fallback for all-missing arms, unadjusted_postop, complete_meds_arms_only
3. Pure OAG cohort: exclude MAHESHWARI_2024_37968512 (includes_pacg)
4. Pure standalone surgery: exclude GHANBARNIA_2026_41638527 (partial_phaco_and_mixed_mmc)
5. High-quality Prospective/RCT subset: RCT + Prospective designs only

Saves structured summary to outputs/gate2b/sensitivity_suite_results.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from src.fit_real_models import model_m1c, run_mcmc_with_convergence_gate
from src.prepare_gate2b_inputs import prepare_gate2b_data

OUT_DIR = Path("outputs/gate2b")
TRACKED_PARAMS = [
    "gamma_r_mmc",
    "eta_r_inj",
    "r_bleb_0",
    "delta_r_ref",
    "r_flap_trab",
    "delta_r_PreserFlo",
    "delta_r_XEN45",
    "sigma_res",
]


def main() -> None:
    comp = json.loads((OUT_DIR / "model_comparison_summary.json").read_text(encoding="utf-8"))
    primary_diag = comp["models"]["M1c_CeilingOnly"]

    scenarios: List[Dict[str, Any]] = [
        {
            "id": "primary_baseline",
            "axis": "Reference",
            "label": "Primary (P_sub=2, beta=0.14, zero-anchor)",
            "reuse_primary": True,
        },
        {
            "id": "psub_1",
            "axis": "Axis 1: Physiology",
            "label": "P_sub = 1.0 mmHg",
            "kwargs": {"p_sub": 1.0},
        },
        {
            "id": "psub_3",
            "axis": "Axis 1: Physiology",
            "label": "P_sub = 3.0 mmHg",
            "kwargs": {"p_sub": 3.0},
        },
        {
            "id": "beta_010",
            "axis": "Axis 1: Physiology",
            "label": "beta_med = 0.10",
            "kwargs": {"beta_med": 0.10},
        },
        {
            "id": "beta_018",
            "axis": "Axis 1: Physiology",
            "label": "beta_med = 0.18",
            "kwargs": {"beta_med": 0.18},
        },
        {
            "id": "meds_proc_mean_alt",
            "axis": "Axis 2: Meds Imputation",
            "label": "Katakami all-missing -> proc_mean",
            "kwargs": {"all_missing_postop_strategy": "proc_mean"},
        },
        {
            "id": "meds_unadjusted",
            "axis": "Axis 2: Meds Imputation",
            "label": "Unadjusted post-op (beta_post=0)",
            "kwargs": {"meds_mode": "unadjusted_postop"},
        },
        {
            "id": "meds_complete_only",
            "axis": "Axis 2: Meds Imputation",
            "label": "Complete post-op meds arms only (10 arms)",
            "kwargs": {"meds_mode": "complete_meds_arms_only"},
        },
        {
            "id": "pure_oag_no_maheshwari",
            "axis": "Axis 3: Pure OAG",
            "label": "Exclude Maheshwari 2024 (PACG)",
            "kwargs": {"exclude_studies": ["MAHESHWARI_2024_37968512"]},
        },
        {
            "id": "pure_standalone_no_ghanbarnia",
            "axis": "Axis 4: Standalone Only",
            "label": "Exclude Ghanbarnia 2026 (25% Phaco)",
            "kwargs": {"exclude_studies": ["GHANBARNIA_2026_41638527"]},
        },
        {
            "id": "rct_prospective_only",
            "axis": "Axis 5: RCT + Prospective",
            "label": "RCT & Prospective studies only (4 studies)",
            "kwargs": {"include_designs": ["RCT", "Prospective"]},
        },
    ]

    results: List[Dict[str, Any]] = []
    for i, sc in enumerate(scenarios):
        if sc.get("reuse_primary"):
            rec = {
                "id": sc["id"],
                "axis": sc["axis"],
                "label": sc["label"],
                "n_studies": 9,
                "n_arms": 17,
                "n_obs": 100,
                "divergences": primary_diag["divergences"],
                "max_rhat": primary_diag["max_rhat"],
                "min_ess_bulk": primary_diag["min_ess_bulk"],
                "in_sample_rmse_mmhg": primary_diag["in_sample_rmse_mmhg"],
                "params": {k: primary_diag["posterior_summary"].get(k) for k in TRACKED_PARAMS},
            }
            results.append(rec)
            continue

        data = prepare_gate2b_data(**sc["kwargs"])
        _, diag = run_mcmc_with_convergence_gate(
            model_m1c,
            data,
            num_warmup=1200,
            num_samples=1200,
            num_chains=4,
            seed=5000 + i * 29,
            accept_schedule=(0.96, 0.99),
        )
        rec = {
            "id": sc["id"],
            "axis": sc["axis"],
            "label": sc["label"],
            "n_studies": data["n_studies"],
            "n_arms": data["n_arms"],
            "n_obs": data["n_obs"],
            "divergences": diag["divergences"],
            "max_rhat": diag["max_rhat"],
            "min_ess_bulk": diag["min_ess_bulk"],
            "in_sample_rmse_mmhg": diag["in_sample_rmse_mmhg"],
            "params": {k: diag["posterior_summary"].get(k) for k in TRACKED_PARAMS},
        }
        results.append(rec)
        g_m = rec["params"]["gamma_r_mmc"]["mean"]
        g_lo = rec["params"]["gamma_r_mmc"]["hdi_5%"]
        g_hi = rec["params"]["gamma_r_mmc"]["hdi_95%"]
        print(
            f"[{i}/{len(scenarios)-1}] {sc['label']}: n_obs={data['n_obs']}, "
            f"div={diag['divergences']}, rhat={diag['max_rhat']}, "
            f"gamma_r_mmc={g_m:.2f} [{g_lo:.2f}, {g_hi:.2f}], RMSE={diag['in_sample_rmse_mmhg']}"
        )

    out_path = OUT_DIR / "sensitivity_suite_results.json"
    out_path.write_text(json.dumps({"scenarios": results}, indent=2), encoding="utf-8")
    print(f"Saved {len(results)} scenarios -> {out_path}")


if __name__ == "__main__":
    main()
