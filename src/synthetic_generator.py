"""Synthetic multi-arm longitudinal dataset generator for Gate 1 verification.

STRICT GUARDRAIL:
- All generated arms are explicitly named `synthetic_*`.
- No real author names, journals, DOIs, or clinical trial names are used.
- Known ground truth parameters are persisted alongside the CSV data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.fibrosis_models import compute_k_fib, simulate_m1_trajectory, simulate_m2_trajectory
from src.physics import (
    DEFAULT_BETA_MED,
    DEFAULT_P_EV,
    DEFAULT_P_SUB,
    DEFAULT_Q_IN_0,
    DEFAULT_Q_U,
    compute_baseline_rtm,
    get_device_resistance,
)

FOLLOWUP_DAYS = np.array([0.0, 1.0, 7.0, 30.0, 90.0, 180.0, 365.0, 730.0], dtype=float)

GROUND_TRUTH_M1: Dict[str, Any] = {
    "model": "M1",
    "physiological_fixed": {
        "q_in_0": DEFAULT_Q_IN_0,
        "q_u": DEFAULT_Q_U,
        "p_ev": DEFAULT_P_EV,
        "p_sub": DEFAULT_P_SUB,
        "beta_med": DEFAULT_BETA_MED,
        "r_shunt_XEN45": get_device_resistance("XEN45"),
        "r_shunt_PreserFlo": get_device_resistance("PreserFlo"),
    },
    "structural_params": {
        "r_bleb_0": 1.20,          # mmHg / (uL/min)
        "r_max": 11.50,            # mmHg / (uL/min)
        "r_flap_trab": 1.10,       # mmHg / (uL/min), effective trabeculectomy scleral flap resistance
        "k_fib_ref": 0.015,        # day^-1, baseline rate at MMC = 0.2 mg/mL, PreserFlo
        "mmc_ref_mg_ml": 0.20,     # reference MMC concentration for centered parameterization
        "gamma_mmc": 2.20,         # (mg/mL)^-1, MMC inhibition slope on log(k_fib)
        "k_fib_0": 0.015 * float(np.exp(2.20 * 0.20)),  # uncentered rate at MMC = 0
        "delta_XEN45": 0.45,       # log-rate offset for XEN45 vs PreserFlo
        "delta_Trab": -0.35,       # log-rate offset for Trab vs PreserFlo
        "tau_arm": 0.22,           # between-arm SD on log(k_fib)
        "sigma_res": 0.20,         # visit-level residual SD (mmHg) beyond sampling SE
    },
}

GROUND_TRUTH_M2_EXTRA: Dict[str, float] = {
    "alpha_q": 2.20,
    "q_50": 1.00,
    "hill_n": 2.00,
}

# 12 synthetic study arms: 3 XEN45, 3 PreserFlo (0.2 MMC), 3 PreserFlo (0.4 MMC), 3 Trabeculectomy
SYNTHETIC_ARM_DESIGN: List[Dict[str, Any]] = [
    {"study_id": "synthetic_study_01", "arm_id": "synthetic_arm_01", "procedure": "XEN45", "mmc_conc_mg_ml": 0.20, "n_base": 65, "iop_base": 21.8, "meds_base": 2.7},
    {"study_id": "synthetic_study_02", "arm_id": "synthetic_arm_02", "procedure": "XEN45", "mmc_conc_mg_ml": 0.20, "n_base": 110, "iop_base": 23.4, "meds_base": 3.0},
    {"study_id": "synthetic_study_03", "arm_id": "synthetic_arm_03", "procedure": "XEN45", "mmc_conc_mg_ml": 0.40, "n_base": 80, "iop_base": 22.5, "meds_base": 2.6},
    {"study_id": "synthetic_study_04", "arm_id": "synthetic_arm_04", "procedure": "PreserFlo", "mmc_conc_mg_ml": 0.20, "n_base": 95, "iop_base": 21.5, "meds_base": 2.9},
    {"study_id": "synthetic_study_05", "arm_id": "synthetic_arm_05", "procedure": "PreserFlo", "mmc_conc_mg_ml": 0.20, "n_base": 135, "iop_base": 23.0, "meds_base": 3.1},
    {"study_id": "synthetic_study_06", "arm_id": "synthetic_arm_06", "procedure": "PreserFlo", "mmc_conc_mg_ml": 0.20, "n_base": 55, "iop_base": 22.1, "meds_base": 2.5},
    {"study_id": "synthetic_study_07", "arm_id": "synthetic_arm_07", "procedure": "PreserFlo", "mmc_conc_mg_ml": 0.40, "n_base": 120, "iop_base": 22.8, "meds_base": 2.8},
    {"study_id": "synthetic_study_08", "arm_id": "synthetic_arm_08", "procedure": "PreserFlo", "mmc_conc_mg_ml": 0.40, "n_base": 75, "iop_base": 24.2, "meds_base": 3.2},
    {"study_id": "synthetic_study_09", "arm_id": "synthetic_arm_09", "procedure": "PreserFlo", "mmc_conc_mg_ml": 0.40, "n_base": 145, "iop_base": 21.9, "meds_base": 2.6},
    {"study_id": "synthetic_study_10", "arm_id": "synthetic_arm_10", "procedure": "Trab", "mmc_conc_mg_ml": 0.20, "n_base": 100, "iop_base": 22.6, "meds_base": 3.0},
    {"study_id": "synthetic_study_11", "arm_id": "synthetic_arm_11", "procedure": "Trab", "mmc_conc_mg_ml": 0.40, "n_base": 130, "iop_base": 23.8, "meds_base": 3.1},
    {"study_id": "synthetic_study_12", "arm_id": "synthetic_arm_12", "procedure": "Trab", "mmc_conc_mg_ml": 0.20, "n_base": 48, "iop_base": 21.4, "meds_base": 2.4},
]


def _simulate_medication_schedule(t_days: np.ndarray, meds_base: float, procedure: str, rng: np.random.Generator) -> np.ndarray:
    """Generate realistic postoperative medication restart trajectory N_med(t)."""
    # Baseline has meds_base; post-op drops to 0 then gradually increases as late IOP drifts upward
    base_curve = {
        "XEN45": np.array([0.0, 0.0, 0.0, 0.08, 0.25, 0.48, 0.72, 0.95]),
        "PreserFlo": np.array([0.0, 0.0, 0.0, 0.04, 0.15, 0.30, 0.50, 0.70]),
        "Trab": np.array([0.0, 0.0, 0.0, 0.02, 0.10, 0.22, 0.38, 0.55]),
    }[procedure]
    scale = rng.uniform(0.85, 1.15)
    meds = base_curve * scale
    meds[0] = meds_base
    return np.round(meds, 3)


def generate_synthetic_dataset(
    model: str = "M1",
    seed: int = 20260401,
    output_dir: Path | str = "data/synthetic",
) -> Dict[str, Any]:
    """Generate 12-arm longitudinal synthetic dataset with known ground truth."""
    if model not in {"M1", "M2"}:
        raise ValueError(f"Unsupported model '{model}'. Expected 'M1' or 'M2'.")

    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sp = GROUND_TRUTH_M1["structural_params"]
    proc_offsets = {
        "PreserFlo": 0.0,
        "XEN45": sp["delta_XEN45"],
        "Trab": sp["delta_Trab"],
    }

    # Draw arm-level random effects (centered so sample mean is close to 0 for clean audit)
    raw_u = rng.normal(0.0, sp["tau_arm"], size=len(SYNTHETIC_ARM_DESIGN))
    arm_random_effects = raw_u - np.mean(raw_u)

    rows: List[Dict[str, Any]] = []
    arm_truths: List[Dict[str, Any]] = []

    for idx, arm in enumerate(SYNTHETIC_ARM_DESIGN):
        proc = arm["procedure"]
        mmc = float(arm["mmc_conc_mg_ml"])
        n_base = int(arm["n_base"])
        iop_base_true = float(arm["iop_base"])
        meds_base = float(arm["meds_base"])
        u_arm = float(arm_random_effects[idx])

        r_dev = get_device_resistance(proc, r_flap=sp["r_flap_trab"] if proc == "Trab" else None)
        r_tm = float(compute_baseline_rtm(iop_base_true, n_med_baseline=meds_base))

        k_fib_arm = float(
            compute_k_fib(
                k_fib_0=sp["k_fib_ref"],
                mmc_conc_mg_ml=mmc - sp["mmc_ref_mg_ml"],
                gamma_mmc=sp["gamma_mmc"],
                proc_log_effect=proc_offsets[proc],
                arm_random_effect=u_arm,
            )
        )

        meds_traj = _simulate_medication_schedule(FOLLOWUP_DAYS, meds_base=meds_base, procedure=proc, rng=rng)
        post_days = FOLLOWUP_DAYS[1:]
        post_meds = meds_traj[1:]

        if model == "M1":
            sim_post = simulate_m1_trajectory(
                t_days=post_days,
                r_tm=r_tm,
                r_dev=r_dev,
                r_bleb_0=sp["r_bleb_0"],
                r_max=sp["r_max"],
                k_fib=k_fib_arm,
                n_med=post_meds,
            )
        else:
            # Start ODE at t=0 with post-op initial condition R_bleb(0) = r_bleb_0
            t_ode = np.concatenate([[0.0], post_days])
            meds_ode = np.concatenate([[0.0], post_meds])
            sim_full = simulate_m2_trajectory(
                t_days=t_ode,
                r_tm=r_tm,
                r_dev=r_dev,
                r_bleb_0=sp["r_bleb_0"],
                r_max=sp["r_max"],
                k_fib=k_fib_arm,
                alpha_q=GROUND_TRUTH_M2_EXTRA["alpha_q"],
                q_50=GROUND_TRUTH_M2_EXTRA["q_50"],
                hill_n=GROUND_TRUTH_M2_EXTRA["hill_n"],
                n_med=meds_ode,
            )
            sim_post = {k: v[1:] for k, v in sim_full.items()}

        iop_true_all = np.concatenate([[iop_base_true], sim_post["iop"]])
        r_bleb_true_all = np.concatenate([[np.inf], sim_post["r_bleb"]])
        q_bleb_true_all = np.concatenate([[0.0], sim_post["q_bleb"]])

        # Simulate realistic patient-level SD (3.2 - 4.8 mmHg) and mild attrition over 24 months
        attrition = np.array([1.00, 0.99, 0.98, 0.96, 0.93, 0.90, 0.86, 0.80])
        n_at_t = np.maximum(20, np.round(n_base * attrition).astype(int))
        iop_sd_all = rng.uniform(3.2, 4.6, size=len(FOLLOWUP_DAYS))
        iop_sd_all[0] = rng.uniform(4.0, 5.2)  # baseline SD typically slightly larger
        iop_se_all = iop_sd_all / np.sqrt(n_at_t)

        # Observed mean IOP = true mean + N(0, sqrt(SE^2 + sigma_res^2)) for post-op; baseline exact anchor
        noise_sd = np.sqrt(iop_se_all ** 2 + sp["sigma_res"] ** 2)
        obs_noise = rng.normal(0.0, noise_sd)
        obs_noise[0] = 0.0  # baseline mean anchors arm R_TM
        iop_obs_all = np.round(iop_true_all + obs_noise, 3)

        arm_truths.append(
            {
                "study_id": arm["study_id"],
                "arm_id": arm["arm_id"],
                "procedure": proc,
                "mmc_conc_mg_ml": mmc,
                "n_base": n_base,
                "r_tm_true": r_tm,
                "r_dev_true": r_dev,
                "u_arm_true": u_arm,
                "k_fib_true": k_fib_arm,
            }
        )

        for t_idx, day in enumerate(FOLLOWUP_DAYS):
            rows.append(
                {
                    "study_id": arm["study_id"],
                    "arm_id": arm["arm_id"],
                    "procedure": proc,
                    "sample_size_baseline": n_base,
                    "baseline_washout": "No",
                    "baseline_iop_mean": round(float(iop_obs_all[0]), 3),
                    "baseline_iop_sd": round(float(iop_sd_all[0]), 3),
                    "baseline_meds_mean": meds_base,
                    "mmc_conc_mg_ml": mmc,
                    "time_day": float(day),
                    "n_at_timepoint": int(n_at_t[t_idx]),
                    "iop_mean": float(iop_obs_all[t_idx]),
                    "iop_sd": round(float(iop_sd_all[t_idx]), 3),
                    "iop_se": round(float(iop_se_all[t_idx]), 4),
                    "meds_mean": float(meds_traj[t_idx]),
                    "iop_mean_true": round(float(iop_true_all[t_idx]), 4),
                    "r_bleb_true": float(r_bleb_true_all[t_idx]),
                    "q_bleb_true": round(float(q_bleb_true_all[t_idx]), 4),
                    "data_source": f"synthetic_{model.lower()}",
                }
            )

    df = pd.DataFrame(rows)
    csv_path = out_path / f"synthetic_{model.lower()}_12arms.csv"
    truth_path = out_path / f"synthetic_{model.lower()}_ground_truth.json"

    df.to_csv(csv_path, index=False)

    truth_payload = {
        "model": model,
        "seed": seed,
        "ground_truth_global": GROUND_TRUTH_M1,
        "ground_truth_m2_extra": GROUND_TRUTH_M2_EXTRA if model == "M2" else None,
        "arm_truths": arm_truths,
    }
    truth_path.write_text(json.dumps(truth_payload, indent=2), encoding="utf-8")

    return {"csv_path": str(csv_path), "truth_path": str(truth_path), "n_rows": len(df)}


if __name__ == "__main__":
    res_m1 = generate_synthetic_dataset(model="M1", seed=20260401)
    res_m2 = generate_synthetic_dataset(model="M2", seed=20260402)
    print("Generated synthetic datasets:")
    print("  M1:", res_m1)
    print("  M2:", res_m2)
