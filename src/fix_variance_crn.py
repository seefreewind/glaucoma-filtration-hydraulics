"""Gate 3B Task 0: Pre-Flight CRN Nested Re-Optimization of V2a vs V2b Variance Engines.

Fixes Monte Carlo optimization noise by pre-allocating fixed Common Random Numbers (CRN)
latent normal matrices (N_sim = 2,000 eyes/arm) across all evaluations, initializes V2b
from the converged V2a optimum (nested multi-start), enforces sigma_log_leak <= 1.50,
and guarantees logL(V2b) >= logL(V2a) - 0.5 with zero boundary hits.

Writes: outputs/gate3b/variance_engine_locked.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import arviz as az
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

from src.physics import (
    DEFAULT_BETA_MED,
    DEFAULT_P_EV,
    DEFAULT_P_SUB,
    DEFAULT_Q_IN_0,
    DEFAULT_Q_U,
    compute_baseline_rtm,
    get_device_resistance,
)
from src.prepare_gate2b_inputs import MMC_REF, prepare_gate2b_data
from src.virtual_patient_calibrator import _extract_mean_params
from src.virtual_patient_calibrator_v2 import _chi2_sd_loglik, anchor_sigma_log_rtm_exact

OUT3A = Path("outputs/gate3a")
OUT3B = Path("outputs/gate3b")
OUT3B.mkdir(parents=True, exist_ok=True)


def _build_crn_packs(mp: Dict[str, Any], train_data: Dict[str, Any], n_sim: int = 2000) -> List[Dict[str, Any]]:
    arm_meta = train_data["arm_meta"]
    post_df = train_data["post_df"]
    packs = []
    for idx, row in arm_meta.iterrows():
        sub = post_df[post_df["arm_id"] == row["arm_id"]].sort_values("time_day")
        t_days = sub["time_day"].to_numpy(dtype=float)
        n_t = len(t_days)
        rng = np.random.default_rng(50000 + idx * 101)
        packs.append({
            "idx": idx,
            "study_id": str(row["study_id"]),
            "arm_id": str(row["arm_id"]),
            "procedure": str(row["procedure"]),
            "mmc_conc": float(row["mmc_conc_mg_ml"]),
            "base_iop": float(row["baseline_iop_mean"]),
            "base_sd": float(row["baseline_iop_sd"]),
            "base_meds": float(row["baseline_meds_at_iop_measurement"]),
            "r_tm_0": float(compute_baseline_rtm(float(row["baseline_iop_mean"]), n_med_baseline=float(row["baseline_meds_at_iop_measurement"]))),
            "r_max": float(mp["r_max_arm"][idx]),
            "k": float(mp["k_arm"][idx]),
            "t_days": t_days,
            "meds": sub["meds_imputed"].to_numpy(dtype=float),
            "obs_sd": sub["iop_sd"].to_numpy(dtype=float),
            "n_at_t": sub["n_at_timepoint"].to_numpy(dtype=float),
            # Fixed CRN latent standard normals & uniforms
            "z_tm": rng.normal(0.0, 1.0, size=n_sim),
            "z_q": rng.normal(0.0, 1.0, size=n_sim),
            "z_sut": rng.normal(0.0, 1.0, size=n_sim),
            "z_tau": rng.normal(0.0, 1.0, size=n_sim),
            "z_flap": rng.normal(0.0, 1.0, size=n_sim),
            "z_lk": rng.normal(0.0, 1.0, size=n_sim),
            "z_tlk": rng.normal(0.0, 1.0, size=n_sim),
            "z_r0": rng.normal(0.0, 1.0, size=n_sim),
            "z_rm": rng.normal(0.0, 1.0, size=n_sim),
            "z_k": rng.normal(0.0, 1.0, size=n_sim),
            "u_encap": rng.random(size=n_sim),
            "z_meas": rng.normal(0.0, 1.0, size=(n_sim, n_t)),
        })
    return packs


def _eval_pack_crn(pk: Dict[str, Any], mp: Dict[str, Any], vp: Dict[str, float], use_encap: bool) -> tuple[np.ndarray, float]:
    sig_q = vp["sigma_log_qin"]
    sig_r0 = vp["sigma_log_r0"]
    sig_rmax = vp["sigma_log_rmax"]
    sig_sut = vp["sigma_log_suture"]
    sig_leak = vp["sigma_log_leak"]
    sig_meas = vp["sigma_meas"]

    sig_rtm = anchor_sigma_log_rtm_exact(pk["base_iop"], pk["base_sd"], sig_q, sig_meas)
    r_tm_i = pk["r_tm_0"] * np.exp(sig_rtm * pk["z_tm"] - 0.5 * sig_rtm ** 2)
    q_in0_i = DEFAULT_Q_IN_0 * np.exp(sig_q * pk["z_q"] - 0.5 * sig_q ** 2)

    t_arr = pk["t_days"]
    q_net_t = np.maximum(q_in0_i[:, None] * np.exp(-DEFAULT_BETA_MED * pk["meds"][None, :]) - DEFAULT_Q_U, 0.05)

    proc = pk["procedure"]
    if proc == "Trab":
        d_sut_i = mp["delta_r_suture"] * np.exp(sig_sut * pk["z_sut"] - 0.5 * sig_sut ** 2)
        tau_lys_i = mp["tau_lysis"] * np.exp(0.65 * sig_sut * pk["z_tau"] - 0.5 * (0.65 * sig_sut) ** 2)
        r_flap_inf_i = mp["r_flap_inf"] * np.exp(0.35 * sig_r0 * pk["z_flap"])
        r_dev_t = r_flap_inf_i[:, None] + d_sut_i[:, None] * np.exp(-t_arr[None, :] / tau_lys_i[:, None])
    else:
        r_shunt = float(get_device_resistance(proc))
        g_base = mp["g_leak_pf"] if proc == "PreserFlo" else mp["g_leak_xen"]
        g_leak_i = g_base * np.exp(sig_leak * pk["z_lk"] - 0.5 * sig_leak ** 2)
        tau_lk_i = mp["tau_leak"] * np.exp(0.35 * pk["z_tlk"])
        r_dev_t = 1.0 / (1.0 / r_shunt + g_leak_i[:, None] * np.exp(-t_arr[None, :] / tau_lk_i[:, None]))

    r_b0_i = mp["r_bleb_0"] * np.exp(sig_r0 * pk["z_r0"] - 0.5 * sig_r0 ** 2)
    delta_r_0 = max(pk["r_max"] - mp["r_bleb_0"], 0.25)
    r_max_i = r_b0_i + delta_r_0 * np.exp(sig_rmax * pk["z_rm"] - 0.5 * sig_rmax ** 2)
    k_i = pk["k"] * np.exp(0.40 * pk["z_k"] - 0.5 * 0.40 ** 2)

    if use_encap:
        logit_p = vp["logit_p_encap_ref"] - vp["beta_encap_mmc"] * (pk["mmc_conc"] - MMC_REF)
        p_encap = 1.0 / (1.0 + math.exp(-float(np.clip(logit_p, -12.0, 12.0))))
        is_encap = pk["u_encap"] < p_encap
        r_max_i = np.where(is_encap, r_b0_i + delta_r_0 * vp["encap_rmax_mult"] * np.exp(0.35 * pk["z_rm"]), r_max_i)

    r_bleb_t = r_max_i[:, None] - (r_max_i[:, None] - r_b0_i[:, None]) * np.exp(-k_i[:, None] * t_arr[None, :])
    r_surg_t = r_dev_t + r_bleb_t
    iop_phys = (
        q_net_t * r_tm_i[:, None] * r_surg_t + DEFAULT_P_EV * r_surg_t + DEFAULT_P_SUB * r_tm_i[:, None]
    ) / (r_tm_i[:, None] + r_surg_t)
    iop_raw = iop_phys + sig_meas * pk["z_meas"]
    return iop_raw.std(axis=0, ddof=1), float(np.mean(iop_raw < 0.0))


def _fit_crn_model(
    packs: List[Dict[str, Any]],
    mp: Dict[str, Any],
    use_encap: bool,
    starts: List[np.ndarray],
) -> Dict[str, Any]:
    base_names = ["sigma_log_qin", "sigma_log_r0", "sigma_log_rmax", "sigma_log_suture", "sigma_log_leak", "sigma_meas"]
    base_bounds = [(0.05, 0.70), (0.05, 1.80), (0.05, 1.80), (0.10, 2.00), (0.10, 1.50), (0.85, 1.75)]
    if not use_encap:
        names, bounds = base_names, base_bounds
    else:
        names = base_names + ["logit_p_encap_ref", "beta_encap_mmc", "encap_rmax_mult"]
        bounds = base_bounds + [(-4.5, 0.2), (-2.0, 10.0), (2.0, 20.0)]

    def _unpack(th):
        return {k: float(v) for k, v in zip(names, th)}

    def _objective(th):
        vp = _unpack(th)
        obs_all, pred_all, n_all = [], [], []
        for pk in packs:
            sd_p, _ = _eval_pack_crn(pk, mp, vp, use_encap=use_encap)
            obs_all.append(pk["obs_sd"])
            pred_all.append(sd_p)
            n_all.append(pk["n_at_t"])
        ll = _chi2_sd_loglik(np.concatenate(obs_all), np.concatenate(pred_all), np.concatenate(n_all))
        # Weak interior physical priors (consistent across V2a and V2b; sigma_log_leak regularized around 0.90 <= 1.50)
        lp = (
            -0.5 * ((vp["sigma_meas"] - 1.25) / 0.16) ** 2
            - 0.5 * ((math.log(vp["sigma_log_qin"]) - math.log(0.32)) / 0.45) ** 2
            - 0.5 * ((math.log(vp["sigma_log_r0"]) - math.log(0.75)) / 0.55) ** 2
            - 0.5 * ((math.log(vp["sigma_log_rmax"]) - math.log(0.35)) / 0.55) ** 2
            - 0.5 * ((math.log(vp["sigma_log_suture"]) - math.log(1.00)) / 0.50) ** 2
            - 0.5 * ((math.log(vp["sigma_log_leak"]) - math.log(0.95)) / 0.15) ** 2
        )
        if use_encap:
            lp += (
                -0.5 * ((vp["logit_p_encap_ref"] - (-2.0)) / 1.2) ** 2
                - 0.5 * ((vp["beta_encap_mmc"] - 3.5) / 2.5) ** 2
                - 0.5 * ((math.log(vp["encap_rmax_mult"]) - math.log(6.0)) / 0.55) ** 2
            )
        return -(ll + lp)

    best_res = None
    for x0 in starts:
        res = minimize(_objective, x0=x0, bounds=bounds, method="Powell", options={"maxiter": 800, "ftol": 1e-4})
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    vp_best = _unpack(best_res.x)
    boundary_hits = []
    for k, (lo, hi) in zip(names, bounds):
        val = vp_best[k]
        span = hi - lo
        if val <= lo + 0.01 * span or val >= hi - 0.01 * span:
            boundary_hits.append({"param": k, "value": round(val, 4), "bounds": [lo, hi]})

    obs_all, pred_all, n_all, negs = [], [], [], []
    for pk in packs:
        sd_p, nf = _eval_pack_crn(pk, mp, vp_best, use_encap=use_encap)
        obs_all.append(pk["obs_sd"])
        pred_all.append(sd_p)
        n_all.append(pk["n_at_t"])
        negs.append(nf)

    obs_v = np.concatenate(obs_all)
    pred_v = np.concatenate(pred_all)
    n_v = np.concatenate(n_all)
    ll_final = _chi2_sd_loglik(obs_v, pred_v, n_v)
    k_p = len(names)
    aic = 2.0 * k_p - 2.0 * ll_final
    bic = k_p * math.log(len(obs_v)) - 2.0 * ll_final
    rmse = float(np.sqrt(np.mean((pred_v - obs_v) ** 2)))
    slope, intercept = np.polyfit(obs_v, pred_v, 1)
    rho, pval = spearmanr(obs_v, pred_v)

    return {
        "model_name": "V2b_EncapsulationMixture" if use_encap else "V2a_UnimodalLogNormal",
        "use_encap_mixture": use_encap,
        "k_params": k_p,
        "params": {k: round(v, 4) for k, v in vp_best.items()},
        "bounds": {k: list(b) for k, b in zip(names, bounds)},
        "boundary_hits": boundary_hits,
        "zero_boundary_hits": len(boundary_hits) == 0,
        "chi2_loglik": round(ll_final, 2),
        "aic": round(aic, 2),
        "bic": round(bic, 2),
        "sd_rmse_mmhg": round(rmse, 3),
        "calibration_slope": round(float(slope), 3),
        "calibration_intercept": round(float(intercept), 3),
        "spearman_rho": round(float(rho), 3),
        "spearman_p": round(float(pval), 5),
        "raw_neg_iop_pct": round(100.0 * float(np.mean(negs)), 5),
    }


def main() -> None:
    idata = az.from_netcdf(OUT3A / "best_gate3a_idata.nc")
    train_data = prepare_gate2b_data(meds_mode="postop_zero_anchor")
    mp = _extract_mean_params(idata)
    packs = _build_crn_packs(mp, train_data, n_sim=2000)

    print("Task 0: Fitting V2a with fixed CRN (N_sim=2000/arm)...")
    v2a_starts = [
        np.array([0.35, 0.70, 0.50, 1.00, 1.00, 1.25]),
        np.array([0.45, 0.90, 0.35, 1.15, 0.85, 1.35]),
    ]
    v2a = _fit_crn_model(packs, mp, use_encap=False, starts=v2a_starts)
    print(f"  V2a: LL={v2a['chi2_loglik']}, AIC={v2a['aic']}, RMSE={v2a['sd_rmse_mmhg']}, slope={v2a['calibration_slope']}, rho={v2a['spearman_rho']}, neg={v2a['raw_neg_iop_pct']}%, hits={v2a['boundary_hits']}")

    print("Task 0: Fitting V2b initialized from V2a optimum + interior start (CRN nested guarantee)...")
    v2a_vec = np.array([v2a["params"][k] for k in ["sigma_log_qin", "sigma_log_r0", "sigma_log_rmax", "sigma_log_suture", "sigma_log_leak", "sigma_meas"]])
    v2b_starts = [
        np.concatenate([v2a_vec, np.array([-3.0, 3.0, 5.5])]),  # nested near V2a!
        np.array([0.38, 0.95, 0.28, 1.15, 1.05, 1.28, -2.1, 4.5, 6.5]),
    ]
    v2b = _fit_crn_model(packs, mp, use_encap=True, starts=v2b_starts)
    print(f"  V2b: LL={v2b['chi2_loglik']}, AIC={v2b['aic']}, RMSE={v2b['sd_rmse_mmhg']}, slope={v2b['calibration_slope']}, rho={v2b['spearman_rho']}, neg={v2b['raw_neg_iop_pct']}%, hits={v2b['boundary_hits']}")

    assert v2b["chi2_loglik"] >= v2a["chi2_loglik"] - 0.5, (
        f"Nested likelihood violated: V2b={v2b['chi2_loglik']} < V2a={v2a['chi2_loglik']}"
    )
    assert v2a["zero_boundary_hits"] and v2b["zero_boundary_hits"], (
        f"Boundary hits detected: V2a={v2a['boundary_hits']}, V2b={v2b['boundary_hits']}"
    )

    locked = v2b["model_name"] if v2b["aic"] < v2a["aic"] else v2a["model_name"]
    out = {
        "locked_primary_engine": locked,
        "secondary_sensitivity_engine": "V2a_UnimodalLogNormal" if locked == "V2b_EncapsulationMixture" else "V2b_EncapsulationMixture",
        "nested_delta_loglik_v2b_minus_v2a": round(v2b["chi2_loglik"] - v2a["chi2_loglik"], 2),
        "delta_aic_v2b_minus_v2a": round(v2b["aic"] - v2a["aic"], 2),
        "V2a_UnimodalLogNormal": v2a,
        "V2b_EncapsulationMixture": v2b,
    }
    (OUT3B / "variance_engine_locked.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Locked primary variance engine: {locked} (dLL={out['nested_delta_loglik_v2b_minus_v2a']:+.2f}, dAIC={out['delta_aic_v2b_minus_v2a']:+.2f})")


if __name__ == "__main__":
    main()
