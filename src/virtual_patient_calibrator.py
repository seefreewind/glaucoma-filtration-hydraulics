"""Gate 3A Task 3: Individual-Eye Hierarchical Variance Calibration & Zero-Leakage Tail-Event Engine.

Fixes all mean-trajectory parameters from the winning Gate 3A biophysical model
(outputs/gate3a/best_gate3a_idata.nc) and calibrates ONLY individual-eye random variance
parameters (sigma_log_rmax, sigma_early_trab, sigma_early_migs, sigma_meas) against the
100 observed postoperative iop_sd values of the 17 training arms.

Strictly zero-leakage: early hypotony rates, surgical success rates, BERKACHE_2026, and
PANARELLI_2026 NEVER enter calibration; they are evaluated strictly out-of-sample on
N_sim = 2,000 simulated virtual eyes per arm.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

OUT3A = Path("outputs/gate3a")
OUT3A.mkdir(parents=True, exist_ok=True)


def _extract_mean_params(idata: az.InferenceData) -> Dict[str, Any]:
    post = idata.posterior

    def _m(name: str, default: float = 0.0):
        if name not in post:
            return default
        vals = post[name].values
        return np.mean(vals, axis=(0, 1))

    return {
        "r_bleb_0": float(_m("r_bleb_0")),
        "log_delta_r_ref": float(_m("log_delta_r_ref")),
        "log_k_ref": float(_m("log_k_ref")),
        "r_flap_inf": float(_m("r_flap_inf")) if "r_flap_inf" in post else float(_m("r_flap_trab")),
        "delta_r_suture": float(_m("delta_r_suture", 0.0)),
        "tau_lysis": float(_m("tau_lysis", 10.0)),
        "g_leak_pf": float(_m("g_leak_pf", 0.0)),
        "g_leak_xen": float(_m("g_leak_xen", 0.0)),
        "tau_leak": float(_m("tau_leak", 14.0)),
        "gamma_r_mmc": float(_m("gamma_r_mmc", 0.0)),
        "eta_r_inj": float(_m("eta_r_inj", 0.0)),
        "delta_r_PreserFlo": float(_m("delta_r_PreserFlo", 0.0)),
        "delta_r_XEN45": float(_m("delta_r_XEN45", 0.0)),
        "delta_r_XEN63": float(_m("delta_r_XEN63", 0.0)),
        "r_max_arm": np.asarray(_m("r_max_arm"), dtype=float),
        "k_arm": np.asarray(_m("k_arm"), dtype=float),
    }


def effective_r_dev_scalar(proc: str, t_day: float | np.ndarray, mp: Dict[str, Any]) -> np.ndarray:
    t = np.asarray(t_day, dtype=float)
    if proc == "Trab":
        return mp["r_flap_inf"] + mp["delta_r_suture"] * np.exp(-t / mp["tau_lysis"])
    r_shunt = float(get_device_resistance(proc))
    g_l = mp["g_leak_pf"] if proc == "PreserFlo" else mp["g_leak_xen"]
    return 1.0 / (1.0 / r_shunt + g_l * np.exp(-t / mp["tau_leak"]))


def anchor_sigma_log_rtm(base_iop_mean: float, base_iop_sd: float, p_ev: float = DEFAULT_P_EV) -> float:
    """Analytically anchor individual-eye baseline log(R_TM) SD from observed baseline IOP SD."""
    excess = max(base_iop_mean - p_ev, 3.0)
    cv2 = (max(base_iop_sd, 1.0) / excess) ** 2
    sig = float(np.sqrt(np.log(1.0 + cv2)))
    return float(np.clip(sig, 0.08, 0.70))


def simulate_virtual_arm(
    proc: str,
    base_iop_mean: float,
    base_iop_sd: float,
    base_meds_at_iop: float,
    r_max_mean: float,
    k_mean: float,
    t_days: np.ndarray,
    meds_at_t: np.ndarray,
    mp: Dict[str, Any],
    var_params: Dict[str, float],
    n_sim: int = 2000,
    seed: int = 12345,
) -> Dict[str, np.ndarray]:
    """Simulate N_sim individual virtual eyes longitudinally for a single arm."""
    rng = np.random.default_rng(seed)
    t_arr = np.asarray(t_days, dtype=float)
    meds_arr = np.asarray(meds_at_t, dtype=float)

    r_tm_0 = float(compute_baseline_rtm(base_iop_mean, n_med_baseline=base_meds_at_iop))
    sig_rtm = anchor_sigma_log_rtm(base_iop_mean, base_iop_sd)
    # Draw individual baseline R_TM (log-normal with median/mean preserved)
    z_tm = rng.normal(0.0, 1.0, size=n_sim)
    r_tm_i = r_tm_0 * np.exp(sig_rtm * z_tm - 0.5 * sig_rtm ** 2)

    # Individual baseline IOP (with Goldmann measurement noise)
    q_net_0 = DEFAULT_Q_IN_0 * np.exp(-DEFAULT_BETA_MED * base_meds_at_iop) - DEFAULT_Q_U
    iop_base_i = np.clip(
        DEFAULT_P_EV + q_net_0 * r_tm_i + rng.normal(0.0, var_params["sigma_meas"], size=n_sim),
        10.0,
        55.0,
    )

    # Individual bleb scar ceiling & early transient variance
    sig_rmax = var_params["sigma_log_rmax"]
    sig_early = var_params["sigma_early_trab"] if proc == "Trab" else var_params["sigma_early_migs"]
    sig_meas = var_params["sigma_meas"]

    z_rmax = rng.normal(0.0, 1.0, size=n_sim)
    delta_r_0 = max(r_max_mean - mp["r_bleb_0"], 0.2)
    r_max_i = mp["r_bleb_0"] + delta_r_0 * np.exp(sig_rmax * z_rmax - 0.5 * sig_rmax ** 2)

    # Early transient pressure/outflow variability (decays with tau=21d -> strictly 0 as t -> inf)
    z_early = rng.normal(0.0, 1.0, size=n_sim)
    # Individual visit trajectories (n_sim, n_t)
    r_dev_t = effective_r_dev_scalar(proc, t_arr, mp)[None, :]  # (1, T)
    r_bleb_t = r_max_i[:, None] - (r_max_i[:, None] - mp["r_bleb_0"]) * np.exp(-k_mean * t_arr[None, :])
    q_net_t = (DEFAULT_Q_IN_0 * np.exp(-DEFAULT_BETA_MED * meds_arr) - DEFAULT_Q_U)[None, :]
    r_surg_t = r_dev_t + r_bleb_t

    iop_det = (
        q_net_t * r_tm_i[:, None] * r_surg_t
        + DEFAULT_P_EV * r_surg_t
        + DEFAULT_P_SUB * r_tm_i[:, None]
    ) / (r_tm_i[:, None] + r_surg_t)

    early_decay = np.exp(-t_arr / 21.0)[None, :]
    early_shock = (sig_early * z_early[:, None]) * early_decay
    meas_noise = rng.normal(0.0, sig_meas, size=iop_det.shape)
    iop_sim = np.clip(iop_det + early_shock + meas_noise, 1.0, 50.0)

    return {
        "iop_base": iop_base_i,
        "iop_sim": iop_sim,
        "iop_mean_sim": iop_sim.mean(axis=0),
        "iop_sd_sim": iop_sim.std(axis=0, ddof=1),
    }


def calibrate_variance_params(mp: Dict[str, Any], train_data: Dict[str, Any]) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Calibrate (sigma_log_rmax, sigma_early_trab, sigma_early_migs, sigma_meas) against observed iop_sd."""
    arm_meta = train_data["arm_meta"]
    post_df = train_data["post_df"]

    arm_packs = []
    for idx, row in arm_meta.iterrows():
        sub = post_df[post_df["arm_id"] == row["arm_id"]].sort_values("time_day")
        arm_packs.append({
            "idx": idx,
            "study_id": str(row["study_id"]),
            "arm_id": str(row["arm_id"]),
            "procedure": str(row["procedure"]),
            "base_iop": float(row["baseline_iop_mean"]),
            "base_sd": float(row["baseline_iop_sd"]),
            "base_meds": float(row["baseline_meds_at_iop_measurement"]),
            "r_max": float(mp["r_max_arm"][idx]),
            "k": float(mp["k_arm"][idx]),
            "t_days": sub["time_day"].to_numpy(dtype=float),
            "meds": sub["meds_imputed"].to_numpy(dtype=float),
            "obs_sd": sub["iop_sd"].to_numpy(dtype=float),
            "n_t": sub["n_at_timepoint"].to_numpy(dtype=float),
        })

    def _loss(theta: np.ndarray) -> float:
        vp = {
            "sigma_log_rmax": float(theta[0]),
            "sigma_early_trab": float(theta[1]),
            "sigma_early_migs": float(theta[2]),
            "sigma_meas": float(theta[3]),
        }
        sq_errs = []
        weights = []
        for pk in arm_packs:
            sim = simulate_virtual_arm(
                proc=pk["procedure"],
                base_iop_mean=pk["base_iop"],
                base_iop_sd=pk["base_sd"],
                base_meds_at_iop=pk["base_meds"],
                r_max_mean=pk["r_max"],
                k_mean=pk["k"],
                t_days=pk["t_days"],
                meds_at_t=pk["meds"],
                mp=mp,
                var_params=vp,
                n_sim=800,
                seed=9000 + pk["idx"],
            )
            sq_errs.append((sim["iop_sd_sim"] - pk["obs_sd"]) ** 2)
            weights.append(np.sqrt(pk["n_t"]))
        all_se = np.concatenate(sq_errs)
        all_w = np.concatenate(weights)
        # Weak physiological regularization on sigma_meas around 1.25 mmHg (Goldmann repeatability)
        prior_pen = 0.25 * ((vp["sigma_meas"] - 1.25) / 0.25) ** 2
        return float(np.sum(all_w * all_se) / np.sum(all_w) + prior_pen)

    res = minimize(
        _loss,
        x0=np.array([0.75, 4.0, 4.0, 1.25]),
        bounds=[(0.15, 1.60), (0.5, 9.0), (0.5, 9.0), (1.0, 1.5)],
        method="L-BFGS-B",
    )
    best_vp = {
        "sigma_log_rmax": round(float(res.x[0]), 4),
        "sigma_early_trab": round(float(res.x[1]), 4),
        "sigma_early_migs": round(float(res.x[2]), 4),
        "sigma_meas": round(float(res.x[3]), 4),
    }

    # Final N_sim = 2000 back-check across all 100 post-op observations
    cal_rows = []
    for pk in arm_packs:
        sim = simulate_virtual_arm(
            proc=pk["procedure"],
            base_iop_mean=pk["base_iop"],
            base_iop_sd=pk["base_sd"],
            base_meds_at_iop=pk["base_meds"],
            r_max_mean=pk["r_max"],
            k_mean=pk["k"],
            t_days=pk["t_days"],
            meds_at_t=pk["meds"],
            mp=mp,
            var_params=best_vp,
            n_sim=2000,
            seed=12000 + pk["idx"],
        )
        for j, td in enumerate(pk["t_days"]):
            cal_rows.append({
                "study_id": pk["study_id"],
                "arm_id": pk["arm_id"],
                "procedure": pk["procedure"],
                "time_day": float(td),
                "phase": "early_le30d" if td <= 30.0 else "late_gt30d",
                "obs_iop_sd": round(float(pk["obs_sd"][j]), 3),
                "sim_iop_sd": round(float(sim["iop_sd_sim"][j]), 3),
                "sd_err": round(float(sim["iop_sd_sim"][j] - pk["obs_sd"][j]), 3),
            })
    return best_vp, pd.DataFrame(cal_rows)


def _parse_hypotony_cutoff(defn: str) -> float:
    s = str(defn).lower()
    if "<= 5" in s or "<=5" in s or "< 5" in s:
        return 5.5
    return 6.0


def _parse_success_cutoff(defn: str) -> float:
    s = str(defn).lower()
    m = re.search(r"(?:<=|≤|<|6\s*(?:to|-)\s*)(\d{2})", s)
    if m:
        val = float(m.group(1))
        if 12.0 <= val <= 21.0:
            return val
    return 18.0


def validate_tail_endpoints(mp: Dict[str, Any], vp: Dict[str, float], train_data: Dict[str, Any]) -> Dict[str, Any]:
    """Zero-leakage external validation of virtual-eye hypotony & success rates across all 24 arms."""
    ep = pd.read_csv("data/real/external_validation_arm_endpoints.csv", dtype={"pmid": str})
    master_arms = train_data["arm_meta"].set_index("arm_id")
    arm_to_idx = {aid: i for i, aid in enumerate(train_data["arm_ids"])}

    # Population baselines for non-master arms (base_iop, base_sd, base_meds, mmc_conc, is_inj)
    ext_specs = {
        "TAN_XEN45_Registry_NR": (22.4, 7.9, 2.9, 0.30, 1.0),
        "TAN_Trab_Registry_NR": (19.9, 8.1, 3.4, 0.30, 0.0),
        "BERKACHE_PreserFlo_MMC04": (23.0, 5.2, 4.0, 0.40, 0.0),
        "BERKACHE_XEN45_MMC04": (20.0, 5.9, 3.0, 0.40, 1.0),
        "BERKACHE_Trab_MMC04": (22.0, 7.4, 3.0, 0.40, 0.0),
        "INN005_EXT_PreserFlo_M60": (20.8, 4.9, 3.0, 0.20, 0.0),
        "INN005_EXT_Trab_M60": (20.1, 3.9, 3.0, 0.20, 0.0),
    }

    rows_out = []
    for r_idx, row in ep.iterrows():
        aid = str(row["arm_id"])
        proc = str(row["procedure"])
        if aid in arm_to_idx:
            idx = arm_to_idx[aid]
            b_iop = float(master_arms.loc[aid, "baseline_iop_mean"])
            b_sd = float(master_arms.loc[aid, "baseline_iop_sd"])
            b_meds = float(master_arms.loc[aid, "baseline_meds_at_iop_measurement"])
            r_max = float(mp["r_max_arm"][idx])
            k_m = float(mp["k_arm"][idx])
        else:
            b_iop, b_sd, b_meds, mmc_c, is_inj = ext_specs[aid]
            proc_off = {"Trab": 0.0, "PreserFlo": mp["delta_r_PreserFlo"], "XEN45": mp["delta_r_XEN45"], "XEN63": mp["delta_r_XEN63"]}[proc]
            log_dr = mp["log_delta_r_ref"] - mp["gamma_r_mmc"] * (mmc_c - MMC_REF) + mp["eta_r_inj"] * is_inj + proc_off
            r_max = mp["r_bleb_0"] + float(np.exp(log_dr))
            k_m = float(np.exp(mp["log_k_ref"]))

        # Simulate canonical early (Day 1, Day 7, Day 30) + 12m + 24m + 60m unmedicated trajectories
        t_eval = np.array([1.0, 7.0, 30.0, 365.0, 730.0, 1825.0])
        meds_eval = np.zeros_like(t_eval)
        sim = simulate_virtual_arm(
            proc=proc, base_iop_mean=b_iop, base_iop_sd=b_sd, base_meds_at_iop=b_meds,
            r_max_mean=r_max, k_mean=k_m, t_days=t_eval, meds_at_t=meds_eval,
            mp=mp, var_params=vp, n_sim=2000, seed=20000 + r_idx,
        )
        iop_b = sim["iop_base"]
        iop_s = sim["iop_sim"]

        hyp_cut = _parse_hypotony_cutoff(row.get("hypotony_definition", ""))
        # Early hypotony at any early visit (Day 1 or Day 7)
        min_early = np.minimum(iop_s[:, 0], iop_s[:, 1])
        pred_hyp_pct = float(100.0 * np.mean(min_early < hyp_cut))

        suc_cut = _parse_success_cutoff(row.get("success_definition", ""))
        pred_cs12 = float(100.0 * np.mean((iop_s[:, 3] >= 6.0) & (iop_s[:, 3] <= suc_cut) & (iop_s[:, 3] <= 0.8 * iop_b)))
        pred_cs24 = float(100.0 * np.mean((iop_s[:, 4] >= 6.0) & (iop_s[:, 4] <= suc_cut) & (iop_s[:, 4] <= 0.8 * iop_b)))
        pred_cs60 = float(100.0 * np.mean((iop_s[:, 5] >= 6.0) & (iop_s[:, 5] <= suc_cut) & (iop_s[:, 5] <= 0.8 * iop_b)))

        rows_out.append({
            "cohort_role": str(row["cohort_role"]),
            "study_id": str(row["study_id"]),
            "arm_id": aid,
            "procedure": proc,
            "hyp_cutoff": hyp_cut,
            "pred_early_hypotony_pct": round(pred_hyp_pct, 2),
            "obs_early_hypotony_pct": row["early_hypotony_rate_pct"],
            "suc_cutoff": suc_cut,
            "pred_complete_success_12m_pct": round(pred_cs12, 2),
            "obs_complete_success_12m_pct": row["complete_success_12m_pct"],
            "pred_complete_success_24m_pct": round(pred_cs24, 2),
            "obs_complete_success_24m_pct": row["complete_success_24m_pct"],
            "pred_complete_success_60m_pct": round(pred_cs60, 2),
        })

    df_out = pd.DataFrame(rows_out)
    df_out.to_csv(OUT3A / "virtual_eye_tail_predictions.csv", index=False)

    def _stats(xcol: str, ycol: str) -> Dict[str, Any]:
        sub = df_out[[xcol, ycol]].dropna()
        if len(sub) < 3:
            return {"n": int(len(sub)), "spearman_rho": None, "p_value": None, "mae_pct": None}
        x = sub[xcol].to_numpy(dtype=float)
        y = sub[ycol].to_numpy(dtype=float)
        rho, pval = spearmanr(x, y)
        return {
            "n": int(len(sub)),
            "spearman_rho": round(float(rho), 3),
            "p_value": round(float(pval), 4),
            "mae_pct": round(float(np.mean(np.abs(x - y))), 2),
        }

    brk = df_out[df_out["study_id"] == "BERKACHE_2026_42521085"].to_dict(orient="records")
    p26 = df_out[df_out["study_id"] == "PANARELLI_2026_40912402"].to_dict(orient="records")

    return {
        "early_hypotony_validation": _stats("pred_early_hypotony_pct", "obs_early_hypotony_pct"),
        "complete_success_12m_validation": _stats("pred_complete_success_12m_pct", "obs_complete_success_12m_pct"),
        "complete_success_24m_validation": _stats("pred_complete_success_24m_pct", "obs_complete_success_24m_pct"),
        "berkache_2026_independent_3arm": brk,
        "panarelli_2026_m60_complete_success": p26,
    }


def main() -> None:
    idata = az.from_netcdf(OUT3A / "best_gate3a_idata.nc")
    train_data = prepare_gate2b_data(meds_mode="postop_zero_anchor")
    mp = _extract_mean_params(idata)

    # Check exact asymptotic convergence back to Hagen-Poiseuille at t = 1825 days
    asymp_check = {}
    for proc in ["XEN45", "XEN63", "PreserFlo"]:
        r_hp = float(get_device_resistance(proc))
        r_1825 = float(effective_r_dev_scalar(proc, 1825.0, mp))
        asymp_check[proc] = {"r_hp": round(r_hp, 6), "r_at_1825d": round(r_1825, 6), "abs_diff": float(abs(r_1825 - r_hp))}

    vp, cal_df = calibrate_variance_params(mp, train_data)
    cal_df.to_csv(OUT3A / "individual_sd_calibration.csv", index=False)

    obs_sd = cal_df["obs_iop_sd"].to_numpy(dtype=float)
    sim_sd = cal_df["sim_iop_sd"].to_numpy(dtype=float)
    sd_rmse = float(np.sqrt(np.mean((sim_sd - obs_sd) ** 2)))
    sd_mae = float(np.mean(np.abs(sim_sd - obs_sd)))
    slope, intercept = np.polyfit(obs_sd, sim_sd, 1)
    sd_rho, _ = spearmanr(obs_sd, sim_sd)

    tail_res = validate_tail_endpoints(mp, vp, train_data)

    summary = {
        "calibrated_variance_params": vp,
        "asymptotic_physics_convergence": asymp_check,
        "sd_calibration_metrics": {
            "n_obs": int(len(cal_df)),
            "sd_rmse_mmhg": round(sd_rmse, 3),
            "sd_mae_mmhg": round(sd_mae, 3),
            "calibration_slope": round(float(slope), 3),
            "calibration_intercept": round(float(intercept), 3),
            "spearman_rho": round(float(sd_rho), 3),
        },
        "tail_endpoints_validation": tail_res,
    }
    (OUT3A / "virtual_patient_calibration_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
