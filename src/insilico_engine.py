"""Shared Vectorized Digital Twin Engine for Gate 3B In Silico Virtual Clinical Trials.

Propagates full posterior uncertainty from locked outputs/gate3a/best_gate3a_idata.nc
(S = 200 posterior draws x N_eye = 500 paired virtual eyes = 100,000 continuous trajectories/arm)
coupled with locked variance engine (V2b or V2a) from outputs/gate3b/variance_engine_locked.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Tuple

import arviz as az
import numpy as np

from src.physics import (
    DEFAULT_BETA_MED,
    DEFAULT_P_EV,
    DEFAULT_P_SUB,
    DEFAULT_Q_IN_0,
    DEFAULT_Q_U,
    compute_baseline_rtm,
    get_device_resistance,
    hagen_poiseuille_resistance_clinical,
)
from src.prepare_gate2b_inputs import MMC_REF
from src.virtual_patient_calibrator_v2 import anchor_sigma_log_rtm_exact

OUT3A = Path("outputs/gate3a")
OUT3B = Path("outputs/gate3b")

# Canonical 0-36 month continuous evaluation schedule (10 visits):
# idx: 0:D1, 1:D7, 2:D14, 3:D30, 4:M3(90), 5:M6(180), 6:M12(365), 7:M18(540), 8:M24(730), 9:M36(1095)
T_SCHED_36M = np.array([1.0, 7.0, 14.0, 30.0, 90.0, 180.0, 365.0, 540.0, 730.0, 1095.0], dtype=float)


def load_posterior_draws(n_draws: int = 200, seed: int = 202603) -> Dict[str, np.ndarray]:
    """Subsample S=200 evenly spaced posterior draws from locked Gate 3A M1c_TransientMech."""
    idata = az.from_netcdf(OUT3A / "best_gate3a_idata.nc")
    post = idata.posterior
    total = post.sizes["chain"] * post.sizes["draw"]
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(total, size=n_draws, replace=False))

    def _get(name: str, default: float = 0.0) -> np.ndarray:
        if name not in post:
            return np.full(n_draws, default, dtype=float)
        return post[name].values.reshape(total)[idx]

    return {
        "n_draws": n_draws,
        "r_bleb_0": _get("r_bleb_0"),
        "log_delta_r_ref": _get("log_delta_r_ref"),
        "log_k_ref": _get("log_k_ref"),
        "r_flap_inf": _get("r_flap_inf"),
        "delta_r_suture": _get("delta_r_suture"),
        "tau_lysis": _get("tau_lysis"),
        "g_leak_pf": _get("g_leak_pf"),
        "g_leak_xen": _get("g_leak_xen"),
        "tau_leak": _get("tau_leak"),
        "gamma_r_mmc": _get("gamma_r_mmc"),
        "eta_r_inj": _get("eta_r_inj"),
        "delta_r_PreserFlo": _get("delta_r_PreserFlo"),
        "delta_r_XEN45": _get("delta_r_XEN45"),
        "delta_r_XEN63": _get("delta_r_XEN63"),
    }


def load_variance_engine(engine_key: str | None = None) -> Dict[str, Any]:
    d = json.loads((OUT3B / "variance_engine_locked.json").read_text(encoding="utf-8"))
    key = engine_key or d["locked_primary_engine"]
    return d[key]


def build_paired_cohort_crn(n_draws: int = 200, n_eyes: int = 500, n_t: int = len(T_SCHED_36M), seed: int = 7777) -> Dict[str, np.ndarray]:
    """Pre-allocate paired CRN latent arrays of shape (S, N_eye) so head-to-head arm diffs have zero MC noise."""
    rng = np.random.default_rng(seed)
    shape = (n_draws, n_eyes)
    return {
        "z_tm": rng.normal(0.0, 1.0, size=shape),
        "z_q": rng.normal(0.0, 1.0, size=shape),
        "z_base_meas": rng.normal(0.0, 1.0, size=shape),
        "z_sut": rng.normal(0.0, 1.0, size=shape),
        "z_tau": rng.normal(0.0, 1.0, size=shape),
        "z_flap": rng.normal(0.0, 1.0, size=shape),
        "z_lk": rng.normal(0.0, 1.0, size=shape),
        "z_tlk": rng.normal(0.0, 1.0, size=shape),
        "z_r0": rng.normal(0.0, 1.0, size=shape),
        "z_rm": rng.normal(0.0, 1.0, size=shape),
        "z_k": rng.normal(0.0, 1.0, size=shape),
        "u_encap": rng.random(size=shape),
        "z_meas": rng.normal(0.0, 1.0, size=(n_draws, n_eyes, n_t)),
    }


def _summarize_posterior_metric(arr_s: np.ndarray) -> Dict[str, float]:
    lo, hi = np.percentile(arr_s, [5.0, 95.0])
    return {"mean": round(float(np.mean(arr_s)), 3), "cri5": round(float(lo), 3), "cri95": round(float(hi), 3)}


def simulate_trial_arm(
    post: Dict[str, np.ndarray],
    var_rec: Dict[str, Any],
    crn: Dict[str, np.ndarray],
    arm_type: str,  # "shunt" | "trab" | "smart_shunt"
    mmc_conc: float,
    is_injection: float = 0.0,
    proc_offset_key: str = "PreserFlo",  # "Trab" | "PreserFlo" | "XEN45" | "XEN63"
    diameter_um: float = 70.0,
    length_mm: float = 8.5,
    leak_regime: str = "pf",  # "none" | "pf" | "xen"
    smart_r_early: float = 5.589439,
    smart_r_late: float = 1.352365,
    smart_open_day: float = 21.0,
    base_iop_mean: float = 25.0,
    base_iop_sd: float = 4.5,
    base_meds_at_iop: float = 0.0,
    scar_mult: float = 1.0,
    t_sched: np.ndarray = T_SCHED_36M,
    return_draw_arrays: bool = False,
) -> Dict[str, Any]:
    """Run vectorized (S=200 x N_eye=500 = 100,000 trajectories) virtual trial arm."""
    vp = var_rec["params"]
    use_encap = bool(var_rec["use_encap_mixture"])
    S = post["n_draws"]

    sig_q = vp["sigma_log_qin"]
    sig_r0 = vp["sigma_log_r0"]
    sig_rmax = vp["sigma_log_rmax"]
    sig_sut = vp["sigma_log_suture"]
    sig_leak = vp["sigma_log_leak"]
    sig_meas = vp["sigma_meas"]

    # 1. Baseline R_TM & Q_in (S, N_eye)
    r_tm_0 = float(compute_baseline_rtm(base_iop_mean, n_med_baseline=base_meds_at_iop))
    sig_rtm = anchor_sigma_log_rtm_exact(base_iop_mean, base_iop_sd, sig_q, sig_meas)
    r_tm_i = r_tm_0 * np.exp(sig_rtm * crn["z_tm"] - 0.5 * sig_rtm ** 2)
    q_in0_i = DEFAULT_Q_IN_0 * np.exp(sig_q * crn["z_q"] - 0.5 * sig_q ** 2)

    q_net_0 = np.maximum(q_in0_i * math.exp(-DEFAULT_BETA_MED * base_meds_at_iop) - DEFAULT_Q_U, 0.15)
    iop_base_i = DEFAULT_P_EV + q_net_0 * r_tm_i + sig_meas * crn["z_base_meas"]  # (S, N)

    # Unmedicated postoperative aqueous outflow
    q_net_post = np.maximum(q_in0_i - DEFAULT_Q_U, 0.05)[:, :, None]  # (S, N, 1)

    # 2. Effective device/flap resistance R_dev_eff(t) -> shape (S, N, T)
    t_row = t_sched[None, None, :]  # (1, 1, T)
    if arm_type == "trab":
        d_sut = post["delta_r_suture"][:, None] * np.exp(sig_sut * crn["z_sut"] - 0.5 * sig_sut ** 2)
        tau_lys = post["tau_lysis"][:, None] * np.exp(0.65 * sig_sut * crn["z_tau"] - 0.5 * (0.65 * sig_sut) ** 2)
        r_flap_inf = post["r_flap_inf"][:, None] * np.exp(0.35 * sig_r0 * crn["z_flap"])
        r_dev_t = r_flap_inf[:, :, None] + d_sut[:, :, None] * np.exp(-t_row / tau_lys[:, :, None])
    elif arm_type == "smart_shunt":
        # High-resistance early phase (t < smart_open_day), then open to low-resistance late lumen (t >= smart_open_day)
        r_shunt_t = np.where(t_row < smart_open_day, smart_r_early, smart_r_late)  # (1, 1, T)
        if leak_regime == "none":
            r_dev_t = np.broadcast_to(r_shunt_t, (S, crn["z_tm"].shape[1], len(t_sched)))
        else:
            g_base = post["g_leak_pf"] if leak_regime == "pf" else post["g_leak_xen"]
            g_leak_i = g_base[:, None] * np.exp(sig_leak * crn["z_lk"] - 0.5 * sig_leak ** 2)
            tau_lk_i = post["tau_leak"][:, None] * np.exp(0.35 * crn["z_tlk"])
            r_dev_t = 1.0 / (1.0 / r_shunt_t + g_leak_i[:, :, None] * np.exp(-t_row / tau_lk_i[:, :, None]))
    else:
        r_shunt = float(hagen_poiseuille_resistance_clinical(diameter_um, length_mm))
        if leak_regime == "none":
            r_dev_t = np.full((S, crn["z_tm"].shape[1], len(t_sched)), r_shunt, dtype=float)
        else:
            g_base = post["g_leak_pf"] if leak_regime == "pf" else post["g_leak_xen"]
            g_leak_i = g_base[:, None] * np.exp(sig_leak * crn["z_lk"] - 0.5 * sig_leak ** 2)
            tau_lk_i = post["tau_leak"][:, None] * np.exp(0.35 * crn["z_tlk"])
            r_dev_t = 1.0 / (1.0 / r_shunt + g_leak_i[:, :, None] * np.exp(-t_row / tau_lk_i[:, :, None]))

    # 3. Individual bleb fibrosis trajectory R_bleb(t) -> (S, N, T)
    proc_off = np.zeros(S, dtype=float) if proc_offset_key == "Trab" else post[f"delta_r_{proc_offset_key}"]
    log_dr_pop = (
        post["log_delta_r_ref"]
        - post["gamma_r_mmc"] * (mmc_conc - MMC_REF)
        + post["eta_r_inj"] * is_injection
        + proc_off
    )
    delta_r_pop = np.exp(log_dr_pop) * scar_mult  # (S,)
    r_b0_i = post["r_bleb_0"][:, None] * np.exp(sig_r0 * crn["z_r0"] - 0.5 * sig_r0 ** 2)
    r_max_i = r_b0_i + delta_r_pop[:, None] * np.exp(sig_rmax * crn["z_rm"] - 0.5 * sig_rmax ** 2)

    if use_encap:
        logit_p = vp["logit_p_encap_ref"] - vp["beta_encap_mmc"] * (mmc_conc - MMC_REF)
        p_encap = 1.0 / (1.0 + math.exp(-float(np.clip(logit_p, -12.0, 12.0))))
        is_encap = crn["u_encap"] < p_encap
        r_max_i = np.where(is_encap, r_b0_i + delta_r_pop[:, None] * vp["encap_rmax_mult"] * np.exp(0.35 * crn["z_rm"]), r_max_i)

    k_i = np.exp(post["log_k_ref"])[:, None] * np.exp(0.40 * crn["z_k"] - 0.5 * 0.40 ** 2)
    r_bleb_t = r_max_i[:, :, None] - (r_max_i[:, :, None] - r_b0_i[:, :, None]) * np.exp(-k_i[:, :, None] * t_row)

    # 4. Exact 0D QSS IOP + Goldmann repeatability noise (zero clipping)
    r_surg_t = r_dev_t + r_bleb_t
    r_tm_3d = r_tm_i[:, :, None]
    iop_phys = (q_net_post * r_tm_3d * r_surg_t + DEFAULT_P_EV * r_surg_t + DEFAULT_P_SUB * r_tm_3d) / (r_tm_3d + r_surg_t)
    y = iop_phys + sig_meas * crn["z_meas"]  # (S, N, T)
    raw_neg_pct = float(100.0 * np.mean(y < 0.0))

    # 5. Endpoints per posterior draw s = 1..S
    # Early hypotony: Layer A (any D1, D7, D14, D30 < 6) & Layer B (consecutive D7 & D14 < 6 OR D1 < 4.5 & D7 < 6)
    hyp_A_s = 100.0 * np.mean(np.min(y[:, :, 0:4], axis=2) < 6.0, axis=1)
    persist_hyp = ((y[:, :, 1] < 6.0) & (y[:, :, 2] < 6.0)) | ((y[:, :, 0] < 4.5) & (y[:, :, 1] < 6.0))
    hyp_B_s = 100.0 * np.mean(persist_hyp, axis=1)
    no_hyp = ~persist_hyp

    def _cum_wga(cutoff: float):
        ok = (y >= 5.5) & (y <= cutoff) & (y <= 0.80 * iop_base_i[:, :, None])
        # Longitudinal cumulative from M3 (idx 4) onward
        cum_m3 = no_hyp & ok[:, :, 4]
        cum_m6 = cum_m3 & ok[:, :, 5]
        cum_1y = cum_m6 & ok[:, :, 6]
        cum_18m = cum_1y & ok[:, :, 7]
        cum_2y = cum_18m & ok[:, :, 8]
        cum_3y = cum_2y & ok[:, :, 9]
        return {
            "1y": 100.0 * np.mean(cum_1y, axis=1),
            "2y": 100.0 * np.mean(cum_2y, axis=1),
            "3y": 100.0 * np.mean(cum_3y, axis=1),
            "km_curve_mean": [
                100.0,
                round(float(100.0 * np.mean(no_hyp)), 2),
                round(float(100.0 * np.mean(cum_m3)), 2),
                round(float(100.0 * np.mean(cum_m6)), 2),
                round(float(100.0 * np.mean(cum_1y)), 2),
                round(float(100.0 * np.mean(cum_18m)), 2),
                round(float(100.0 * np.mean(cum_2y)), 2),
                round(float(100.0 * np.mean(cum_3y)), 2),
            ],
        }

    wga18 = _cum_wga(18.0)
    wga14 = _cum_wga(14.0)
    iop_2y_s = np.mean(y[:, :, 8], axis=1)
    iop_3y_s = np.mean(y[:, :, 9], axis=1)

    # Trajectory summary across T_SCHED_36M
    traj_mean = np.mean(y, axis=(0, 1))
    traj_p10 = np.percentile(y, 10.0, axis=(0, 1))
    traj_p90 = np.percentile(y, 90.0, axis=(0, 1))

    out = {
        "raw_neg_iop_pct": round(raw_neg_pct, 5),
        "hyp_layerA_pct": _summarize_posterior_metric(hyp_A_s),
        "hyp_layerB_pct": _summarize_posterior_metric(hyp_B_s),
        "wga18_1y_pct": _summarize_posterior_metric(wga18["1y"]),
        "wga18_2y_pct": _summarize_posterior_metric(wga18["2y"]),
        "wga18_3y_pct": _summarize_posterior_metric(wga18["3y"]),
        "wga14_1y_pct": _summarize_posterior_metric(wga14["1y"]),
        "wga14_2y_pct": _summarize_posterior_metric(wga14["2y"]),
        "wga14_3y_pct": _summarize_posterior_metric(wga14["3y"]),
        "iop_2y_mmhg": _summarize_posterior_metric(iop_2y_s),
        "iop_3y_mmhg": _summarize_posterior_metric(iop_3y_s),
        "km_days": [0, 30, 90, 180, 365, 540, 730, 1095],
        "km_wga18_mean": wga18["km_curve_mean"],
        "km_wga14_mean": wga14["km_curve_mean"],
        "traj_days": t_sched.tolist(),
        "traj_iop_mean": [round(float(v), 2) for v in traj_mean],
        "traj_iop_p10": [round(float(v), 2) for v in traj_p10],
        "traj_iop_p90": [round(float(v), 2) for v in traj_p90],
    }
    if return_draw_arrays:
        out["_draws"] = {
            "hyp_A": hyp_A_s,
            "hyp_B": hyp_B_s,
            "wga18_2y": wga18["2y"],
            "wga18_3y": wga18["3y"],
            "wga14_2y": wga14["2y"],
            "wga14_3y": wga14["3y"],
            "iop_2y": iop_2y_s,
        }
    return out
