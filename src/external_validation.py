"""Gate 2B Multi-Tier Independent External Validation (Task 4, Strictly Zero-Leakage).

Uses ONLY frozen posterior draws from outputs/gate2b/best_model_idata.nc (never refits):
1. Tier 1: Panarelli 2026 (INN-005-EXT Month 60, t=1825d) 5-year steady-state extrapolation
   (both arm-conditioned and population-mean zero-RE modes).
2. Tier 2: Tan 2024 (XEN 45 vs Trab registry, 12/24/36m, MMC marginalized over 0.2-0.4 mg/mL).
3. Tier 3: Unified 24-arm clinical endpoints consistency (early IOP trough vs hypotony rate;
   12m/24m R_bleb & IOP vs needling rate and complete/qualified success, incl. Berkache 2026).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import arviz as az
import numpy as np
import pandas as pd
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

OUT_DIR = Path("outputs/gate2b")


def _np_qss_iop(r_tm, r_dev, r_bleb, n_med, p_sub=DEFAULT_P_SUB, beta_med=DEFAULT_BETA_MED):
    q_net = DEFAULT_Q_IN_0 * np.exp(-beta_med * n_med) - DEFAULT_Q_U
    r_surg = r_dev + r_bleb
    return (q_net * r_tm * r_surg + DEFAULT_P_EV * r_surg + p_sub * r_tm) / (r_tm + r_surg)


def _extract_flat_posterior(idata: az.InferenceData) -> Dict[str, np.ndarray]:
    post = idata.posterior
    n_draws = post.sizes["chain"] * post.sizes["draw"]

    def _f(name: str, default: float = 0.0) -> np.ndarray:
        if name in post:
            arr = post[name].values
            return arr.reshape((n_draws,) + arr.shape[2:])
        return np.full(n_draws, default, dtype=float)

    return {
        "n_draws": n_draws,
        "r_bleb_0": _f("r_bleb_0"),
        "log_delta_r_ref": _f("log_delta_r_ref") if "log_delta_r_ref" in post else np.log(_f("delta_r_ref")),
        "r_flap_trab": _f("r_flap_trab"),
        "log_k_ref": _f("log_k_ref"),
        "gamma_r_mmc": _f("gamma_r_mmc", 0.0),
        "eta_r_inj": _f("eta_r_inj", 0.0),
        "delta_r_PreserFlo": _f("delta_r_PreserFlo", 0.0),
        "delta_r_XEN45": _f("delta_r_XEN45", 0.0),
        "delta_r_XEN63": _f("delta_r_XEN63", 0.0),
        "gamma_k_mmc": _f("gamma_k_mmc", 0.0),
        "eta_k_inj": _f("eta_k_inj", 0.0),
        "delta_k_PreserFlo": _f("delta_k_PreserFlo", 0.0),
        "delta_k_XEN45": _f("delta_k_XEN45", 0.0),
        "delta_k_XEN63": _f("delta_k_XEN63", 0.0),
        "tau_study_r": _f("tau_study_r", 0.0),
        "tau_arm_r": _f("tau_arm_r", 0.0),
        "tau_arm_k": _f("tau_arm_k", 0.0),
        "sigma_res": _f("sigma_res"),
        "r_max_arm": _f("r_max_arm"),
        "k_arm": _f("k_arm"),
    }


def _r_dev_draws(proc: str, p: Dict[str, np.ndarray]) -> np.ndarray:
    if proc == "Trab":
        return p["r_flap_trab"]
    return np.full(p["n_draws"], float(get_device_resistance(proc)), dtype=float)


def _pop_params(proc: str, mmc_conc: float | np.ndarray, is_inj: float, p: Dict[str, np.ndarray]):
    proc_r = {
        "Trab": 0.0,
        "PreserFlo": p["delta_r_PreserFlo"],
        "XEN45": p["delta_r_XEN45"],
        "XEN63": p["delta_r_XEN63"],
    }[proc]
    proc_k = {
        "Trab": 0.0,
        "PreserFlo": p["delta_k_PreserFlo"],
        "XEN45": p["delta_k_XEN45"],
        "XEN63": p["delta_k_XEN63"],
    }[proc]
    c_cent = mmc_conc - MMC_REF
    log_dr = p["log_delta_r_ref"] - p["gamma_r_mmc"] * c_cent + p["eta_r_inj"] * is_inj + proc_r
    log_k = p["log_k_ref"] - p["gamma_k_mmc"] * c_cent + p["eta_k_inj"] * is_inj + proc_k
    r_max = p["r_bleb_0"] + np.exp(log_dr)
    k_fib = np.exp(log_k)
    return r_max, k_fib


def validate_tier1_panarelli_m60(p: Dict[str, np.ndarray], train_data: Dict[str, Any]) -> Dict[str, Any]:
    """Tier 1: 5-year (Month 60, t=1825d) extrapolation for Panarelli 2026 INN-005-EXT."""
    df = pd.read_csv("data/real/external_validation_longterm_m60.csv", dtype={"pmid": str})
    arm_to_idx = {aid: i for i, aid in enumerate(train_data["arm_ids"])}
    rng = np.random.default_rng(101)

    results = []
    for _, row in df.iterrows():
        proc = str(row["procedure"])
        linked_aid = str(row["linked_training_arm_id"])
        idx = arm_to_idx[linked_aid]
        r_tm = float(compute_baseline_rtm(float(row["baseline_iop_mean"]), n_med_baseline=float(row["baseline_meds_mean"])))
        t_d = float(row["time_day"])
        meds_m60 = float(row["meds_m60_mean"])
        obs_iop = float(row["iop_m60_mean"])
        obs_se = float(row["iop_m60_sd"]) / np.sqrt(float(row["n_at_m60"]))
        r_dev = _r_dev_draws(proc, p)

        # Mode A: Arm-conditioned extrapolation from INN-005 posterior
        r_max_a = p["r_max_arm"][:, idx]
        k_a = p["k_arm"][:, idx]
        r_bleb_a = r_max_a - (r_max_a - p["r_bleb_0"]) * np.exp(-k_a * t_d)
        mu_a = _np_qss_iop(r_tm, r_dev, r_bleb_a, meds_m60)
        y_pred_a = mu_a + rng.normal(0.0, np.sqrt(obs_se ** 2 + p["sigma_res"] ** 2))
        cri_a = np.percentile(mu_a, [5.0, 95.0])
        pi_a = np.percentile(y_pred_a, [5.0, 95.0])

        # Mode B: Population-mean (zero random effect) extrapolation
        r_max_pop, k_pop = _pop_params(proc, float(row["mmc_conc_mg_ml"]), 0.0, p)
        r_bleb_pop = r_max_pop - (r_max_pop - p["r_bleb_0"]) * np.exp(-k_pop * t_d)
        mu_pop = _np_qss_iop(r_tm, r_dev, r_bleb_pop, meds_m60)
        # Include predictive RE uncertainty for population 90% PI
        u_re = rng.normal(0.0, np.sqrt(p["tau_study_r"] ** 2 + p["tau_arm_r"] ** 2))
        r_max_pop_re = p["r_bleb_0"] + (r_max_pop - p["r_bleb_0"]) * np.exp(u_re)
        r_bleb_pop_re = r_max_pop_re - (r_max_pop_re - p["r_bleb_0"]) * np.exp(-k_pop * t_d)
        mu_pop_re = _np_qss_iop(r_tm, r_dev, r_bleb_pop_re, meds_m60)
        y_pred_pop = mu_pop_re + rng.normal(0.0, np.sqrt(obs_se ** 2 + p["sigma_res"] ** 2))
        pi_pop = np.percentile(y_pred_pop, [5.0, 95.0])

        results.append(
            {
                "arm_id": str(row["arm_id"]),
                "linked_training_arm_id": linked_aid,
                "procedure": proc,
                "n_at_m60": int(row["n_at_m60"]),
                "obs_m60_iop_mean": obs_iop,
                "obs_m60_iop_sd": float(row["iop_m60_sd"]),
                "obs_m60_meds_mean": meds_m60,
                "arm_cond_pred_mean": round(float(np.mean(mu_a)), 3),
                "arm_cond_abs_err": round(abs(float(np.mean(mu_a)) - obs_iop), 3),
                "arm_cond_cri90": [round(float(cri_a[0]), 2), round(float(cri_a[1]), 2)],
                "arm_cond_pi90": [round(float(pi_a[0]), 2), round(float(pi_a[1]), 2)],
                "arm_cond_in_pi90": bool(pi_a[0] <= obs_iop <= pi_a[1]),
                "pop_mean_pred": round(float(np.mean(mu_pop)), 3),
                "pop_mean_abs_err": round(abs(float(np.mean(mu_pop)) - obs_iop), 3),
                "pop_pi90": [round(float(pi_pop[0]), 2), round(float(pi_pop[1]), 2)],
                "pop_in_pi90": bool(pi_pop[0] <= obs_iop <= pi_pop[1]),
            }
        )

    return {
        "study": "PANARELLI_2026_40912402 (INN-005-EXT Month 60)",
        "arm_cond_mae_mmhg": round(float(np.mean([r["arm_cond_abs_err"] for r in results])), 3),
        "pop_mean_mae_mmhg": round(float(np.mean([r["pop_mean_abs_err"] for r in results])), 3),
        "arms": results,
    }


def validate_tier2_tan_2024(p: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Tier 2: Tan 2024 standalone registry (XEN 45 vs Trab, 12/24/36m, MMC marginalized over [0.2, 0.4])."""
    df = pd.read_csv("data/real/rct_longitudinal_extended_no_mmc.csv", dtype={"pmid": str})
    post = df[df["time_day"] > 0].copy()
    rng = np.random.default_rng(202)
    mmc_draws = rng.uniform(0.2, 0.4, size=p["n_draws"])

    rows_out = []
    errs = []
    in_pi = []
    for _, row in post.iterrows():
        proc = str(row["procedure"])
        is_inj = 1.0 if proc == "XEN45" else 0.0
        r_tm = float(compute_baseline_rtm(float(row["baseline_iop_mean"]), n_med_baseline=float(row["baseline_meds_at_iop_measurement"])))
        t_d = float(row["time_day"])
        meds = float(row["meds_mean"])
        obs_iop = float(row["iop_mean"])
        obs_se = float(row["iop_sd"]) / np.sqrt(float(row["n_at_timepoint"]))
        r_dev = _r_dev_draws(proc, p)

        r_max_pop, k_pop = _pop_params(proc, mmc_draws, is_inj, p)
        r_bleb_pop = r_max_pop - (r_max_pop - p["r_bleb_0"]) * np.exp(-k_pop * t_d)
        mu_pop = _np_qss_iop(r_tm, r_dev, r_bleb_pop, meds)

        u_re = rng.normal(0.0, np.sqrt(p["tau_study_r"] ** 2 + p["tau_arm_r"] ** 2))
        r_max_re = p["r_bleb_0"] + (r_max_pop - p["r_bleb_0"]) * np.exp(u_re)
        r_bleb_re = r_max_re - (r_max_re - p["r_bleb_0"]) * np.exp(-k_pop * t_d)
        mu_re = _np_qss_iop(r_tm, r_dev, r_bleb_re, meds)
        y_pred = mu_re + rng.normal(0.0, np.sqrt(obs_se ** 2 + p["sigma_res"] ** 2))
        pi90 = np.percentile(y_pred, [5.0, 95.0])

        pred_m = float(np.mean(mu_pop))
        err = abs(pred_m - obs_iop)
        cov = bool(pi90[0] <= obs_iop <= pi90[1])
        errs.append(err)
        in_pi.append(cov)
        rows_out.append(
            {
                "arm_id": str(row["arm_id"]),
                "procedure": proc,
                "time_day": int(t_d),
                "n": int(row["n_at_timepoint"]),
                "obs_iop_mean": obs_iop,
                "pred_iop_mean": round(pred_m, 3),
                "abs_err": round(err, 3),
                "pi90": [round(float(pi90[0]), 2), round(float(pi90[1]), 2)],
                "in_pi90": cov,
            }
        )

    rmse = float(np.sqrt(np.mean(np.array(errs) ** 2)))
    return {
        "study": "TAN_2024_39004222 (Standalone Registry, MMC marginalized 0.2-0.4 mg/mL)",
        "n_timepoints": len(rows_out),
        "rmse_mmhg": round(rmse, 3),
        "mae_mmhg": round(float(np.mean(errs)), 3),
        "pi90_coverage": round(float(np.mean(in_pi)), 3),
        "points": rows_out,
    }


def validate_tier3_arm_endpoints(p: Dict[str, np.ndarray], train_data: Dict[str, Any]) -> Dict[str, Any]:
    """Tier 3: Correlate model-predicted early trough & late R_bleb/IOP against 24-arm clinical endpoints."""
    ep = pd.read_csv("data/real/external_validation_arm_endpoints.csv", dtype={"pmid": str})
    master_arms = train_data["arm_meta"].set_index("arm_id")
    arm_to_idx = {aid: i for i, aid in enumerate(train_data["arm_ids"])}

    # Baseline anchors for non-master arms (Tan 2024, Berkache 2026, Panarelli 2026)
    ext_baselines = {
        "TAN_XEN45_Registry_NR": (22.4, 2.9, 0.30, 1.0),
        "TAN_Trab_Registry_NR": (19.9, 3.4, 0.30, 0.0),
        "BERKACHE_PreserFlo_MMC04": (23.0, 4.0, 0.40, 0.0),
        "BERKACHE_XEN45_MMC04": (20.0, 3.0, 0.40, 1.0),
        "BERKACHE_Trab_MMC04": (22.0, 3.0, 0.40, 0.0),
        "INN005_EXT_PreserFlo_M60": (20.8, 3.0, 0.20, 0.0),
        "INN005_EXT_Trab_M60": (20.1, 3.0, 0.20, 0.0),
    }

    pred_rows: List[Dict[str, Any]] = []
    for _, row in ep.iterrows():
        aid = str(row["arm_id"])
        proc = str(row["procedure"])
        r_dev = _r_dev_draws(proc, p)

        if aid in arm_to_idx:
            idx = arm_to_idx[aid]
            r_tm = float(master_arms.loc[aid, "r_tm_est"])
            r_max = p["r_max_arm"][:, idx]
            k_fib = p["k_arm"][:, idx]
        else:
            b_iop, b_meds, mmc_c, is_inj = ext_baselines[aid]
            r_tm = float(compute_baseline_rtm(b_iop, n_med_baseline=b_meds))
            r_max, k_fib = _pop_params(proc, mmc_c, is_inj, p)

        # Early trough (Day 1, meds=0)
        r_b_d1 = r_max - (r_max - p["r_bleb_0"]) * np.exp(-k_fib * 1.0)
        iop_d1 = float(np.mean(_np_qss_iop(r_tm, r_dev, r_b_d1, 0.0)))

        # 12-month & 24-month R_bleb and unmedicated steady-state IOP
        r_b_12m = r_max - (r_max - p["r_bleb_0"]) * np.exp(-k_fib * 365.0)
        r_b_24m = r_max - (r_max - p["r_bleb_0"]) * np.exp(-k_fib * 730.0)
        iop_12m_nomed = float(np.mean(_np_qss_iop(r_tm, r_dev, r_b_12m, 0.0)))
        iop_24m_nomed = float(np.mean(_np_qss_iop(r_tm, r_dev, r_b_24m, 0.0)))

        pred_rows.append(
            {
                "cohort_role": str(row["cohort_role"]),
                "study_id": str(row["study_id"]),
                "arm_id": aid,
                "procedure": proc,
                "pred_early_trough_iop": round(iop_d1, 3),
                "pred_r_bleb_12m": round(float(np.mean(r_b_12m)), 3),
                "pred_r_bleb_24m": round(float(np.mean(r_b_24m)), 3),
                "pred_iop_12m_nomed": round(iop_12m_nomed, 3),
                "pred_iop_24m_nomed": round(iop_24m_nomed, 3),
                "early_hypotony_rate_pct": row["early_hypotony_rate_pct"],
                "needling_rate_pct": row["needling_rate_pct"],
                "complete_success_12m_pct": row["complete_success_12m_pct"],
                "qualified_success_12m_pct": row["qualified_success_12m_pct"],
                "complete_success_24m_pct": row["complete_success_24m_pct"],
                "qualified_success_24m_pct": row["qualified_success_24m_pct"],
            }
        )

    pred_df = pd.DataFrame(pred_rows)
    pred_df.to_csv(OUT_DIR / "external_validation_arm_predictions.csv", index=False)

    def _spearman_pair(x_col: str, y_col: str, subset_mask=None) -> Dict[str, Any]:
        sub = pred_df if subset_mask is None else pred_df[subset_mask]
        sub = sub[[x_col, y_col]].dropna()
        if len(sub) < 3:
            return {"n": int(len(sub)), "spearman_rho": None, "p_value": None}
        rho, pval = spearmanr(sub[x_col].to_numpy(dtype=float), sub[y_col].to_numpy(dtype=float))
        return {"n": int(len(sub)), "spearman_rho": round(float(rho), 3), "p_value": round(float(pval), 4)}

    # Berkache 2026 independent 3-arm comparison
    brk = pred_df[pred_df["study_id"] == "BERKACHE_2026_42521085"][
        ["arm_id", "procedure", "pred_early_trough_iop", "pred_iop_24m_nomed", "pred_r_bleb_24m", "complete_success_24m_pct", "needling_rate_pct"]
    ].to_dict(orient="records")

    return {
        "n_total_arms": int(len(pred_df)),
        "early_trough_vs_hypotony_all": _spearman_pair("pred_early_trough_iop", "early_hypotony_rate_pct"),
        "early_trough_vs_hypotony_migs_only": _spearman_pair(
            "pred_early_trough_iop", "early_hypotony_rate_pct", pred_df["procedure"] != "Trab"
        ),
        "r_bleb_12m_vs_needling": _spearman_pair("pred_r_bleb_12m", "needling_rate_pct"),
        "iop_12m_nomed_vs_needling": _spearman_pair("pred_iop_12m_nomed", "needling_rate_pct"),
        "iop_12m_nomed_vs_complete_success_12m": _spearman_pair("pred_iop_12m_nomed", "complete_success_12m_pct"),
        "iop_12m_nomed_vs_qualified_success_12m": _spearman_pair("pred_iop_12m_nomed", "qualified_success_12m_pct"),
        "iop_24m_nomed_vs_qualified_success_24m": _spearman_pair("pred_iop_24m_nomed", "qualified_success_24m_pct"),
        "berkache_2026_independent_3arm": brk,
    }


def main() -> None:
    idata = az.from_netcdf(OUT_DIR / "best_model_idata.nc")
    train_data = prepare_gate2b_data(meds_mode="postop_zero_anchor")
    p = _extract_flat_posterior(idata)

    res = {
        "tier1_panarelli_2026_m60": validate_tier1_panarelli_m60(p, train_data),
        "tier2_tan_2024_registry": validate_tier2_tan_2024(p),
        "tier3_arm_endpoints": validate_tier3_arm_endpoints(p, train_data),
    }
    (OUT_DIR / "external_validation_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
