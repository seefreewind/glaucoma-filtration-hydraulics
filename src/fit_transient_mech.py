"""Gate 3A Task 2: Biophysical Early-Phase Transient Mechanics Model (M1c_SutureLysis & M1c_TransientMech).

Preserves exact Hagen-Poiseuille shunt resistance (XEN45=5.5894, XEN63=1.4550, PreserFlo=1.3524)
as the exact asymptotic limit (t -> inf), while adding two clinically grounded early-phase mechanisms:
1. Trabeculectomy dynamic suture-lysis flap resistance:
     R_flap(t) = R_flap_inf + Delta_R_suture * exp(-t / tau_lysis)
2. MIGS transient parallel peri-stent leak conductance (ab-interno XEN vs ab-externo PreserFlo):
     G_dev_eff(t) = 1 / R_shunt + G_leak_class * exp(-t / tau_leak)
     R_dev_eff(t) = 1 / G_dev_eff(t)

Evaluates 4-way comparison (M1c_CeilingOnly, Ablation_EqualMIGS, M1c_SutureLysis, M1c_TransientMech),
9-fold LOSO CV, and zero-leakage Panarelli 2026 Month-60 5-year extrapolation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List

os.environ.setdefault("MPLBACKEND", "Agg")

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd

from src.fit_real_models import jax_qss_iop, model_m1c, run_mcmc_with_convergence_gate
from src.physics import DEFAULT_BETA_MED, DEFAULT_P_EV, DEFAULT_P_SUB, DEFAULT_Q_IN_0, DEFAULT_Q_U, compute_baseline_rtm, get_device_resistance
from src.prepare_gate2b_inputs import MMC_REF, prepare_gate2b_data

jax.config.update("jax_enable_x64", True)
numpyro.set_host_device_count(4)

OUT2B = Path("outputs/gate2b")
OUT3A = Path("outputs/gate3a")
OUT3A.mkdir(parents=True, exist_ok=True)


def _compute_effective_r_dev_jax(
    proc_idx_obs,
    t_obs,
    r_flap_inf,
    delta_r_suture,
    tau_lysis,
    g_leak_pf,
    g_leak_xen,
    tau_leak,
    r_preserflo: float,
    r_xen45: float,
    r_xen63: float,
):
    """Differentiable time-dependent effective device/flap resistance R_dev_eff(t)."""
    # Trab (idx=0): suture lysis decay
    r_trab_t = r_flap_inf + delta_r_suture * jnp.exp(-t_obs / tau_lysis)

    # MIGS (idx=1,2,3): exact Hagen-Poiseuille + decaying parallel peri-stent leak conductance
    decay_leak = jnp.exp(-t_obs / tau_leak)
    r_pf_t = 1.0 / (1.0 / r_preserflo + g_leak_pf * decay_leak)
    r_x45_t = 1.0 / (1.0 / r_xen45 + g_leak_xen * decay_leak)
    r_x63_t = 1.0 / (1.0 / r_xen63 + g_leak_xen * decay_leak)

    return jnp.where(
        proc_idx_obs == 0,
        r_trab_t,
        jnp.where(proc_idx_obs == 1, r_pf_t, jnp.where(proc_idx_obs == 2, r_x45_t, r_x63_t)),
    )


def model_m1c_transient(data: Dict[str, Any], enable_peri_stent_leak: bool = True):
    """M1c_CeilingOnly upgraded with dynamic suture lysis (+/- MIGS peri-stent leak)."""
    n_studies = data["n_studies"]
    n_arms = data["n_arms"]

    # Core bleb remodeling (identical backbone to M1c_CeilingOnly)
    r_bleb_0 = numpyro.sample("r_bleb_0", dist.LogNormal(jnp.log(1.0), 0.5))
    log_delta_r_ref = numpyro.sample("log_delta_r_ref", dist.Normal(jnp.log(6.0), 0.7))
    delta_r_ref = numpyro.deterministic("delta_r_ref", jnp.exp(log_delta_r_ref))
    log_k_ref = numpyro.sample("log_k_ref", dist.Normal(jnp.log(0.02), 1.0))
    k_fib_ref = numpyro.deterministic("k_fib_ref", jnp.exp(log_k_ref))

    # Trabeculectomy dynamic suture-lysis flap resistance
    r_flap_inf = numpyro.sample("r_flap_inf", dist.LogNormal(jnp.log(1.5), 0.6))
    delta_r_suture = numpyro.sample("delta_r_suture", dist.LogNormal(jnp.log(4.0), 0.7))
    tau_lysis = numpyro.sample("tau_lysis", dist.LogNormal(jnp.log(10.0), 0.6))

    # MIGS transient parallel peri-stent leak conductance
    if enable_peri_stent_leak:
        g_leak_pf = numpyro.sample("g_leak_pf", dist.HalfNormal(0.6))
        g_leak_xen = numpyro.sample("g_leak_xen", dist.HalfNormal(0.6))
        tau_leak = numpyro.sample("tau_leak", dist.LogNormal(jnp.log(14.0), 0.6))
    else:
        g_leak_pf = 0.0
        g_leak_xen = 0.0
        tau_leak = 14.0

    # Ceiling covariates
    gamma_r_mmc = numpyro.sample("gamma_r_mmc", dist.Normal(0.0, 2.5))
    eta_r_inj = numpyro.sample("eta_r_inj", dist.Normal(0.0, 0.8))
    delta_r_pf = numpyro.sample("delta_r_PreserFlo", dist.Normal(0.0, 0.8))
    delta_r_x45 = numpyro.sample("delta_r_XEN45", dist.Normal(0.0, 0.8))
    delta_r_x63 = numpyro.sample("delta_r_XEN63", dist.Normal(0.0, 0.8))

    # Nested non-centered random effects (regularized to prevent 9-study funnel)
    tau_study_r = numpyro.sample("tau_study_r", dist.HalfNormal(0.45))
    tau_arm_r = numpyro.sample("tau_arm_r", dist.HalfNormal(0.45))
    tau_arm_k = numpyro.sample("tau_arm_k", dist.HalfNormal(0.5))
    sigma_res = numpyro.sample("sigma_res", dist.HalfNormal(1.5))

    z_study_r = numpyro.sample("z_study_r", dist.Normal(0.0, 1.0).expand([n_studies]))
    z_arm_r = numpyro.sample("z_arm_r", dist.Normal(0.0, 1.0).expand([n_arms]))
    z_arm_k = numpyro.sample("z_arm_k", dist.Normal(0.0, 1.0).expand([n_arms]))

    u_study_r = numpyro.deterministic("u_study_r", tau_study_r * z_study_r)
    v_arm_r = numpyro.deterministic("v_arm_r", tau_arm_r * z_arm_r)
    v_arm_k = numpyro.deterministic("v_arm_k", tau_arm_k * z_arm_k)

    proc_r = jnp.array([0.0, delta_r_pf, delta_r_x45, delta_r_x63])
    c_cent = data["mmc_arm"] - MMC_REF
    log_dr_arm = (
        log_delta_r_ref
        - gamma_r_mmc * c_cent
        + eta_r_inj * data["is_inj_arm"]
        + proc_r[data["proc_idx_arm"]]
        + u_study_r[data["arm_study_idx"]]
        + v_arm_r
    )
    r_max_arm = numpyro.deterministic("r_max_arm", r_bleb_0 + jnp.exp(log_dr_arm))
    k_arm = numpyro.deterministic("k_arm", jnp.exp(log_k_ref + v_arm_k))

    arm_idx = data["obs_arm_idx"]
    t_obs = data["obs_t"]
    proc_obs = data["proc_idx_arm"][arm_idx]

    r_dev_eff_obs = _compute_effective_r_dev_jax(
        proc_idx_obs=proc_obs,
        t_obs=t_obs,
        r_flap_inf=r_flap_inf,
        delta_r_suture=delta_r_suture,
        tau_lysis=tau_lysis,
        g_leak_pf=g_leak_pf,
        g_leak_xen=g_leak_xen,
        tau_leak=tau_leak,
        r_preserflo=data["r_preserflo"],
        r_xen45=data["r_xen45"],
        r_xen63=data["r_xen63"],
    )
    r_bleb_t = r_max_arm[arm_idx] - (r_max_arm[arm_idx] - r_bleb_0) * jnp.exp(-k_arm[arm_idx] * t_obs)

    mu_iop = jax_qss_iop(
        data["r_tm_arm"][arm_idx],
        r_dev_eff_obs,
        r_bleb_t,
        data["obs_meds"],
        p_sub=data["p_sub"],
        beta_med=data["beta_med"],
    )
    numpyro.deterministic("mu_iop", mu_iop)
    sigma_tot = jnp.sqrt(data["obs_se"] ** 2 + sigma_res ** 2)
    numpyro.sample("obs_iop", dist.Normal(mu_iop, sigma_tot), obs=data["obs_iop"])


def _subset_rmses(idata: az.InferenceData, data: Dict[str, Any]) -> Dict[str, float]:
    post_df = data["post_df"]
    y_obs = np.asarray(data["obs_iop"])
    mu = idata.posterior["mu_iop"].values.reshape(-1, len(y_obs)).mean(axis=0)
    early = (post_df["time_day"] <= 30.0).to_numpy()
    late = (post_df["time_day"] >= 180.0).to_numpy()
    gh = (post_df["study_id"] == "GHANBARNIA_2026_41638527").to_numpy()
    trab_early = ((post_df["procedure"] == "Trab") & (post_df["time_day"] <= 30.0)).to_numpy()
    return {
        "rmse_all": round(float(np.sqrt(np.mean((mu - y_obs) ** 2))), 3),
        "rmse_early_le30d": round(float(np.sqrt(np.mean((mu[early] - y_obs[early]) ** 2))), 3),
        "rmse_late_ge180d": round(float(np.sqrt(np.mean((mu[late] - y_obs[late]) ** 2))), 3),
        "rmse_ghanbarnia": round(float(np.sqrt(np.mean((mu[gh] - y_obs[gh]) ** 2))), 3),
        "rmse_trab_early_le30d": round(float(np.sqrt(np.mean((mu[trab_early] - y_obs[trab_early]) ** 2))), 3),
    }


def eval_panarelli_m60_for_model(idata: az.InferenceData, train_data: Dict[str, Any], model_label: str) -> Dict[str, Any]:
    """Zero-leakage 5-year (Month 60, t=1825d) extrapolation for Panarelli 2026 INN-005-EXT."""
    df = pd.read_csv("data/real/external_validation_longterm_m60.csv", dtype={"pmid": str})
    arm_to_idx = {aid: i for i, aid in enumerate(train_data["arm_ids"])}
    post = idata.posterior
    n_draws = post.sizes["chain"] * post.sizes["draw"]

    def _f(name: str, default: float = 0.0):
        if name in post:
            arr = post[name].values
            return arr.reshape((n_draws,) + arr.shape[2:])
        return np.full(n_draws, default, dtype=float)

    r_bleb_0 = _f("r_bleb_0")
    r_max_arm = _f("r_max_arm")
    k_arm = _f("k_arm")
    sigma_res = _f("sigma_res")
    r_flap_inf = _f("r_flap_inf") if "r_flap_inf" in post else _f("r_flap_trab")
    d_sut = _f("delta_r_suture", 0.0)
    tau_lys = _f("tau_lysis", 10.0)
    g_pf = _f("g_leak_pf", 0.0)
    tau_lk = _f("tau_leak", 14.0)

    rng = np.random.default_rng(101)
    arms_out = []
    for _, row in df.iterrows():
        proc = str(row["procedure"])
        idx = arm_to_idx[str(row["linked_training_arm_id"])]
        r_tm = float(compute_baseline_rtm(float(row["baseline_iop_mean"]), n_med_baseline=float(row["baseline_meds_mean"])))
        t_d = float(row["time_day"])
        meds_m60 = float(row["meds_m60_mean"])
        obs_iop = float(row["iop_m60_mean"])
        obs_se = float(row["iop_m60_sd"]) / np.sqrt(float(row["n_at_m60"]))

        if proc == "Trab":
            r_dev = r_flap_inf + d_sut * np.exp(-t_d / tau_lys)
        else:
            r_shunt = float(get_device_resistance(proc))
            r_dev = 1.0 / (1.0 / r_shunt + g_pf * np.exp(-t_d / tau_lk))

        r_bleb = r_max_arm[:, idx] - (r_max_arm[:, idx] - r_bleb_0) * np.exp(-k_arm[:, idx] * t_d)
        q_net = DEFAULT_Q_IN_0 * np.exp(-DEFAULT_BETA_MED * meds_m60) - DEFAULT_Q_U
        r_surg = r_dev + r_bleb
        mu = (q_net * r_tm * r_surg + DEFAULT_P_EV * r_surg + DEFAULT_P_SUB * r_tm) / (r_tm + r_surg)
        y_pi = mu + rng.normal(0.0, np.sqrt(obs_se ** 2 + sigma_res ** 2))
        pi90 = np.percentile(y_pi, [5.0, 95.0])

        arms_out.append({
            "arm_id": str(row["arm_id"]),
            "procedure": proc,
            "obs_m60_iop": obs_iop,
            "pred_m60_mean": round(float(np.mean(mu)), 3),
            "abs_err_mmhg": round(abs(float(np.mean(mu)) - obs_iop), 3),
            "pi90": [round(float(pi90[0]), 2), round(float(pi90[1]), 2)],
            "in_pi90": bool(pi90[0] <= obs_iop <= pi90[1]),
        })
    return {
        "model": model_label,
        "mae_mmhg": round(float(np.mean([a["abs_err_mmhg"] for a in arms_out])), 3),
        "arms": arms_out,
    }


def run_transient_loso_cv(data_full: Dict[str, Any], enable_peri_stent_leak: bool = True) -> Dict[str, Any]:
    """9-fold LOSO CV for the winning transient biophysical model."""
    study_ids = data_full["study_ids"]
    folds = []
    all_obs, all_pred, all_cov = [], [], []
    rng = np.random.default_rng(777)

    for s_idx, held_study in enumerate(study_ids):
        tr_data = prepare_gate2b_data(meds_mode="postop_zero_anchor", exclude_studies=[held_study])
        idata_tr, diag_tr = run_mcmc_with_convergence_gate(
            model_m1c_transient,
            tr_data,
            model_kwargs={"enable_peri_stent_leak": enable_peri_stent_leak},
            num_warmup=1000,
            num_samples=1000,
            num_chains=4,
            seed=8000 + s_idx * 37,
            accept_schedule=(0.96, 0.99),
        )
        post = idata_tr.posterior
        n_draws = post.sizes["chain"] * post.sizes["draw"]

        def _f(name, default=0.0):
            return post[name].values.reshape(n_draws) if name in post else np.full(n_draws, default, dtype=float)

        r_b0 = _f("r_bleb_0")
        log_dr_ref = _f("log_delta_r_ref")
        log_k_ref = _f("log_k_ref")
        r_flap_inf = _f("r_flap_inf")
        d_sut = _f("delta_r_suture")
        tau_lys = _f("tau_lysis")
        g_pf = _f("g_leak_pf", 0.0)
        g_xen = _f("g_leak_xen", 0.0)
        tau_lk = _f("tau_leak", 14.0)
        g_mmc = _f("gamma_r_mmc")
        eta_inj = _f("eta_r_inj")
        proc_r_map = {"Trab": np.zeros(n_draws), "PreserFlo": _f("delta_r_PreserFlo"), "XEN45": _f("delta_r_XEN45"), "XEN63": _f("delta_r_XEN63")}
        tau_sr, tau_ar, tau_ak, sig_res = _f("tau_study_r"), _f("tau_arm_r"), _f("tau_arm_k"), _f("sigma_res")

        u_new_r = rng.normal(0.0, tau_sr)
        held_post = data_full["post_df"][data_full["post_df"]["study_id"] == held_study]
        held_arms = data_full["arm_meta"][data_full["arm_meta"]["study_id"] == held_study].set_index("arm_id")

        f_obs, f_pred, f_cov = [], [], []
        arm_re = {}
        for _, row in held_post.iterrows():
            aid = row["arm_id"]
            if aid not in arm_re:
                arm_re[aid] = (rng.normal(0.0, tau_ar), rng.normal(0.0, tau_ak))
            v_r, v_k = arm_re[aid]
            am = held_arms.loc[aid]
            proc = str(am["procedure"])
            c_cent = float(am["mmc_conc_mg_ml"]) - MMC_REF
            is_inj = 1.0 if str(am["mmc_route"]) == "Injection" else 0.0
            r_tm = float(am["r_tm_est"])
            t_d = float(row["time_day"])
            meds = float(row["meds_imputed"])
            se = float(row["iop_se"])
            y_o = float(row["iop_mean"])

            if proc == "Trab":
                r_dev = r_flap_inf + d_sut * np.exp(-t_d / tau_lys)
            else:
                r_shunt = float(get_device_resistance(proc))
                g_l = g_pf if proc == "PreserFlo" else g_xen
                r_dev = 1.0 / (1.0 / r_shunt + g_l * np.exp(-t_d / tau_lk))

            log_dr_pop = log_dr_ref - g_mmc * c_cent + eta_inj * is_inj + proc_r_map[proc]
            q_net = DEFAULT_Q_IN_0 * np.exp(-data_full["beta_med"] * meds) - DEFAULT_Q_U

            # Population fixed-effect mean
            r_max_pop = r_b0 + np.exp(log_dr_pop)
            r_b_pop = r_max_pop - (r_max_pop - r_b0) * np.exp(-np.exp(log_k_ref) * t_d)
            r_s_pop = r_dev + r_b_pop
            mu_pop = (q_net * r_tm * r_s_pop + DEFAULT_P_EV * r_s_pop + data_full["p_sub"] * r_tm) / (r_tm + r_s_pop)

            # Predictive with new study/arm RE
            r_max_re = r_b0 + np.exp(log_dr_pop + u_new_r + v_r)
            r_b_re = r_max_re - (r_max_re - r_b0) * np.exp(-np.exp(log_k_ref + v_k) * t_d)
            r_s_re = r_dev + r_b_re
            mu_re = (q_net * r_tm * r_s_re + DEFAULT_P_EV * r_s_re + data_full["p_sub"] * r_tm) / (r_tm + r_s_re)
            y_pred = mu_re + rng.normal(0.0, np.sqrt(se ** 2 + sig_res ** 2))
            lo90, hi90 = np.percentile(y_pred, [5.0, 95.0])

            pt = float(np.mean(mu_pop))
            cov = bool(lo90 <= y_o <= hi90)
            f_obs.append(y_o); f_pred.append(pt); f_cov.append(cov)
            all_obs.append(y_o); all_pred.append(pt); all_cov.append(cov)

        folds.append({
            "held_out_study": held_study,
            "n_obs": len(f_obs),
            "train_divergences": diag_tr["divergences"],
            "loso_rmse_mmhg": round(float(np.sqrt(np.mean((np.array(f_pred) - np.array(f_obs)) ** 2))), 3),
            "loso_90_coverage": round(float(np.mean(f_cov)), 3),
        })
        print(f"  [Transient LOSO {s_idx+1}/9] {held_study}: RMSE={folds[-1]['loso_rmse_mmhg']:.2f}, Cov90={folds[-1]['loso_90_coverage']:.1%}, div={diag_tr['divergences']}")

    return {
        "overall_loso_rmse_mmhg": round(float(np.sqrt(np.mean((np.array(all_pred) - np.array(all_obs)) ** 2))), 3),
        "overall_loso_mae_mmhg": round(float(np.mean(np.abs(np.array(all_pred) - np.array(all_obs)))), 3),
        "overall_loso_90_coverage": round(float(np.mean(all_cov)), 3),
        "folds": folds,
    }


def main() -> None:
    data = prepare_gate2b_data(meds_mode="postop_zero_anchor")
    idata_m1c = az.from_netcdf(OUT2B / "best_model_idata.nc")
    comp2b = json.loads((OUT2B / "model_comparison_summary.json").read_text(encoding="utf-8"))

    # Refit Ablation_EqualMIGS quickly with 1500+1500 so we have its idata for exact paired az.compare
    print("Refitting Ablation_EqualMIGS for exact paired PSIS-LOO comparison...")
    idata_abl, diag_abl = run_mcmc_with_convergence_gate(
        model_m1c, data, model_kwargs={"equal_shunt_ablation": True},
        num_warmup=1500, num_samples=1500, num_chains=4, seed=2035, accept_schedule=(0.96, 0.99),
    )

    print("Fitting M1c_SutureLysis (dynamic Trab flap + rigid Hagen-Poiseuille MIGS)...")
    idata_sut, diag_sut = run_mcmc_with_convergence_gate(
        model_m1c_transient, data, model_kwargs={"enable_peri_stent_leak": False},
        num_warmup=2000, num_samples=2000, num_chains=4, seed=6001, accept_schedule=(0.96, 0.98, 0.99),
    )
    print(f"  M1c_SutureLysis: conv={diag_sut['converged']} div={diag_sut['divergences']} rhat={diag_sut['max_rhat']} ess_b={diag_sut['min_ess_bulk']} ess_t={diag_sut['min_ess_tail']} LOO={diag_sut['elpd_loo']} RMSE={diag_sut['in_sample_rmse_mmhg']}")

    print("Fitting M1c_TransientMech (dynamic Trab flap + MIGS peri-stent leak + exact asymptotic Hagen-Poiseuille)...")
    idata_trn, diag_trn = run_mcmc_with_convergence_gate(
        model_m1c_transient, data, model_kwargs={"enable_peri_stent_leak": True},
        num_warmup=2000, num_samples=2000, num_chains=4, seed=6002, accept_schedule=(0.96, 0.98, 0.99),
    )
    print(f"  M1c_TransientMech: conv={diag_trn['converged']} div={diag_trn['divergences']} rhat={diag_trn['max_rhat']} ess_b={diag_trn['min_ess_bulk']} ess_t={diag_trn['min_ess_tail']} LOO={diag_trn['elpd_loo']} RMSE={diag_trn['in_sample_rmse_mmhg']}")

    idatas = {
        "M1c_CeilingOnly": idata_m1c,
        "Ablation_EqualMIGS": idata_abl,
        "M1c_SutureLysis": idata_sut,
        "M1c_TransientMech": idata_trn,
    }
    cmp_all = az.compare(idatas, ic="loo")
    cmp_vs_m1c = az.compare({"M1c_TransientMech": idata_trn, "M1c_CeilingOnly": idata_m1c}, ic="loo")
    cmp_vs_abl = az.compare({"M1c_TransientMech": idata_trn, "Ablation_EqualMIGS": idata_abl}, ic="loo")

    # Select winning biophysical model (between M1c_TransientMech and M1c_SutureLysis)
    best_bio = "M1c_TransientMech" if diag_trn["elpd_loo"] >= diag_sut["elpd_loo"] else "M1c_SutureLysis"
    idatas[best_bio].to_netcdf(OUT3A / "best_gate3a_idata.nc")
    print(f"Saved winning Gate 3A biophysical model ({best_bio}) -> {OUT3A / 'best_gate3a_idata.nc'}")

    # Panarelli 2026 5-year zero-leakage extrapolation comparison
    m60_cmp = {
        "M1c_CeilingOnly": eval_panarelli_m60_for_model(idata_m1c, data, "M1c_CeilingOnly"),
        "M1c_SutureLysis": eval_panarelli_m60_for_model(idata_sut, data, "M1c_SutureLysis"),
        "M1c_TransientMech": eval_panarelli_m60_for_model(idata_trn, data, "M1c_TransientMech"),
    }
    (OUT3A / "panarelli_m60_transient_comparison.json").write_text(json.dumps(m60_cmp, indent=2), encoding="utf-8")

    # Save 4-way comparison
    out_cmp = {
        "winning_biophysical_model": best_bio,
        "loo_ranking": cmp_all.reset_index().rename(columns={"index": "model"}).to_dict(orient="records"),
        "paired_trn_vs_m1c": {
            "delta_elpd": round(diag_trn["elpd_loo"] - comp2b["models"]["M1c_CeilingOnly"]["elpd_loo"], 3),
            "dse": round(float(cmp_vs_m1c["dse"].iloc[1]), 3),
        },
        "paired_trn_vs_ablation": {
            "delta_elpd": round(diag_trn["elpd_loo"] - diag_abl["elpd_loo"], 3),
            "dse": round(float(cmp_vs_abl["dse"].iloc[1]), 3),
        },
        "models": {
            "M1c_CeilingOnly": {**comp2b["models"]["M1c_CeilingOnly"], **_subset_rmses(idata_m1c, data)},
            "Ablation_EqualMIGS": {**diag_abl, **_subset_rmses(idata_abl, data)},
            "M1c_SutureLysis": {**diag_sut, **_subset_rmses(idata_sut, data)},
            "M1c_TransientMech": {**diag_trn, **_subset_rmses(idata_trn, data)},
        },
    }
    (OUT3A / "transient_model_comparison.json").write_text(json.dumps(out_cmp, indent=2), encoding="utf-8")

    # 9-fold LOSO CV on winning biophysical model
    print(f"Running 9-fold LOSO CV on {best_bio}...")
    loso_res = run_transient_loso_cv(data, enable_peri_stent_leak=(best_bio == "M1c_TransientMech"))
    loso_res["model_evaluated"] = best_bio
    (OUT3A / "transient_loso_cv.json").write_text(json.dumps(loso_res, indent=2), encoding="utf-8")
    print(f"Gate 3A LOSO Complete: RMSE={loso_res['overall_loso_rmse_mmhg']} mmHg, Cov90={loso_res['overall_loso_90_coverage']:.1%}")


if __name__ == "__main__":
    main()
