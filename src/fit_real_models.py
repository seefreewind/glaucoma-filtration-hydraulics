"""Gate 2B Real-Data Hierarchical Bayesian Fitting, Model Comparison (M1a/M1c/M1b/M2),
Physical Shunt Ablation & Leave-One-Study-Out (LOSO) Cross-Validation.

Strict convergence gate: 0 divergences, max R-hat <= 1.01, min Bulk/Tail ESS >= 400.
Exports:
- outputs/gate2b/best_model_idata.nc
- outputs/gate2b/model_comparison_summary.json
- outputs/gate2b/mechanistic_audit.json
- outputs/gate2b/loso_cv_results.json
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS, init_to_median

from src.physics import DEFAULT_P_EV, DEFAULT_Q_IN_0, DEFAULT_Q_U
from src.prepare_gate2b_inputs import MMC_REF, prepare_gate2b_data

jax.config.update("jax_enable_x64", True)
numpyro.set_host_device_count(4)

OUT_DIR = Path("outputs/gate2b")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def jax_qss_iop(r_tm, r_dev, r_bleb, n_med, p_sub: float, beta_med: float):
    q_net = DEFAULT_Q_IN_0 * jnp.exp(-beta_med * n_med) - DEFAULT_Q_U
    r_surg = r_dev + r_bleb
    return (q_net * r_tm * r_surg + DEFAULT_P_EV * r_surg + p_sub * r_tm) / (r_tm + r_surg)


def jax_qss_q_bleb(r_tm, r_dev, r_bleb, n_med, p_sub: float, beta_med: float):
    iop = jax_qss_iop(r_tm, r_dev, r_bleb, n_med, p_sub, beta_med)
    r_surg = jnp.maximum(r_dev + r_bleb, 1e-6)
    return jnp.maximum((iop - p_sub) / r_surg, 0.0)


def _jax_m2_integrate_obs(
    r_bleb_0,
    r_max_obs,
    k_obs,
    alpha_q,
    r_tm_obs,
    r_dev_obs,
    t_obs,
    meds_obs,
    p_sub: float,
    beta_med: float,
    q_50: float = 1.0,
    n_substeps: int = 12,
):
    """Unconditionally stable, bound-preserving 2nd-order exponential-midpoint integrator for M2.

    Integrates each observation from t=0 to t_obs using fixed substeps (vectorized across obs).
    """
    dt = t_obs / float(n_substeps)

    def _step(carry, _):
        r_b = carry
        q1 = jax_qss_q_bleb(r_tm_obs, r_dev_obs, r_b, meds_obs, p_sub, beta_med)
        k1 = k_obs * (1.0 + alpha_q * (q1 * q1) / (q_50 * q_50 + q1 * q1))
        r_mid = r_max_obs - (r_max_obs - r_b) * jnp.exp(-0.5 * k1 * dt)
        q2 = jax_qss_q_bleb(r_tm_obs, r_dev_obs, r_mid, meds_obs, p_sub, beta_med)
        k2 = k_obs * (1.0 + alpha_q * (q2 * q2) / (q_50 * q_50 + q2 * q2))
        r_next = r_max_obs - (r_max_obs - r_b) * jnp.exp(-k2 * dt)
        return r_next, None

    r_init = jnp.broadcast_to(r_bleb_0, t_obs.shape)
    r_final, _ = jax.lax.scan(_step, r_init, None, length=n_substeps)
    return r_final


def _get_r_dev_table(data: Dict[str, Any], r_flap_trab, equal_shunt_ablation: bool):
    if not equal_shunt_ablation:
        return jnp.array([r_flap_trab, data["r_preserflo"], data["r_xen45"], data["r_xen63"]])
    r_migs_eq = numpyro.sample("r_migs_equal", dist.LogNormal(jnp.log(2.0), 0.7))
    return jnp.array([r_flap_trab, r_migs_eq, r_migs_eq, r_migs_eq])


def model_m1a(data: Dict[str, Any], equal_shunt_ablation: bool = False):
    """M1a: Rate-Only Modulation (global R_max; covariates + study/arm RE modulate log k_fib)."""
    n_studies = data["n_studies"]
    n_arms = data["n_arms"]

    r_bleb_0 = numpyro.sample("r_bleb_0", dist.LogNormal(jnp.log(1.2), 0.5))
    delta_r_ref = numpyro.sample("delta_r_ref", dist.LogNormal(jnp.log(8.0), 0.5))
    r_flap_trab = numpyro.sample("r_flap_trab", dist.LogNormal(jnp.log(1.2), 0.6))
    log_k_ref = numpyro.sample("log_k_ref", dist.Normal(jnp.log(0.015), 1.0))

    gamma_k_mmc = numpyro.sample("gamma_k_mmc", dist.Normal(0.0, 3.0))
    eta_k_inj = numpyro.sample("eta_k_inj", dist.Normal(0.0, 1.0))
    delta_k_pf = numpyro.sample("delta_k_PreserFlo", dist.Normal(0.0, 1.0))
    delta_k_x45 = numpyro.sample("delta_k_XEN45", dist.Normal(0.0, 1.0))
    delta_k_x63 = numpyro.sample("delta_k_XEN63", dist.Normal(0.0, 1.0))

    tau_study = numpyro.sample("tau_study", dist.HalfNormal(0.6))
    tau_arm = numpyro.sample("tau_arm", dist.HalfNormal(0.6))
    sigma_res = numpyro.sample("sigma_res", dist.HalfNormal(1.5))

    z_study = numpyro.sample("z_study", dist.Normal(0.0, 1.0).expand([n_studies]))
    z_arm = numpyro.sample("z_arm", dist.Normal(0.0, 1.0).expand([n_arms]))
    u_study = numpyro.deterministic("u_study", tau_study * z_study)
    v_arm = numpyro.deterministic("v_arm", tau_arm * z_arm)

    proc_k = jnp.array([0.0, delta_k_pf, delta_k_x45, delta_k_x63])
    r_dev_table = _get_r_dev_table(data, r_flap_trab, equal_shunt_ablation)

    c_cent = data["mmc_arm"] - MMC_REF
    log_k_arm = (
        log_k_ref
        - gamma_k_mmc * c_cent
        + eta_k_inj * data["is_inj_arm"]
        + proc_k[data["proc_idx_arm"]]
        + u_study[data["arm_study_idx"]]
        + v_arm
    )
    k_arm = numpyro.deterministic("k_arm", jnp.exp(log_k_arm))
    r_max_arm = numpyro.deterministic("r_max_arm", jnp.full((n_arms,), r_bleb_0 + delta_r_ref))
    r_dev_arm = r_dev_table[data["proc_idx_arm"]]

    arm_idx = data["obs_arm_idx"]
    r_bleb_t = r_max_arm[arm_idx] - (r_max_arm[arm_idx] - r_bleb_0) * jnp.exp(-k_arm[arm_idx] * data["obs_t"])
    mu_iop = jax_qss_iop(
        data["r_tm_arm"][arm_idx],
        r_dev_arm[arm_idx],
        r_bleb_t,
        data["obs_meds"],
        p_sub=data["p_sub"],
        beta_med=data["beta_med"],
    )
    numpyro.deterministic("mu_iop", mu_iop)
    sigma_tot = jnp.sqrt(data["obs_se"] ** 2 + sigma_res ** 2)
    numpyro.sample("obs_iop", dist.Normal(mu_iop, sigma_tot), obs=data["obs_iop"])


def model_m1c(data: Dict[str, Any], equal_shunt_ablation: bool = False):
    """M1c: Ceiling-Only Modulation (covariates + study/arm RE modulate log Delta_R; global k_fib + arm RE)."""
    n_studies = data["n_studies"]
    n_arms = data["n_arms"]

    r_bleb_0 = numpyro.sample("r_bleb_0", dist.LogNormal(jnp.log(1.2), 0.5))
    log_delta_r_ref = numpyro.sample("log_delta_r_ref", dist.Normal(jnp.log(6.0), 0.7))
    delta_r_ref = numpyro.deterministic("delta_r_ref", jnp.exp(log_delta_r_ref))
    r_flap_trab = numpyro.sample("r_flap_trab", dist.LogNormal(jnp.log(1.2), 0.6))
    log_k_ref = numpyro.sample("log_k_ref", dist.Normal(jnp.log(0.02), 1.0))
    k_fib_ref = numpyro.deterministic("k_fib_ref", jnp.exp(log_k_ref))

    gamma_r_mmc = numpyro.sample("gamma_r_mmc", dist.Normal(0.0, 2.5))
    eta_r_inj = numpyro.sample("eta_r_inj", dist.Normal(0.0, 0.8))
    delta_r_pf = numpyro.sample("delta_r_PreserFlo", dist.Normal(0.0, 0.8))
    delta_r_x45 = numpyro.sample("delta_r_XEN45", dist.Normal(0.0, 0.8))
    delta_r_x63 = numpyro.sample("delta_r_XEN63", dist.Normal(0.0, 0.8))

    tau_study_r = numpyro.sample("tau_study_r", dist.HalfNormal(0.5))
    tau_arm_r = numpyro.sample("tau_arm_r", dist.HalfNormal(0.5))
    tau_arm_k = numpyro.sample("tau_arm_k", dist.HalfNormal(0.6))
    sigma_res = numpyro.sample("sigma_res", dist.HalfNormal(1.5))

    z_study_r = numpyro.sample("z_study_r", dist.Normal(0.0, 1.0).expand([n_studies]))
    z_arm_r = numpyro.sample("z_arm_r", dist.Normal(0.0, 1.0).expand([n_arms]))
    z_arm_k = numpyro.sample("z_arm_k", dist.Normal(0.0, 1.0).expand([n_arms]))

    u_study_r = numpyro.deterministic("u_study_r", tau_study_r * z_study_r)
    v_arm_r = numpyro.deterministic("v_arm_r", tau_arm_r * z_arm_r)
    v_arm_k = numpyro.deterministic("v_arm_k", tau_arm_k * z_arm_k)

    proc_r = jnp.array([0.0, delta_r_pf, delta_r_x45, delta_r_x63])
    r_dev_table = _get_r_dev_table(data, r_flap_trab, equal_shunt_ablation)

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
    r_dev_arm = r_dev_table[data["proc_idx_arm"]]

    arm_idx = data["obs_arm_idx"]
    r_bleb_t = r_max_arm[arm_idx] - (r_max_arm[arm_idx] - r_bleb_0) * jnp.exp(-k_arm[arm_idx] * data["obs_t"])
    mu_iop = jax_qss_iop(
        data["r_tm_arm"][arm_idx],
        r_dev_arm[arm_idx],
        r_bleb_t,
        data["obs_meds"],
        p_sub=data["p_sub"],
        beta_med=data["beta_med"],
    )
    numpyro.deterministic("mu_iop", mu_iop)
    sigma_tot = jnp.sqrt(data["obs_se"] ** 2 + sigma_res ** 2)
    numpyro.sample("obs_iop", dist.Normal(mu_iop, sigma_tot), obs=data["obs_iop"])


def model_m1b(data: Dict[str, Any], equal_shunt_ablation: bool = False):
    """M1b: Dual Rate + Ceiling Modulation (covariates modulate both log k_fib and log Delta_R)."""
    n_studies = data["n_studies"]
    n_arms = data["n_arms"]

    r_bleb_0 = numpyro.sample("r_bleb_0", dist.LogNormal(jnp.log(1.2), 0.5))
    log_delta_r_ref = numpyro.sample("log_delta_r_ref", dist.Normal(jnp.log(6.0), 0.7))
    delta_r_ref = numpyro.deterministic("delta_r_ref", jnp.exp(log_delta_r_ref))
    r_flap_trab = numpyro.sample("r_flap_trab", dist.LogNormal(jnp.log(1.2), 0.6))
    log_k_ref = numpyro.sample("log_k_ref", dist.Normal(jnp.log(0.02), 1.0))
    k_fib_ref = numpyro.deterministic("k_fib_ref", jnp.exp(log_k_ref))

    # Rate covariates
    gamma_k_mmc = numpyro.sample("gamma_k_mmc", dist.Normal(0.0, 2.5))
    eta_k_inj = numpyro.sample("eta_k_inj", dist.Normal(0.0, 0.8))
    delta_k_pf = numpyro.sample("delta_k_PreserFlo", dist.Normal(0.0, 0.8))
    delta_k_x45 = numpyro.sample("delta_k_XEN45", dist.Normal(0.0, 0.8))
    delta_k_x63 = numpyro.sample("delta_k_XEN63", dist.Normal(0.0, 0.8))

    # Ceiling covariates
    gamma_r_mmc = numpyro.sample("gamma_r_mmc", dist.Normal(0.0, 2.5))
    eta_r_inj = numpyro.sample("eta_r_inj", dist.Normal(0.0, 0.8))
    delta_r_pf = numpyro.sample("delta_r_PreserFlo", dist.Normal(0.0, 0.8))
    delta_r_x45 = numpyro.sample("delta_r_XEN45", dist.Normal(0.0, 0.8))
    delta_r_x63 = numpyro.sample("delta_r_XEN63", dist.Normal(0.0, 0.8))

    # Nested study + arm RE on ceiling, arm RE on rate (regularized HalfNormal(0.4) to avoid 9-study funnel)
    tau_study_r = numpyro.sample("tau_study_r", dist.HalfNormal(0.4))
    tau_arm_r = numpyro.sample("tau_arm_r", dist.HalfNormal(0.4))
    tau_arm_k = numpyro.sample("tau_arm_k", dist.HalfNormal(0.4))
    sigma_res = numpyro.sample("sigma_res", dist.HalfNormal(1.5))

    z_study_r = numpyro.sample("z_study_r", dist.Normal(0.0, 1.0).expand([n_studies]))
    z_arm_r = numpyro.sample("z_arm_r", dist.Normal(0.0, 1.0).expand([n_arms]))
    z_arm_k = numpyro.sample("z_arm_k", dist.Normal(0.0, 1.0).expand([n_arms]))

    u_study_r = numpyro.deterministic("u_study_r", tau_study_r * z_study_r)
    v_arm_r = numpyro.deterministic("v_arm_r", tau_arm_r * z_arm_r)
    v_arm_k = numpyro.deterministic("v_arm_k", tau_arm_k * z_arm_k)

    proc_k = jnp.array([0.0, delta_k_pf, delta_k_x45, delta_k_x63])
    proc_r = jnp.array([0.0, delta_r_pf, delta_r_x45, delta_r_x63])
    r_dev_table = _get_r_dev_table(data, r_flap_trab, equal_shunt_ablation)

    c_cent = data["mmc_arm"] - MMC_REF
    log_k_arm = (
        log_k_ref
        - gamma_k_mmc * c_cent
        + eta_k_inj * data["is_inj_arm"]
        + proc_k[data["proc_idx_arm"]]
        + v_arm_k
    )
    log_dr_arm = (
        log_delta_r_ref
        - gamma_r_mmc * c_cent
        + eta_r_inj * data["is_inj_arm"]
        + proc_r[data["proc_idx_arm"]]
        + u_study_r[data["arm_study_idx"]]
        + v_arm_r
    )
    k_arm = numpyro.deterministic("k_arm", jnp.exp(log_k_arm))
    r_max_arm = numpyro.deterministic("r_max_arm", r_bleb_0 + jnp.exp(log_dr_arm))
    r_dev_arm = r_dev_table[data["proc_idx_arm"]]

    arm_idx = data["obs_arm_idx"]
    r_bleb_t = r_max_arm[arm_idx] - (r_max_arm[arm_idx] - r_bleb_0) * jnp.exp(-k_arm[arm_idx] * data["obs_t"])
    mu_iop = jax_qss_iop(
        data["r_tm_arm"][arm_idx],
        r_dev_arm[arm_idx],
        r_bleb_t,
        data["obs_meds"],
        p_sub=data["p_sub"],
        beta_med=data["beta_med"],
    )
    numpyro.deterministic("mu_iop", mu_iop)
    sigma_tot = jnp.sqrt(data["obs_se"] ** 2 + sigma_res ** 2)
    numpyro.sample("obs_iop", dist.Normal(mu_iop, sigma_tot), obs=data["obs_iop"])


def model_m2_on_m1c(data: Dict[str, Any], base_mode: str = "M1c"):
    """M2: Flow-Stimulated Nonlinear Coupled Feedback ODE layered on top of best M1 structure."""
    n_studies = data["n_studies"]
    n_arms = data["n_arms"]

    r_bleb_0 = numpyro.sample("r_bleb_0", dist.LogNormal(jnp.log(1.2), 0.5))
    log_delta_r_ref = numpyro.sample("log_delta_r_ref", dist.Normal(jnp.log(6.0), 0.7))
    r_flap_trab = numpyro.sample("r_flap_trab", dist.LogNormal(jnp.log(1.2), 0.6))
    log_k_ref = numpyro.sample("log_k_ref", dist.Normal(jnp.log(0.015), 1.0))
    alpha_q = numpyro.sample("alpha_q", dist.HalfNormal(1.5))

    gamma_r_mmc = numpyro.sample("gamma_r_mmc", dist.Normal(0.0, 2.5))
    eta_r_inj = numpyro.sample("eta_r_inj", dist.Normal(0.0, 0.8))
    delta_r_pf = numpyro.sample("delta_r_PreserFlo", dist.Normal(0.0, 0.8))
    delta_r_x45 = numpyro.sample("delta_r_XEN45", dist.Normal(0.0, 0.8))
    delta_r_x63 = numpyro.sample("delta_r_XEN63", dist.Normal(0.0, 0.8))

    if base_mode == "M1b":
        gamma_k_mmc = numpyro.sample("gamma_k_mmc", dist.Normal(0.0, 2.5))
        eta_k_inj = numpyro.sample("eta_k_inj", dist.Normal(0.0, 0.8))
        delta_k_pf = numpyro.sample("delta_k_PreserFlo", dist.Normal(0.0, 0.8))
        delta_k_x45 = numpyro.sample("delta_k_XEN45", dist.Normal(0.0, 0.8))
        delta_k_x63 = numpyro.sample("delta_k_XEN63", dist.Normal(0.0, 0.8))
        proc_k = jnp.array([0.0, delta_k_pf, delta_k_x45, delta_k_x63])
    else:
        gamma_k_mmc = 0.0
        eta_k_inj = 0.0
        proc_k = jnp.zeros(4)

    tau_study_r = numpyro.sample("tau_study_r", dist.HalfNormal(0.4))
    tau_arm_r = numpyro.sample("tau_arm_r", dist.HalfNormal(0.4))
    tau_arm_k = numpyro.sample("tau_arm_k", dist.HalfNormal(0.4))
    sigma_res = numpyro.sample("sigma_res", dist.HalfNormal(1.5))

    z_study_r = numpyro.sample("z_study_r", dist.Normal(0.0, 1.0).expand([n_studies]))
    z_arm_r = numpyro.sample("z_arm_r", dist.Normal(0.0, 1.0).expand([n_arms]))
    z_arm_k = numpyro.sample("z_arm_k", dist.Normal(0.0, 1.0).expand([n_arms]))

    proc_r = jnp.array([0.0, delta_r_pf, delta_r_x45, delta_r_x63])
    r_dev_table = jnp.array([r_flap_trab, data["r_preserflo"], data["r_xen45"], data["r_xen63"]])

    c_cent = data["mmc_arm"] - MMC_REF
    log_dr_arm = (
        log_delta_r_ref
        - gamma_r_mmc * c_cent
        + eta_r_inj * data["is_inj_arm"]
        + proc_r[data["proc_idx_arm"]]
        + tau_study_r * z_study_r[data["arm_study_idx"]]
        + tau_arm_r * z_arm_r
    )
    log_k_arm = (
        log_k_ref
        - gamma_k_mmc * c_cent
        + eta_k_inj * data["is_inj_arm"]
        + proc_k[data["proc_idx_arm"]]
        + tau_arm_k * z_arm_k
    )
    r_max_arm = numpyro.deterministic("r_max_arm", r_bleb_0 + jnp.exp(log_dr_arm))
    k_arm = numpyro.deterministic("k_arm", jnp.exp(log_k_arm))
    r_dev_arm = r_dev_table[data["proc_idx_arm"]]

    arm_idx = data["obs_arm_idx"]
    r_bleb_t = _jax_m2_integrate_obs(
        r_bleb_0=r_bleb_0,
        r_max_obs=r_max_arm[arm_idx],
        k_obs=k_arm[arm_idx],
        alpha_q=alpha_q,
        r_tm_obs=data["r_tm_arm"][arm_idx],
        r_dev_obs=r_dev_arm[arm_idx],
        t_obs=data["obs_t"],
        meds_obs=data["obs_meds"],
        p_sub=data["p_sub"],
        beta_med=data["beta_med"],
    )
    mu_iop = jax_qss_iop(
        data["r_tm_arm"][arm_idx],
        r_dev_arm[arm_idx],
        r_bleb_t,
        data["obs_meds"],
        p_sub=data["p_sub"],
        beta_med=data["beta_med"],
    )
    numpyro.deterministic("mu_iop", mu_iop)
    sigma_tot = jnp.sqrt(data["obs_se"] ** 2 + sigma_res ** 2)
    numpyro.sample("obs_iop", dist.Normal(mu_iop, sigma_tot), obs=data["obs_iop"])


def run_mcmc_with_convergence_gate(
    model_fn: Callable,
    data: Dict[str, Any],
    model_kwargs: Dict[str, Any] | None = None,
    num_warmup: int = 1500,
    num_samples: int = 1500,
    num_chains: int = 4,
    seed: int = 2026,
    accept_schedule: Tuple[float, ...] = (0.95, 0.98, 0.99),
) -> Tuple[az.InferenceData, Dict[str, Any]]:
    """Run NUTS MCMC, escalating target_accept_prob automatically if any divergence occurs."""
    kwargs = model_kwargs or {}
    best_idata = None
    best_diag: Dict[str, Any] = {}

    for attempt, tap in enumerate(accept_schedule):
        t0 = time.perf_counter()
        kernel = NUTS(
            model_fn,
            target_accept_prob=tap,
            max_tree_depth=12,
            init_strategy=init_to_median(num_samples=15),
        )
        mcmc = MCMC(
            kernel,
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            chain_method="parallel",
            progress_bar=False,
        )
        mcmc.run(jax.random.PRNGKey(seed + attempt * 17), data, **kwargs)
        elapsed = time.perf_counter() - t0

        idata = az.from_numpyro(mcmc)
        div = int(idata.sample_stats["diverging"].values.sum())

        # Convergence stats on scalar core parameters (exclude deterministic arrays & z_* raw normals if needed,
        # actually check ALL sampled scalar params!)
        scalar_vars = [
            v for v in idata.posterior.data_vars
            if idata.posterior[v].ndim == 2 and not v.startswith("z_")
        ]
        summ = az.summary(idata, var_names=scalar_vars, hdi_prob=0.90)
        max_rhat = float(summ["r_hat"].max())
        min_ess_bulk = float(summ["ess_bulk"].min())
        min_ess_tail = float(summ["ess_tail"].min())

        # Predictive diagnostics
        mu_draws = idata.posterior["mu_iop"].values.reshape(-1, data["n_obs"])
        sig_draws = idata.posterior["sigma_res"].values.reshape(-1, 1)
        se_arr = np.asarray(data["obs_se"])[None, :]
        rng = np.random.default_rng(seed)
        y_rep = mu_draws + rng.normal(0.0, np.sqrt(se_arr ** 2 + sig_draws ** 2))
        y_obs = np.asarray(data["obs_iop"])
        mu_mean = mu_draws.mean(axis=0)
        rmse = float(np.sqrt(np.mean((mu_mean - y_obs) ** 2)))
        mae = float(np.mean(np.abs(mu_mean - y_obs)))
        lo90, hi90 = np.percentile(y_rep, [5.0, 95.0], axis=0)
        cov90 = float(np.mean((y_obs >= lo90) & (y_obs <= hi90)))

        loo = az.loo(idata, pointwise=True)
        waic = az.waic(idata, pointwise=True)
        pk = np.asarray(loo.pareto_k.values)

        diag = {
            "target_accept_prob": tap,
            "elapsed_sec": round(elapsed, 2),
            "divergences": div,
            "max_rhat": round(max_rhat, 4),
            "min_ess_bulk": round(min_ess_bulk, 1),
            "min_ess_tail": round(min_ess_tail, 1),
            "converged": bool(div == 0 and max_rhat <= 1.01 and min_ess_bulk >= 400 and min_ess_tail >= 400),
            "elpd_loo": round(float(loo.elpd_loo), 3),
            "elpd_loo_se": round(float(loo.se), 3),
            "p_loo": round(float(loo.p_loo), 3),
            "pareto_k_gt_07": int(np.sum(pk > 0.7)),
            "pareto_k_max": round(float(np.max(pk)), 3),
            "elpd_waic": round(float(waic.elpd_waic), 3),
            "elpd_waic_se": round(float(waic.se), 3),
            "in_sample_rmse_mmhg": round(rmse, 3),
            "in_sample_mae_mmhg": round(mae, 3),
            "ppc_90_coverage": round(cov90, 3),
            "posterior_summary": {
                v: {
                    "mean": round(float(summ.loc[v, "mean"]), 4),
                    "sd": round(float(summ.loc[v, "sd"]), 4),
                    "hdi_5%": round(float(summ.loc[v, "hdi_5%"]), 4),
                    "hdi_95%": round(float(summ.loc[v, "hdi_95%"]), 4),
                    "r_hat": round(float(summ.loc[v, "r_hat"]), 4),
                    "ess_bulk": round(float(summ.loc[v, "ess_bulk"]), 1),
                    "ess_tail": round(float(summ.loc[v, "ess_tail"]), 1),
                }
                for v in scalar_vars
            },
        }
        best_idata, best_diag = idata, diag
        if diag["converged"]:
            break

    return best_idata, best_diag


def run_loso_cv(best_model_name: str, model_fn: Callable, data_full: Dict[str, Any]) -> Dict[str, Any]:
    """Leave-One-Study-Out (LOSO) CV across all 9 studies using population-level predictions."""
    study_ids = data_full["study_ids"]
    fold_results: List[Dict[str, Any]] = []
    all_y_obs = []
    all_y_pred = []
    all_in_90 = []
    rng = np.random.default_rng(42)

    for s_idx, held_study in enumerate(study_ids):
        train_data = prepare_gate2b_data(meds_mode="postop_zero_anchor", exclude_studies=[held_study])
        idata_tr, diag_tr = run_mcmc_with_convergence_gate(
            model_fn,
            train_data,
            num_warmup=1000,
            num_samples=1000,
            num_chains=4,
            seed=3000 + s_idx * 31,
            accept_schedule=(0.95, 0.98),
        )
        # Predict held-out study rows from posterior fixed effects + predictive RE draws
        post_df = data_full["post_df"]
        arm_meta = data_full["arm_meta"]
        held_post = post_df[post_df["study_id"] == held_study].copy()
        held_arms = arm_meta[arm_meta["study_id"] == held_study].set_index("arm_id")

        post = idata_tr.posterior
        n_draws = post.sizes["chain"] * post.sizes["draw"]

        def _flat(name, default=0.0):
            if name in post:
                return post[name].values.reshape(n_draws)
            return np.full(n_draws, default, dtype=float)

        r_bleb_0 = _flat("r_bleb_0")
        log_dr_ref = _flat("log_delta_r_ref") if "log_delta_r_ref" in post else np.log(_flat("delta_r_ref"))
        r_flap = _flat("r_flap_trab")
        log_k_ref = _flat("log_k_ref")

        gamma_r = _flat("gamma_r_mmc", 0.0)
        eta_r = _flat("eta_r_inj", 0.0)
        dr_pf = _flat("delta_r_PreserFlo", 0.0)
        dr_x45 = _flat("delta_r_XEN45", 0.0)
        dr_x63 = _flat("delta_r_XEN63", 0.0)

        gamma_k = _flat("gamma_k_mmc", 0.0)
        eta_k = _flat("eta_k_inj", 0.0)
        dk_pf = _flat("delta_k_PreserFlo", 0.0)
        dk_x45 = _flat("delta_k_XEN45", 0.0)
        dk_x63 = _flat("delta_k_XEN63", 0.0)

        tau_sr = _flat("tau_study_r", 0.0)
        tau_ar = _flat("tau_arm_r", 0.0)
        tau_ak = _flat("tau_arm_k", 0.0)
        tau_s = _flat("tau_study", 0.0)
        tau_a = _flat("tau_arm", 0.0)
        sigma_res = _flat("sigma_res")

        # Draw new-study random effect once per held-out study
        u_new_r = rng.normal(0.0, tau_sr)
        u_new_k = rng.normal(0.0, tau_s)

        proc_r_map = {"Trab": np.zeros(n_draws), "PreserFlo": dr_pf, "XEN45": dr_x45, "XEN63": dr_x63}
        proc_k_map = {"Trab": np.zeros(n_draws), "PreserFlo": dk_pf, "XEN45": dk_x45, "XEN63": dk_x63}
        r_dev_map = {
            "Trab": r_flap,
            "PreserFlo": np.full(n_draws, data_full["r_preserflo"]),
            "XEN45": np.full(n_draws, data_full["r_xen45"]),
            "XEN63": np.full(n_draws, data_full["r_xen63"]),
        }

        fold_obs = []
        fold_pred = []
        fold_cov = []
        arm_re_cache = {}
        for _, row in held_post.iterrows():
            aid = row["arm_id"]
            if aid not in arm_re_cache:
                arm_re_cache[aid] = (rng.normal(0.0, tau_ar), rng.normal(0.0, tau_ak + tau_a))
            v_r, v_k = arm_re_cache[aid]
            am = held_arms.loc[aid]
            proc = str(am["procedure"])
            c_cent = float(am["mmc_conc_mg_ml"]) - MMC_REF
            is_inj = 1.0 if str(am["mmc_route"]) == "Injection" else 0.0
            r_tm = float(am["r_tm_est"])
            t_d = float(row["time_day"])
            meds = float(row["meds_imputed"])
            se = float(row["iop_se"])
            y_o = float(row["iop_mean"])

            # Population fixed-effect mean prediction (no RE noise) for point RMSE + full predictive for 90% PI
            log_dr_pop = log_dr_ref - gamma_r * c_cent + eta_r * is_inj + proc_r_map[proc]
            log_k_pop = log_k_ref - gamma_k * c_cent + eta_k * is_inj + proc_k_map[proc]

            r_max_pop = r_bleb_0 + np.exp(log_dr_pop)
            k_pop = np.exp(log_k_pop)
            r_bleb_pop = r_max_pop - (r_max_pop - r_bleb_0) * np.exp(-k_pop * t_d)
            q_net = DEFAULT_Q_IN_0 * np.exp(-data_full["beta_med"] * meds) - DEFAULT_Q_U
            r_surg_pop = r_dev_map[proc] + r_bleb_pop
            mu_pop = (q_net * r_tm * r_surg_pop + DEFAULT_P_EV * r_surg_pop + data_full["p_sub"] * r_tm) / (r_tm + r_surg_pop)

            # Predictive with new study/arm RE + observation noise
            r_max_pred = r_bleb_0 + np.exp(log_dr_pop + u_new_r + v_r)
            k_pred = np.exp(log_k_pop + u_new_k + v_k)
            r_bleb_pred = r_max_pred - (r_max_pred - r_bleb_0) * np.exp(-k_pred * t_d)
            r_surg_pred = r_dev_map[proc] + r_bleb_pred
            mu_pred = (q_net * r_tm * r_surg_pred + DEFAULT_P_EV * r_surg_pred + data_full["p_sub"] * r_tm) / (r_tm + r_surg_pred)
            y_pred_draws = mu_pred + rng.normal(0.0, np.sqrt(se ** 2 + sigma_res ** 2))
            lo90, hi90 = np.percentile(y_pred_draws, [5.0, 95.0])

            pred_pt = float(np.mean(mu_pop))
            in_90 = bool(lo90 <= y_o <= hi90)
            fold_obs.append(y_o)
            fold_pred.append(pred_pt)
            fold_cov.append(in_90)
            all_y_obs.append(y_o)
            all_y_pred.append(pred_pt)
            all_in_90.append(in_90)

        f_rmse = float(np.sqrt(np.mean((np.array(fold_pred) - np.array(fold_obs)) ** 2)))
        f_mae = float(np.mean(np.abs(np.array(fold_pred) - np.array(fold_obs))))
        fold_results.append(
            {
                "held_out_study": held_study,
                "n_obs_held_out": len(fold_obs),
                "train_divergences": diag_tr["divergences"],
                "loso_rmse_mmhg": round(f_rmse, 3),
                "loso_mae_mmhg": round(f_mae, 3),
                "loso_90_coverage": round(float(np.mean(fold_cov)), 3),
            }
        )
        print(f"  [LOSO {s_idx+1}/{len(study_ids)}] {held_study}: RMSE={f_rmse:.2f} mmHg, Cov90={np.mean(fold_cov):.2%}, div={diag_tr['divergences']}")

    overall_rmse = float(np.sqrt(np.mean((np.array(all_y_pred) - np.array(all_y_obs)) ** 2)))
    overall_mae = float(np.mean(np.abs(np.array(all_y_pred) - np.array(all_y_obs))))
    overall_cov = float(np.mean(all_in_90))
    return {
        "model_evaluated": best_model_name,
        "n_folds": len(study_ids),
        "n_total_obs": len(all_y_obs),
        "overall_loso_rmse_mmhg": round(overall_rmse, 3),
        "overall_loso_mae_mmhg": round(overall_mae, 3),
        "overall_loso_90_coverage": round(overall_cov, 3),
        "folds": fold_results,
    }


def main() -> None:
    data = prepare_gate2b_data(meds_mode="postop_zero_anchor", write_audit=True)
    print(f"Loaded frozen master: {data['n_studies']} studies, {data['n_arms']} arms, {data['n_obs']} post-op obs.")

    models_spec = [
        ("M1a_RateOnly", model_m1a, {}),
        ("M1c_CeilingOnly", model_m1c, {}),
        ("M1b_DualModulation", model_m1b, {}),
    ]

    idatas: Dict[str, az.InferenceData] = {}
    diags: Dict[str, Dict[str, Any]] = {}

    for name, fn, kw in models_spec:
        print(f"Fitting {name}...")
        idata, diag = run_mcmc_with_convergence_gate(fn, data, model_kwargs=kw, seed=2026)
        idatas[name] = idata
        diags[name] = diag
        print(
            f"  {name}: div={diag['divergences']}, rhat={diag['max_rhat']}, "
            f"ess_b={diag['min_ess_bulk']}, ess_t={diag['min_ess_tail']}, "
            f"LOO={diag['elpd_loo']} +/- {diag['elpd_loo_se']}, RMSE={diag['in_sample_rmse_mmhg']}"
        )

    # Pick best M1 structure by ELPD_LOO for layering M2
    best_m1_name = max(["M1a_RateOnly", "M1c_CeilingOnly", "M1b_DualModulation"], key=lambda k: diags[k]["elpd_loo"])
    m2_base = "M1b" if best_m1_name == "M1b_DualModulation" else "M1c"
    print(f"Best M1 structure = {best_m1_name}; fitting M2_FlowFeedback on {m2_base}...")
    idata_m2, diag_m2 = run_mcmc_with_convergence_gate(
        model_m2_on_m1c, data, model_kwargs={"base_mode": m2_base}, seed=2029
    )
    idatas["M2_FlowFeedback"] = idata_m2
    diags["M2_FlowFeedback"] = diag_m2
    print(
        f"  M2_FlowFeedback: div={diag_m2['divergences']}, rhat={diag_m2['max_rhat']}, "
        f"ess_b={diag_m2['min_ess_bulk']}, LOO={diag_m2['elpd_loo']} +/- {diag_m2['elpd_loo_se']}, RMSE={diag_m2['in_sample_rmse_mmhg']}"
    )

    # ArviZ LOO & WAIC comparison across all 4 nested models
    cmp_loo = az.compare(idatas, ic="loo")
    cmp_waic = az.compare(idatas, ic="waic")
    best_overall = str(cmp_loo.index[0])
    # If M2 is within < 1 SE of best M1 (parsimony preference), note both statistical leader and parsimonious primary
    best_m1_fn = {"M1a_RateOnly": model_m1a, "M1c_CeilingOnly": model_m1c, "M1b_DualModulation": model_m1b}[best_m1_name]
    primary_model_name = best_m1_name if (best_overall == "M2_FlowFeedback" and abs(diags["M2_FlowFeedback"]["elpd_loo"] - diags[best_m1_name]["elpd_loo"]) < 2.0) else best_overall
    primary_fn = best_m1_fn if primary_model_name == best_m1_name else model_m2_on_m1c

    print(f"Primary selected model = {primary_model_name} (LOO rank #1 = {best_overall}).")
    idatas[primary_model_name].to_netcdf(OUT_DIR / "best_model_idata.nc")

    # Task 3: Physical Shunt Resistance Ablation (Equal/Free MIGS resistance vs Fixed Hagen-Poiseuille)
    print(f"Fitting Physical Shunt Ablation (equal_shunt_ablation=True) on {best_m1_name}...")
    idata_abl, diag_abl = run_mcmc_with_convergence_gate(
        best_m1_fn, data, model_kwargs={"equal_shunt_ablation": True}, seed=2035
    )
    cmp_abl = az.compare({"Physics_HagenPoiseuille": idatas[best_m1_name], "Ablation_EqualShunt": idata_abl}, ic="loo")
    print(
        f"  Ablation_EqualShunt: LOO={diag_abl['elpd_loo']} +/- {diag_abl['elpd_loo_se']} "
        f"vs Physics LOO={diags[best_m1_name]['elpd_loo']} | RMSE={diag_abl['in_sample_rmse_mmhg']}"
    )

    # Compute Ghanbarnia XEN63 vs XEN45 subset RMSE & early trough (t <= 30d) RMSE for Physics vs Ablation
    post_df = data["post_df"]
    gh_mask = (post_df["study_id"] == "GHANBARNIA_2026_41638527").to_numpy()
    early_mask = (post_df["time_day"] <= 30.0).to_numpy()
    y_obs = np.asarray(data["obs_iop"])
    mu_phys = idatas[best_m1_name].posterior["mu_iop"].values.reshape(-1, len(y_obs)).mean(axis=0)
    mu_abl = idata_abl.posterior["mu_iop"].values.reshape(-1, len(y_obs)).mean(axis=0)

    # Mechanistic hypothesis probabilities from M1b (has both rate & ceiling) + Primary model
    post_m1b = idatas["M1b_DualModulation"].posterior
    post_pri = idatas[primary_model_name].posterior

    def _prob_gt0(post_ds, var):
        if var not in post_ds:
            return None
        return round(float(np.mean(post_ds[var].values > 0.0)), 4)

    mechanistic_audit = {
        "primary_model_name": primary_model_name,
        "best_m1_name": best_m1_name,
        "loo_rank1_name": best_overall,
        "mmc_mechanism": {
            "M1b_gamma_k_mmc": diags["M1b_DualModulation"]["posterior_summary"].get("gamma_k_mmc"),
            "M1b_P_gamma_k_gt_0": _prob_gt0(post_m1b, "gamma_k_mmc"),
            "M1b_gamma_r_mmc": diags["M1b_DualModulation"]["posterior_summary"].get("gamma_r_mmc"),
            "M1b_P_gamma_r_gt_0": _prob_gt0(post_m1b, "gamma_r_mmc"),
            "Primary_gamma_r_mmc": diags[primary_model_name]["posterior_summary"].get("gamma_r_mmc"),
            "Primary_P_gamma_r_gt_0": _prob_gt0(post_pri, "gamma_r_mmc"),
            "Primary_gamma_k_mmc": diags[primary_model_name]["posterior_summary"].get("gamma_k_mmc"),
            "Primary_P_gamma_k_gt_0": _prob_gt0(post_pri, "gamma_k_mmc"),
        },
        "route_net_effect": {
            "M1b_eta_r_inj": diags["M1b_DualModulation"]["posterior_summary"].get("eta_r_inj"),
            "M1b_P_eta_r_inj_lt_0": round(float(np.mean(post_m1b["eta_r_inj"].values < 0.0)), 4),
            "M1b_eta_k_inj": diags["M1b_DualModulation"]["posterior_summary"].get("eta_k_inj"),
            "Primary_eta_r_inj": diags[primary_model_name]["posterior_summary"].get("eta_r_inj"),
            "Primary_eta_k_inj": diags[primary_model_name]["posterior_summary"].get("eta_k_inj"),
        },
        "shunt_physics_ablation": {
            "physics_elpd_loo": diags[best_m1_name]["elpd_loo"],
            "ablation_elpd_loo": diag_abl["elpd_loo"],
            "delta_elpd_loo_phys_minus_abl": round(diags[best_m1_name]["elpd_loo"] - diag_abl["elpd_loo"], 3),
            "elpd_diff_se": round(float(cmp_abl["dse"].iloc[1]), 3),
            "physics_rmse_all": diags[best_m1_name]["in_sample_rmse_mmhg"],
            "ablation_rmse_all": diag_abl["in_sample_rmse_mmhg"],
            "physics_rmse_ghanbarnia": round(float(np.sqrt(np.mean((mu_phys[gh_mask] - y_obs[gh_mask]) ** 2))), 3),
            "ablation_rmse_ghanbarnia": round(float(np.sqrt(np.mean((mu_abl[gh_mask] - y_obs[gh_mask]) ** 2))), 3),
            "physics_rmse_early_le30d": round(float(np.sqrt(np.mean((mu_phys[early_mask] - y_obs[early_mask]) ** 2))), 3),
            "ablation_rmse_early_le30d": round(float(np.sqrt(np.mean((mu_abl[early_mask] - y_obs[early_mask]) ** 2))), 3),
            "r_flap_trab_primary": diags[primary_model_name]["posterior_summary"].get("r_flap_trab"),
            "r_migs_equal_ablation": diag_abl["posterior_summary"].get("r_migs_equal"),
            "fixed_r_shunt_benchmarks": {
                "XEN45": round(data["r_xen45"], 4),
                "XEN63": round(data["r_xen63"], 4),
                "PreserFlo": round(data["r_preserflo"], 4),
            },
        },
        "m2_flow_feedback": {
            "alpha_q": diag_m2["posterior_summary"].get("alpha_q"),
            "delta_elpd_m2_minus_best_m1": round(diag_m2["elpd_loo"] - diags[best_m1_name]["elpd_loo"], 3),
        },
    }
    (OUT_DIR / "mechanistic_audit.json").write_text(json.dumps(mechanistic_audit, indent=2), encoding="utf-8")

    # Save model comparison summary
    comp_summary = {
        "primary_model_name": primary_model_name,
        "best_m1_name": best_m1_name,
        "loo_table": cmp_loo.reset_index().rename(columns={"index": "model"}).to_dict(orient="records"),
        "waic_table": cmp_waic.reset_index().rename(columns={"index": "model"}).to_dict(orient="records"),
        "models": diags,
        "ablation_equal_shunt": diag_abl,
    }
    (OUT_DIR / "model_comparison_summary.json").write_text(json.dumps(comp_summary, indent=2), encoding="utf-8")

    # Task 2: Leave-One-Study-Out CV on primary model
    print(f"Running 9-fold LOSO CV on {primary_model_name}...")
    loso_res = run_loso_cv(primary_model_name, primary_fn, data)
    (OUT_DIR / "loso_cv_results.json").write_text(json.dumps(loso_res, indent=2), encoding="utf-8")
    print(f"LOSO CV Complete: overall RMSE={loso_res['overall_loso_rmse_mmhg']} mmHg, Cov90={loso_res['overall_loso_90_coverage']:.2%}")


if __name__ == "__main__":
    main()
