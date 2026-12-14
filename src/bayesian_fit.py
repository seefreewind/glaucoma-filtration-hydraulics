"""Bayesian hierarchical fitting, parameter recovery, identifiability stress test, and M1/M2 comparison.

Uses NumPyro + JAX NUTS sampler with non-centered parameterization to avoid funnel geometry.
Outputs diagnostic plots and summary JSON into outputs/gate1/.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Ensure matplotlib uses a writable cache dir and non-interactive backend
os.environ.setdefault("MPLBACKEND", "Agg")

import arviz as az
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
import seaborn as sns
from numpyro.infer import MCMC, NUTS, Predictive

from src.physics import (
    DEFAULT_BETA_MED,
    DEFAULT_P_EV,
    DEFAULT_P_SUB,
    DEFAULT_Q_IN_0,
    DEFAULT_Q_U,
    compute_baseline_rtm,
    get_device_resistance,
)

# Enable 64-bit precision in JAX for numerical stability and configure 4 CPU host devices
jax.config.update("jax_enable_x64", True)
numpyro.set_host_device_count(4)

PROC_INDEX = {"PreserFlo": 0, "XEN45": 1, "Trab": 2}
MMC_REF = 0.20


def _prepare_postop_arrays(df: pd.DataFrame) -> Dict[str, Any]:
    """Extract arm-level baseline anchors and postoperative long-format arrays."""
    arm_meta = (
        df[df["time_day"] == 0.0]
        .sort_values("arm_id")
        .reset_index(drop=True)
    )
    arm_ids = arm_meta["arm_id"].tolist()
    arm_to_idx = {aid: i for i, aid in enumerate(arm_ids)}

    r_tm_arm = np.array(
        [
            compute_baseline_rtm(row["baseline_iop_mean"], n_med_baseline=row["baseline_meds_mean"])
            for _, row in arm_meta.iterrows()
        ],
        dtype=float,
    )
    proc_idx_arm = np.array([PROC_INDEX[p] for p in arm_meta["procedure"]], dtype=int)
    mmc_arm = arm_meta["mmc_conc_mg_ml"].to_numpy(dtype=float)

    post = df[df["time_day"] > 0.0].copy()
    post["arm_idx"] = post["arm_id"].map(arm_to_idx)
    post = post.sort_values(["arm_idx", "time_day"]).reset_index(drop=True)

    return {
        "n_arms": len(arm_ids),
        "arm_ids": arm_ids,
        "arm_meta": arm_meta,
        "r_tm_arm": jnp.array(r_tm_arm),
        "proc_idx_arm": jnp.array(proc_idx_arm),
        "mmc_arm": jnp.array(mmc_arm),
        "r_xen45": float(get_device_resistance("XEN45")),
        "r_preserflo": float(get_device_resistance("PreserFlo")),
        "obs_arm_idx": jnp.array(post["arm_idx"].to_numpy(dtype=int)),
        "obs_t": jnp.array(post["time_day"].to_numpy(dtype=float)),
        "obs_iop": jnp.array(post["iop_mean"].to_numpy(dtype=float)),
        "obs_se": jnp.array(post["iop_se"].to_numpy(dtype=float)),
        "obs_meds": jnp.array(post["meds_mean"].to_numpy(dtype=float)),
        "post_df": post,
    }


def _jax_qss_iop(r_tm, r_dev, r_bleb, n_med, p_sub=DEFAULT_P_SUB):
    """Differentiable JAX 0D QSS IOP solver."""
    q_net = DEFAULT_Q_IN_0 * jnp.exp(-DEFAULT_BETA_MED * n_med) - DEFAULT_Q_U
    r_surg = r_dev + r_bleb
    return (q_net * r_tm * r_surg + DEFAULT_P_EV * r_surg + p_sub * r_tm) / (r_tm + r_surg)


def model_m1_hierarchical(data: Dict[str, Any], free_p_sub: bool = False):
    """Hierarchical Model M1 with non-centered arm random effects.

    When free_p_sub=False (primary physiological model): P_sub fixed at 2.0 mmHg.
    When free_p_sub=True (identifiability stress test): P_sub, R_bleb_0, R_max, k_fib
    are jointly released with weak priors to audit posterior ridge correlations.
    """
    n_arms = data["n_arms"]

    if not free_p_sub:
        r_bleb_0 = numpyro.sample("r_bleb_0", dist.LogNormal(jnp.log(1.2), 0.5))
        delta_r = numpyro.sample("delta_r", dist.LogNormal(jnp.log(10.0), 0.5))
        r_flap_trab = numpyro.sample("r_flap_trab", dist.LogNormal(jnp.log(1.1), 0.5))
        log_k_ref = numpyro.sample("log_k_ref", dist.Normal(jnp.log(0.015), 1.0))
        gamma_mmc = numpyro.sample("gamma_mmc", dist.Normal(2.0, 1.5))
        delta_xen45 = numpyro.sample("delta_XEN45", dist.Normal(0.0, 1.0))
        delta_trab = numpyro.sample("delta_Trab", dist.Normal(0.0, 1.0))
        tau_arm = numpyro.sample("tau_arm", dist.HalfNormal(0.5))
        sigma_res = numpyro.sample("sigma_res", dist.HalfNormal(0.5))
        p_sub = DEFAULT_P_SUB
    else:
        # Broad/weak priors for identifiability stress test
        p_sub = numpyro.sample("p_sub", dist.Uniform(0.0, 8.5))
        r_bleb_0 = numpyro.sample("r_bleb_0", dist.Uniform(0.05, 8.0))
        delta_r = numpyro.sample("delta_r", dist.Uniform(1.0, 30.0))
        r_flap_trab = numpyro.sample("r_flap_trab", dist.Uniform(0.05, 8.0))
        log_k_ref = numpyro.sample("log_k_ref", dist.Normal(jnp.log(0.015), 2.0))
        gamma_mmc = numpyro.sample("gamma_mmc", dist.Normal(0.0, 3.0))
        delta_xen45 = numpyro.sample("delta_XEN45", dist.Normal(0.0, 2.0))
        delta_trab = numpyro.sample("delta_Trab", dist.Normal(0.0, 2.0))
        tau_arm = numpyro.sample("tau_arm", dist.HalfNormal(1.0))
        sigma_res = numpyro.sample("sigma_res", dist.HalfNormal(1.0))

    r_max = numpyro.deterministic("r_max", r_bleb_0 + delta_r)
    k_fib_ref = numpyro.deterministic("k_fib_ref", jnp.exp(log_k_ref))
    k_fib_0 = numpyro.deterministic("k_fib_0", k_fib_ref * jnp.exp(gamma_mmc * MMC_REF))

    # Non-centered parameterization for arm-level random effects
    z_arm = numpyro.sample("z_arm", dist.Normal(0.0, 1.0).expand([n_arms]))
    u_arm = numpyro.deterministic("u_arm", tau_arm * z_arm)

    proc_offsets = jnp.array([0.0, delta_xen45, delta_trab])
    r_dev_table = jnp.array([data["r_preserflo"], data["r_xen45"], r_flap_trab])

    log_k_arm = (
        log_k_ref
        - gamma_mmc * (data["mmc_arm"] - MMC_REF)
        + proc_offsets[data["proc_idx_arm"]]
        + u_arm
    )
    k_arm = jnp.exp(log_k_arm)
    r_dev_arm = r_dev_table[data["proc_idx_arm"]]

    arm_idx = data["obs_arm_idx"]
    t_obs = data["obs_t"]
    r_bleb_t = r_max - (r_max - r_bleb_0) * jnp.exp(-k_arm[arm_idx] * t_obs)

    mu_iop = _jax_qss_iop(
        r_tm=data["r_tm_arm"][arm_idx],
        r_dev=r_dev_arm[arm_idx],
        r_bleb=r_bleb_t,
        n_med=data["obs_meds"],
        p_sub=p_sub,
    )
    numpyro.deterministic("mu_iop", mu_iop)

    obs_scale = jnp.sqrt(data["obs_se"] ** 2 + sigma_res ** 2)
    numpyro.sample("iop_obs", dist.Normal(mu_iop, obs_scale), obs=data["obs_iop"])


def _jax_integrate_m2_arm(
    t_grid: jnp.ndarray,
    r_tm: jnp.ndarray,
    r_dev: jnp.ndarray,
    r_bleb_0: jnp.ndarray,
    r_max: jnp.ndarray,
    k_fib: jnp.ndarray,
    alpha_q: jnp.ndarray,
    meds_grid: jnp.ndarray,
    q_50: float = 1.0,
    hill_n: float = 2.0,
) -> jnp.ndarray:
    """Unconditionally stable 2nd-order exponential-midpoint integrator for Model M2.

    For dR/dt = lam(R, t) * (R_max - R) with lam(R, t) >= 0, each step preserves
    R_bleb_0 <= R(t) <= R_max without explicit-RK4 stiffness blow-up, and is exact at alpha_q = 0.
    """

    def rate_fn(r_b, n_med):
        r_b_pos = jnp.clip(r_b, 0.0, r_max)
        iop = _jax_qss_iop(r_tm, r_dev, r_b_pos, n_med, p_sub=DEFAULT_P_SUB)
        q_b = jnp.maximum((iop - DEFAULT_P_SUB) / (r_dev + r_b_pos + 1e-9), 0.0)
        q_stim = (q_b ** hill_n) / (q_50 ** hill_n + q_b ** hill_n)
        return k_fib * (1.0 + alpha_q * q_stim)

    def step(r_b, inputs):
        dt, m0, m1 = inputs
        m_mid = 0.5 * (m0 + m1)
        lam0 = rate_fn(r_b, m0)
        r_mid = r_max - (r_max - r_b) * jnp.exp(-0.5 * dt * lam0)
        lam_mid = rate_fn(r_mid, m_mid)
        r_next = r_max - (r_max - r_b) * jnp.exp(-dt * lam_mid)
        return r_next, r_next

    dts = jnp.diff(t_grid)
    m0s = meds_grid[:-1]
    m1s = meds_grid[1:]
    _, r_hist = jax.lax.scan(step, r_bleb_0, (dts, m0s, m1s))
    return jnp.concatenate([jnp.array([r_bleb_0]), r_hist])


def _build_m2_grid_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """Precompute dense time grid and interpolated medication schedules per arm for JAX RK4."""
    # Dense grid hitting every clinical visit node exactly
    visit_nodes = np.array([0.0, 1.0, 7.0, 30.0, 90.0, 180.0, 365.0, 730.0])
    segments = [
        np.linspace(visit_nodes[i], visit_nodes[i + 1], 10, endpoint=False)
        for i in range(len(visit_nodes) - 1)
    ]
    t_grid = np.concatenate(segments + [[visit_nodes[-1]]])
    visit_indices = np.array([int(np.argmin(np.abs(t_grid - v))) for v in visit_nodes[1:]], dtype=int)

    n_arms = data["n_arms"]
    post_df = data["post_df"]
    meds_grid_all = np.zeros((n_arms, len(t_grid)), dtype=float)
    for a in range(n_arms):
        sub = post_df[post_df["arm_idx"] == a].sort_values("time_day")
        t_arm = np.concatenate([[0.0], sub["time_day"].to_numpy(dtype=float)])
        m_arm = np.concatenate([[0.0], sub["meds_mean"].to_numpy(dtype=float)])
        meds_grid_all[a] = np.interp(t_grid, t_arm, m_arm)

    out = dict(data)
    out["m2_t_grid"] = jnp.array(t_grid)
    out["m2_visit_indices"] = jnp.array(visit_indices)
    out["m2_meds_grid"] = jnp.array(meds_grid_all)
    return out


def model_m2_hierarchical(data: Dict[str, Any]):
    """Hierarchical Model M2 (flow-stimulated coupled feedback) in NumPyro."""
    n_arms = data["n_arms"]

    r_bleb_0 = numpyro.sample("r_bleb_0", dist.LogNormal(jnp.log(1.2), 0.5))
    delta_r = numpyro.sample("delta_r", dist.LogNormal(jnp.log(10.0), 0.5))
    r_flap_trab = numpyro.sample("r_flap_trab", dist.LogNormal(jnp.log(1.1), 0.5))
    log_k_ref = numpyro.sample("log_k_ref", dist.Normal(jnp.log(0.015), 1.0))
    gamma_mmc = numpyro.sample("gamma_mmc", dist.Normal(2.0, 1.5))
    delta_xen45 = numpyro.sample("delta_XEN45", dist.Normal(0.0, 1.0))
    delta_trab = numpyro.sample("delta_Trab", dist.Normal(0.0, 1.0))
    alpha_q = numpyro.sample("alpha_q", dist.HalfNormal(3.0))
    tau_arm = numpyro.sample("tau_arm", dist.HalfNormal(0.5))
    sigma_res = numpyro.sample("sigma_res", dist.HalfNormal(0.5))

    r_max = numpyro.deterministic("r_max", r_bleb_0 + delta_r)
    k_fib_ref = numpyro.deterministic("k_fib_ref", jnp.exp(log_k_ref))
    k_fib_0 = numpyro.deterministic("k_fib_0", k_fib_ref * jnp.exp(gamma_mmc * MMC_REF))

    z_arm = numpyro.sample("z_arm", dist.Normal(0.0, 1.0).expand([n_arms]))
    u_arm = numpyro.deterministic("u_arm", tau_arm * z_arm)

    proc_offsets = jnp.array([0.0, delta_xen45, delta_trab])
    r_dev_table = jnp.array([data["r_preserflo"], data["r_xen45"], r_flap_trab])

    k_arm = jnp.exp(
        log_k_ref
        - gamma_mmc * (data["mmc_arm"] - MMC_REF)
        + proc_offsets[data["proc_idx_arm"]]
        + u_arm
    )
    r_dev_arm = r_dev_table[data["proc_idx_arm"]]

    # Vectorize RK4 ODE across all 12 arms
    r_bleb_all = jax.vmap(
        lambda rtm, rdev, k, mg: _jax_integrate_m2_arm(
            data["m2_t_grid"], rtm, rdev, r_bleb_0, r_max, k, alpha_q, mg
        )
    )(data["r_tm_arm"], r_dev_arm, k_arm, data["m2_meds_grid"])

    # Extract predicted R_bleb at the 7 postoperative clinical visit indices per arm
    r_bleb_visits = r_bleb_all[:, data["m2_visit_indices"]].reshape(-1)

    arm_idx = data["obs_arm_idx"]
    mu_iop = _jax_qss_iop(
        r_tm=data["r_tm_arm"][arm_idx],
        r_dev=r_dev_arm[arm_idx],
        r_bleb=r_bleb_visits,
        n_med=data["obs_meds"],
        p_sub=DEFAULT_P_SUB,
    )
    numpyro.deterministic("mu_iop", mu_iop)

    obs_scale = jnp.sqrt(data["obs_se"] ** 2 + sigma_res ** 2)
    numpyro.sample("iop_obs", dist.Normal(mu_iop, obs_scale), obs=data["obs_iop"])


def run_mcmc(
    model_fn,
    data: Dict[str, Any],
    num_warmup: int = 1000,
    num_samples: int = 1000,
    num_chains: int = 4,
    seed: int = 0,
    target_accept_prob: float = 0.90,
    model_kwargs: Dict[str, Any] | None = None,
) -> Tuple[MCMC, az.InferenceData, float]:
    """Run NUTS MCMC and convert to ArviZ InferenceData with log-likelihood."""
    kwargs = model_kwargs or {}
    kernel = NUTS(model_fn, target_accept_prob=target_accept_prob, max_tree_depth=10)
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method="parallel",
        progress_bar=False,
    )
    t0 = time.perf_counter()
    mcmc.run(jax.random.PRNGKey(seed), data=data, **kwargs)
    elapsed = time.perf_counter() - t0
    idata = az.from_numpyro(mcmc)
    return mcmc, idata, elapsed


def summarize_diagnostics(
    idata: az.InferenceData,
    var_names: List[str],
    truth_map: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    """Compute R-hat, Bulk/Tail ESS, divergences, and 90% HDI coverage."""
    summary_df = az.summary(idata, var_names=var_names, hdi_prob=0.90)
    divergences = int(idata.sample_stats["diverging"].values.sum())

    rows = []
    for v in var_names:
        s = summary_df.loc[v]
        rec: Dict[str, Any] = {
            "param": v,
            "mean": float(s["mean"]),
            "sd": float(s["sd"]),
            "hdi_5%": float(s["hdi_5%"]),
            "hdi_95%": float(s["hdi_95%"]),
            "r_hat": float(s["r_hat"]),
            "ess_bulk": float(s["ess_bulk"]),
            "ess_tail": float(s["ess_tail"]),
        }
        if truth_map is not None and v in truth_map:
            tv = float(truth_map[v])
            rec["truth"] = tv
            rec["bias"] = float(s["mean"]) - tv
            rec["covered_90"] = bool(rec["hdi_5%"] <= tv <= rec["hdi_95%"])
        rows.append(rec)

    return {
        "divergences": divergences,
        "max_rhat": float(summary_df["r_hat"].max()),
        "min_ess_bulk": float(summary_df["ess_bulk"].min()),
        "min_ess_tail": float(summary_df["ess_tail"].min()),
        "params": rows,
    }


def plot_parameter_recovery(diag_rows: List[Dict[str, Any]], out_path: Path):
    """Plot parameter recovery (standardized z-error & truth vs posterior 90% HDI)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: forest plot of standardized recovery (posterior - truth) / posterior_sd
    labels = [r["param"] for r in diag_rows]
    z_mean = [(r["mean"] - r["truth"]) / r["sd"] for r in diag_rows]
    z_lo = [(r["hdi_5%"] - r["truth"]) / r["sd"] for r in diag_rows]
    z_hi = [(r["hdi_95%"] - r["truth"]) / r["sd"] for r in diag_rows]
    y_pos = np.arange(len(labels))

    ax = axes[0]
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.2, label="Ground Truth (0 SD)")
    ax.axvspan(-1.645, 1.645, color="#e0f2fe", alpha=0.6, label="Nominal 90% Interval")
    for i in range(len(labels)):
        color = "#0f766e" if diag_rows[i]["covered_90"] else "#dc2626"
        ax.plot([z_lo[i], z_hi[i]], [y_pos[i], y_pos[i]], color=color, linewidth=2.4)
        ax.scatter([z_mean[i]], [y_pos[i]], color=color, s=45, zorder=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Standardized Error: (Posterior - Truth) / Posterior SD")
    ax.set_title("A. Hierarchical M1 Parameter Recovery (90% HDI)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", alpha=0.3)

    # Right: scatter of truth vs posterior mean (excluding very small k_fib scale via log/linear split or normalized)
    ax2 = axes[1]
    truths = np.array([r["truth"] for r in diag_rows])
    means = np.array([r["mean"] for r in diag_rows])
    # Plot signed relative/absolute values on symlog scale so all scales are visible
    ax2.scatter(truths, means, c=["#0f766e" if r["covered_90"] else "#dc2626" for r in diag_rows], s=55, zorder=4)
    for r in diag_rows:
        ax2.annotate(r["param"], (r["truth"], r["mean"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    lo = min(truths.min(), means.min()) - 0.5
    hi = max(truths.max(), means.max()) + 0.5
    ax2.plot([lo, hi], [lo, hi], color="#475569", linestyle="--", linewidth=1.1, label="Identity (y = x)")
    ax2.set_xlabel("Ground Truth Value")
    ax2.set_ylabel("Posterior Mean")
    ax2.set_title("B. Ground Truth vs Posterior Mean")
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_trajectories(df: pd.DataFrame, idata: az.InferenceData, data: Dict[str, Any], out_path: Path):
    """Plot 12-arm longitudinal IOP trajectory fits (observed mean +- SE vs posterior 90% CrI)."""
    mu_samples = idata.posterior["mu_iop"].values.reshape(-1, len(data["post_df"]))
    mu_mean = mu_samples.mean(axis=0)
    mu_lo = np.percentile(mu_samples, 5, axis=0)
    mu_hi = np.percentile(mu_samples, 95, axis=0)

    post_df = data["post_df"].copy()
    post_df["pred_mean"] = mu_mean
    post_df["pred_lo"] = mu_lo
    post_df["pred_hi"] = mu_hi

    fig, axes = plt.subplots(3, 4, figsize=(15, 9.5), sharex=True, sharey=True)
    axes_flat = axes.ravel()

    for idx, aid in enumerate(data["arm_ids"]):
        ax = axes_flat[idx]
        arm_full = df[df["arm_id"] == aid].sort_values("time_day")
        arm_post = post_df[post_df["arm_id"] == aid].sort_values("time_day")
        proc = arm_full["procedure"].iloc[0]
        mmc = arm_full["mmc_conc_mg_ml"].iloc[0]

        # Plot on sqrt(time) or log1p(time) x-axis for clarity of early post-op + 2-year tail
        x_obs = np.log1p(arm_full["time_day"].to_numpy())
        x_post = np.log1p(arm_post["time_day"].to_numpy())

        ax.fill_between(x_post, arm_post["pred_lo"], arm_post["pred_hi"], color="#0284c7", alpha=0.25, label="90% CrI")
        ax.plot(x_post, arm_post["pred_mean"], color="#0369a1", linewidth=2.0, label="Posterior Mean")
        ax.plot(x_obs[1:], arm_full["iop_mean_true"].to_numpy()[1:], color="#16a34a", linestyle=":", linewidth=1.6, label="True Curve")
        ax.errorbar(
            x_obs,
            arm_full["iop_mean"],
            yerr=arm_full["iop_se"],
            fmt="o",
            color="#1e293b",
            markersize=4,
            capsize=2.5,
            linewidth=1.0,
            label="Synthetic Obs +- SE",
        )
        ax.set_title(f"{aid.replace('synthetic_', '')}: {proc} ({mmc:.1f} MMC)", fontsize=9.5)
        ax.grid(alpha=0.25)

    xticks = np.log1p([0, 1, 7, 30, 90, 180, 365, 730])
    xticklabels = ["0", "1", "7", "30", "90", "180", "365", "730"]
    for ax in axes[-1, :]:
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels, fontsize=8, rotation=35)
        ax.set_xlabel("Follow-up Time (days)")
    for ax in axes[:, 0]:
        ax.set_ylabel("IOP (mmHg)")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("Gate 1 Synthetic Multi-Arm Longitudinal IOP Trajectory Recovery (Model M1)", y=1.04, fontsize=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_trace_and_rank(idata: az.InferenceData, var_names: List[str], out_trace: Path, out_rank: Path):
    """Save ArviZ trace plot and rank plot for MCMC convergence diagnostics."""
    axes_trace = az.plot_trace(idata, var_names=var_names, compact=True, figsize=(12, 2.0 * len(var_names)))
    fig_trace = axes_trace.ravel()[0].figure
    fig_trace.suptitle("Model M1 MCMC Trace & Posterior Density", y=1.01, fontsize=12)
    fig_trace.savefig(out_trace, dpi=160, bbox_inches="tight")
    plt.close(fig_trace)

    axes_rank = az.plot_rank(idata, var_names=var_names, figsize=(12, 1.8 * ((len(var_names) + 2) // 3)))
    fig_rank = axes_rank.ravel()[0].figure
    fig_rank.suptitle("Model M1 MCMC Rank Plots (4 Chains)", y=1.02, fontsize=12)
    fig_rank.savefig(out_rank, dpi=160, bbox_inches="tight")
    plt.close(fig_rank)


def plot_correlation_and_pair(
    idata_primary: az.InferenceData,
    idata_stress: az.InferenceData,
    out_corr: Path,
    out_pair: Path,
) -> Dict[str, Any]:
    """Compare posterior correlation matrices between primary (anchored) and stress test (free P_sub)."""
    vars_primary = ["r_bleb_0", "r_max", "r_flap_trab", "k_fib_ref", "gamma_mmc", "delta_XEN45", "delta_Trab", "tau_arm"]
    vars_stress = ["p_sub", "r_bleb_0", "r_max", "r_flap_trab", "k_fib_ref", "gamma_mmc", "delta_XEN45", "delta_Trab", "tau_arm"]

    df_p = idata_primary.posterior[vars_primary].to_dataframe().reset_index(drop=True)
    df_s = idata_stress.posterior[vars_stress].to_dataframe().reset_index(drop=True)

    corr_p = df_p.corr()
    corr_s = df_s.corr()

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
    sns.heatmap(corr_p, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=axes[0], annot_kws={"size": 8})
    axes[0].set_title("A. Primary Model (Physiology-Anchored P_sub = 2.0 mmHg)")
    sns.heatmap(corr_s, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=axes[1], annot_kws={"size": 8})
    axes[1].set_title("B. Identifiability Stress Test (Free P_sub, R_bleb0, R_max, k_fib)")
    plt.tight_layout()
    fig.savefig(out_corr, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Pair plot for key coupled structural parameters in stress test
    pair_vars = ["p_sub", "r_bleb_0", "r_flap_trab", "r_max", "k_fib_ref"]
    axes_pair = az.plot_pair(
        idata_stress,
        var_names=pair_vars,
        kind="kde",
        marginals=True,
        figsize=(10, 10),
    )
    fig_pair = axes_pair.ravel()[0].figure
    fig_pair.suptitle("Identifiability Stress Test Pair Plot (Ridge Coupling with Free P_sub)", y=1.01, fontsize=12)
    fig_pair.savefig(out_pair, dpi=160, bbox_inches="tight")
    plt.close(fig_pair)

    return {
        "primary_corr": corr_p.round(3).to_dict(),
        "stress_corr": corr_s.round(3).to_dict(),
        "key_stress_correlations": {
            "corr(p_sub, r_bleb_0)": float(corr_s.loc["p_sub", "r_bleb_0"]),
            "corr(p_sub, r_flap_trab)": float(corr_s.loc["p_sub", "r_flap_trab"]),
            "corr(p_sub, r_max)": float(corr_s.loc["p_sub", "r_max"]),
            "corr(r_bleb_0, r_flap_trab)": float(corr_s.loc["r_bleb_0", "r_flap_trab"]),
            "corr(r_max, k_fib_ref)": float(corr_s.loc["r_max", "k_fib_ref"]),
        },
        "sd_inflation_ratio": {
            v: float(df_s[v].std() / df_p[v].std()) for v in vars_primary
        },
    }


def run_gate1_bayesian_audit(
    m1_csv: Path | str = "data/synthetic/synthetic_m1_12arms.csv",
    m1_truth_json: Path | str = "data/synthetic/synthetic_m1_ground_truth.json",
    m2_csv: Path | str = "data/synthetic/synthetic_m2_12arms.csv",
    output_dir: Path | str = "outputs/gate1",
) -> Dict[str, Any]:
    """Execute full Gate 1 Bayesian recovery, stress test, and M1 vs M2 model comparison."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_m1 = pd.read_csv(m1_csv)
    truth_m1 = json.loads(Path(m1_truth_json).read_text(encoding="utf-8"))
    sp_truth = truth_m1["ground_truth_global"]["structural_params"]
    data_m1 = _prepare_postop_arrays(df_m1)

    core_vars = [
        "r_bleb_0",
        "r_max",
        "r_flap_trab",
        "k_fib_ref",
        "k_fib_0",
        "gamma_mmc",
        "delta_XEN45",
        "delta_Trab",
        "tau_arm",
        "sigma_res",
    ]

    # 1. Primary hierarchical M1 parameter recovery (4 chains, 1000 warmup + 1000 sampling)
    print("[1/3] Running primary hierarchical Model M1 parameter recovery (4x[1000+1000])...")
    _, idata_primary, elapsed_primary = run_mcmc(
        model_m1_hierarchical,
        data=data_m1,
        num_warmup=1000,
        num_samples=1000,
        num_chains=4,
        seed=101,
        target_accept_prob=0.90,
        model_kwargs={"free_p_sub": False},
    )
    diag_primary = summarize_diagnostics(idata_primary, var_names=core_vars, truth_map=sp_truth)
    diag_primary["elapsed_sec"] = round(elapsed_primary, 2)

    # 2. Unidentifiability stress test (free P_sub, R_bleb_0, R_max, k_fib)
    print("[2/3] Running unidentifiability stress test (free P_sub + broad priors)...")
    _, idata_stress, elapsed_stress = run_mcmc(
        model_m1_hierarchical,
        data=data_m1,
        num_warmup=1000,
        num_samples=1000,
        num_chains=4,
        seed=202,
        target_accept_prob=0.92,
        model_kwargs={"free_p_sub": True},
    )
    stress_vars = ["p_sub"] + core_vars
    stress_truth = dict(sp_truth, p_sub=DEFAULT_P_SUB)
    diag_stress = summarize_diagnostics(idata_stress, var_names=stress_vars, truth_map=stress_truth)
    diag_stress["elapsed_sec"] = round(elapsed_stress, 2)

    # 3. M1 vs M2 information criterion discriminability check on M2-generated synthetic data
    print("[3/3] Running M1 vs M2 discriminability check (PSIS-LOO / WAIC on M2 synthetic data)...")
    df_m2 = pd.read_csv(m2_csv)
    data_m2 = _build_m2_grid_data(_prepare_postop_arrays(df_m2))
    _, idata_m1_on_m2, t_m1_on_m2 = run_mcmc(
        model_m1_hierarchical,
        data=data_m2,
        num_warmup=800,
        num_samples=800,
        num_chains=4,
        seed=301,
        target_accept_prob=0.90,
        model_kwargs={"free_p_sub": False},
    )
    _, idata_m2_on_m2, t_m2_on_m2 = run_mcmc(
        model_m2_hierarchical,
        data=data_m2,
        num_warmup=800,
        num_samples=800,
        num_chains=4,
        seed=302,
        target_accept_prob=0.90,
    )
    loo_comp = az.compare({"M1": idata_m1_on_m2, "M2": idata_m2_on_m2}, ic="loo")
    waic_comp = az.compare({"M1": idata_m1_on_m2, "M2": idata_m2_on_m2}, ic="waic")
    alpha_q_post = az.summary(idata_m2_on_m2, var_names=["alpha_q"], hdi_prob=0.90).loc["alpha_q"].to_dict()

    # Generate diagnostic plots
    plot_parameter_recovery(diag_primary["params"], out_dir / "parameter_recovery.png")
    plot_trajectories(df_m1, idata_primary, data_m1, out_dir / "trajectory_fits.png")
    plot_trace_and_rank(
        idata_primary,
        var_names=["r_bleb_0", "r_max", "r_flap_trab", "k_fib_ref", "gamma_mmc", "delta_XEN45", "delta_Trab", "tau_arm"],
        out_trace=out_dir / "trace_plot.png",
        out_rank=out_dir / "rank_plot.png",
    )
    corr_summary = plot_correlation_and_pair(
        idata_primary,
        idata_stress,
        out_corr=out_dir / "correlation_heatmap.png",
        out_pair=out_dir / "stress_pair_plot.png",
    )

    results = {
        "primary_m1_recovery": diag_primary,
        "stress_test_free_psub": diag_stress,
        "correlation_audit": corr_summary,
        "m1_vs_m2_discriminability": {
            "m1_elapsed_sec": round(t_m1_on_m2, 2),
            "m2_elapsed_sec": round(t_m2_on_m2, 2),
            "alpha_q_posterior_on_m2_data": {k: float(v) for k, v in alpha_q_post.items()},
            "loo_compare": loo_comp.round(3).to_dict(orient="index"),
            "waic_compare": waic_comp.round(3).to_dict(orient="index"),
        },
    }

    summary_path = out_dir / "gate1_bayesian_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved Gate 1 Bayesian audit summary to {summary_path}")
    return results


if __name__ == "__main__":
    run_gate1_bayesian_audit()
