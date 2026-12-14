"""Synthetic identifiability pre-registration check for Model M1b vs M1a (Gate 2A Task 5).

Tests whether a 16-arm multi-device synthetic cohort with explicit within-procedure MMC dose
and route (Sponge vs Injection) contrast cleanly identifies:
  - Rate modulation (gamma_k_sponge, eta_k_inj, delta_k_proc)
  - Asymptotic scar ceiling modulation (gamma_r_sponge, eta_r_inj, delta_r_proc)
with zero divergences and clear PSIS-LOO/WAIC discrimination over M1a.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLBACKEND", "Agg")

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS

from src.fibrosis_models import compute_m1b_arm_params, simulate_m1_trajectory
from src.physics import (
    DEFAULT_BETA_MED,
    DEFAULT_P_EV,
    DEFAULT_P_SUB,
    DEFAULT_Q_IN_0,
    DEFAULT_Q_U,
    compute_baseline_rtm,
    get_device_resistance,
)

jax.config.update("jax_enable_x64", True)
numpyro.set_host_device_count(4)

FOLLOWUP_DAYS = np.array([0.0, 1.0, 7.0, 30.0, 90.0, 180.0, 365.0, 730.0], dtype=float)
PROC_IDX = {"PreserFlo": 0, "XEN45": 1, "XEN63": 2, "Trab": 3}
MMC_REF = 0.20

M1B_TRUTH: Dict[str, float] = {
    "r_bleb_0": 1.15,
    "delta_r_ref": 10.50,
    "r_flap_trab": 1.05,
    "k_fib_ref": 0.016,
    "gamma_k_sponge": 1.80,
    "eta_k_inj": -0.25,
    "delta_k_XEN45": 0.40,
    "delta_k_XEN63": 0.15,
    "delta_k_Trab": -0.30,
    "gamma_r_sponge": 1.25,   # higher sponge MMC lowers final fibrotic ceiling R_max
    "eta_r_inj": -0.18,       # subconjunctival injection lowers ceiling slightly vs sponge
    "delta_r_XEN45": 0.12,
    "delta_r_XEN63": 0.05,
    "delta_r_Trab": -0.15,
    "tau_arm": 0.18,
    "sigma_res": 0.18,
}

# 16 synthetic arms with explicit dose & route contrasts
DESIGN_16 = [
    # PreserFlo Sponge 0.2 vs 0.4
    ("PreserFlo", 0.20, 0, 100, 22.0, 2.8),
    ("PreserFlo", 0.20, 0, 120, 23.1, 3.0),
    ("PreserFlo", 0.40, 0, 110, 22.6, 2.7),
    ("PreserFlo", 0.40, 0, 130, 23.8, 3.1),
    # XEN45 Injection (standard) + 1 XEN45 Sponge arm
    ("XEN45", 0.20, 1, 90, 22.2, 2.8),
    ("XEN45", 0.20, 1, 115, 23.5, 3.0),
    ("XEN45", 0.20, 0, 85, 21.9, 2.6),
    # XEN63 Injection
    ("XEN63", 0.20, 1, 80, 22.8, 2.7),
    ("XEN63", 0.20, 1, 95, 23.4, 2.9),
    # Trabeculectomy Sponge 0.2 vs 0.4 AND Trab Injection (breaks route/procedure collinearity!)
    ("Trab", 0.20, 0, 110, 22.5, 3.0),
    ("Trab", 0.20, 0, 95, 21.8, 2.7),
    ("Trab", 0.40, 0, 125, 23.9, 3.1),
    ("Trab", 0.40, 0, 105, 22.7, 2.9),
    ("Trab", 0.20, 1, 100, 23.0, 2.8),
    ("Trab", 0.20, 1, 115, 22.3, 2.9),
    ("PreserFlo", 0.20, 1, 85, 22.4, 2.8),
]


def _generate_m1b_synthetic(seed: int = 20260415) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    tr = M1B_TRUTH
    dk_map = {"PreserFlo": 0.0, "XEN45": tr["delta_k_XEN45"], "XEN63": tr["delta_k_XEN63"], "Trab": tr["delta_k_Trab"]}
    dr_map = {"PreserFlo": 0.0, "XEN45": tr["delta_r_XEN45"], "XEN63": tr["delta_r_XEN63"], "Trab": tr["delta_r_Trab"]}

    u_raw = rng.normal(0.0, tr["tau_arm"], size=len(DESIGN_16))
    u_arms = u_raw - np.mean(u_raw)

    r_tm_arm, proc_arm, mmc_arm, inj_arm = [], [], [], []
    obs_arm, obs_t, obs_iop, obs_se, obs_meds = [], [], [], [], []

    for idx, (proc, mmc, is_inj, n_base, iop_base, meds_base) in enumerate(DESIGN_16):
        r_dev = get_device_resistance(proc, r_flap=tr["r_flap_trab"] if proc == "Trab" else None)
        r_tm = float(compute_baseline_rtm(iop_base, n_med_baseline=meds_base))
        p_arm = compute_m1b_arm_params(
            r_bleb_0=tr["r_bleb_0"],
            delta_r_ref=tr["delta_r_ref"],
            k_fib_ref=tr["k_fib_ref"],
            mmc_conc_mg_ml=mmc,
            is_injection=is_inj,
            gamma_k_sponge=tr["gamma_k_sponge"],
            eta_k_inj=tr["eta_k_inj"],
            delta_k_proc=dk_map[proc],
            gamma_r_sponge=tr["gamma_r_sponge"],
            eta_r_inj=tr["eta_r_inj"],
            delta_r_proc=dr_map[proc],
            arm_random_effect=float(u_arms[idx]),
            mmc_ref_mg_ml=MMC_REF,
        )
        post_days = FOLLOWUP_DAYS[1:]
        post_meds = np.array([0.0, 0.0, 0.05, 0.15, 0.30, 0.50, 0.70]) * rng.uniform(0.85, 1.15)
        sim = simulate_m1_trajectory(
            t_days=post_days,
            r_tm=r_tm,
            r_dev=r_dev,
            r_bleb_0=tr["r_bleb_0"],
            r_max=p_arm["r_max"],
            k_fib=p_arm["k_fib"],
            n_med=post_meds,
        )
        n_t = np.maximum(25, np.round(n_base * np.array([0.99, 0.98, 0.96, 0.93, 0.90, 0.86, 0.80])).astype(int))
        se_t = rng.uniform(3.2, 4.2, size=len(post_days)) / np.sqrt(n_t)
        y_t = sim["iop"] + rng.normal(0.0, np.sqrt(se_t ** 2 + tr["sigma_res"] ** 2))

        r_tm_arm.append(r_tm)
        proc_arm.append(PROC_IDX[proc])
        mmc_arm.append(mmc)
        inj_arm.append(is_inj)
        for j in range(len(post_days)):
            obs_arm.append(idx)
            obs_t.append(post_days[j])
            obs_iop.append(y_t[j])
            obs_se.append(se_t[j])
            obs_meds.append(post_meds[j])

    return {
        "n_arms": len(DESIGN_16),
        "r_tm_arm": jnp.array(r_tm_arm),
        "proc_idx_arm": jnp.array(proc_arm),
        "mmc_arm": jnp.array(mmc_arm),
        "is_inj_arm": jnp.array(inj_arm, dtype=jnp.float64),
        "r_dev_fixed": jnp.array([
            get_device_resistance("PreserFlo"),
            get_device_resistance("XEN45"),
            get_device_resistance("XEN63"),
        ]),
        "obs_arm_idx": jnp.array(obs_arm),
        "obs_t": jnp.array(obs_t),
        "obs_iop": jnp.array(obs_iop),
        "obs_se": jnp.array(obs_se),
        "obs_meds": jnp.array(obs_meds),
    }


def _jax_qss_iop(r_tm, r_dev, r_bleb, n_med):
    q_net = DEFAULT_Q_IN_0 * jnp.exp(-DEFAULT_BETA_MED * n_med) - DEFAULT_Q_U
    r_surg = r_dev + r_bleb
    return (q_net * r_tm * r_surg + DEFAULT_P_EV * r_surg + DEFAULT_P_SUB * r_tm) / (r_tm + r_surg)


def _model_m1_unified(data: Dict[str, Any], modulate_rmax: bool = True):
    n_arms = data["n_arms"]
    r_bleb_0 = numpyro.sample("r_bleb_0", dist.LogNormal(jnp.log(1.2), 0.4))
    delta_r_ref = numpyro.sample("delta_r_ref", dist.LogNormal(jnp.log(10.0), 0.4))
    r_flap_trab = numpyro.sample("r_flap_trab", dist.LogNormal(jnp.log(1.1), 0.4))
    log_k_ref = numpyro.sample("log_k_ref", dist.Normal(jnp.log(0.015), 1.0))

    gamma_k_sponge = numpyro.sample("gamma_k_sponge", dist.Normal(1.5, 1.5))
    eta_k_inj = numpyro.sample("eta_k_inj", dist.Normal(0.0, 1.0))
    delta_k_xen45 = numpyro.sample("delta_k_XEN45", dist.Normal(0.0, 1.0))
    delta_k_xen63 = numpyro.sample("delta_k_XEN63", dist.Normal(0.0, 1.0))
    delta_k_trab = numpyro.sample("delta_k_Trab", dist.Normal(0.0, 1.0))

    tau_arm = numpyro.sample("tau_arm", dist.HalfNormal(0.5))
    sigma_res = numpyro.sample("sigma_res", dist.HalfNormal(0.5))
    z_arm = numpyro.sample("z_arm", dist.Normal(0.0, 1.0).expand([n_arms]))
    u_arm = tau_arm * z_arm

    is_inj = data["is_inj_arm"]
    is_sponge = 1.0 - is_inj
    c_cent = data["mmc_arm"] - MMC_REF

    dk_vec = jnp.array([0.0, delta_k_xen45, delta_k_xen63, delta_k_trab])
    k_fib_ref = numpyro.deterministic("k_fib_ref", jnp.exp(log_k_ref))
    k_arm = jnp.exp(
        log_k_ref
        - gamma_k_sponge * c_cent * is_sponge
        + eta_k_inj * is_inj
        + dk_vec[data["proc_idx_arm"]]
        + u_arm
    )

    if modulate_rmax:
        gamma_r_sponge = numpyro.sample("gamma_r_sponge", dist.Normal(0.0, 1.5))
        eta_r_inj = numpyro.sample("eta_r_inj", dist.Normal(0.0, 1.0))
        delta_r_xen45 = numpyro.sample("delta_r_XEN45", dist.Normal(0.0, 1.0))
        delta_r_xen63 = numpyro.sample("delta_r_XEN63", dist.Normal(0.0, 1.0))
        delta_r_trab = numpyro.sample("delta_r_Trab", dist.Normal(0.0, 1.0))
        dr_vec = jnp.array([0.0, delta_r_xen45, delta_r_xen63, delta_r_trab])
        delta_r_arm = delta_r_ref * jnp.exp(
            -gamma_r_sponge * c_cent * is_sponge + eta_r_inj * is_inj + dr_vec[data["proc_idx_arm"]]
        )
    else:
        delta_r_arm = jnp.full((n_arms,), delta_r_ref)

    r_max_arm = r_bleb_0 + delta_r_arm
    r_dev_table = jnp.concatenate([data["r_dev_fixed"], jnp.array([r_flap_trab])])
    r_dev_arm = r_dev_table[data["proc_idx_arm"]]

    arm_idx = data["obs_arm_idx"]
    r_bleb_t = r_max_arm[arm_idx] - (r_max_arm[arm_idx] - r_bleb_0) * jnp.exp(-k_arm[arm_idx] * data["obs_t"])
    mu_iop = _jax_qss_iop(data["r_tm_arm"][arm_idx], r_dev_arm[arm_idx], r_bleb_t, data["obs_meds"])
    obs_scale = jnp.sqrt(data["obs_se"] ** 2 + sigma_res ** 2)
    numpyro.sample("iop_obs", dist.Normal(mu_iop, obs_scale), obs=data["obs_iop"])


def run_m1b_check(output_path: Path | str = "outputs/gate2a_m1b_identifiability.json") -> Dict[str, Any]:
    data = _generate_m1b_synthetic()

    def _fit(modulate_rmax: bool, seed: int):
        mcmc = MCMC(
            NUTS(_model_m1_unified, target_accept_prob=0.90),
            num_warmup=800,
            num_samples=800,
            num_chains=4,
            chain_method="parallel",
            progress_bar=False,
        )
        t0 = time.perf_counter()
        mcmc.run(jax.random.PRNGKey(seed), data=data, modulate_rmax=modulate_rmax)
        elapsed = time.perf_counter() - t0
        return az.from_numpyro(mcmc), elapsed

    idata_m1a, t_m1a = _fit(modulate_rmax=False, seed=401)
    idata_m1b, t_m1b = _fit(modulate_rmax=True, seed=402)

    m1b_vars = [
        "r_bleb_0",
        "delta_r_ref",
        "r_flap_trab",
        "k_fib_ref",
        "gamma_k_sponge",
        "eta_k_inj",
        "delta_k_XEN45",
        "delta_k_XEN63",
        "delta_k_Trab",
        "gamma_r_sponge",
        "eta_r_inj",
        "delta_r_XEN45",
        "delta_r_XEN63",
        "delta_r_Trab",
        "tau_arm",
        "sigma_res",
    ]
    summ = az.summary(idata_m1b, var_names=m1b_vars, hdi_prob=0.90)
    rows = []
    for v in m1b_vars:
        s = summ.loc[v]
        tv = M1B_TRUTH[v]
        rows.append(
            {
                "param": v,
                "truth": tv,
                "mean": float(s["mean"]),
                "sd": float(s["sd"]),
                "hdi_5%": float(s["hdi_5%"]),
                "hdi_95%": float(s["hdi_95%"]),
                "r_hat": float(s["r_hat"]),
                "ess_bulk": float(s["ess_bulk"]),
                "covered_90": bool(float(s["hdi_5%"]) <= tv <= float(s["hdi_95%"])),
            }
        )

    loo_comp = az.compare({"M1a": idata_m1a, "M1b": idata_m1b}, ic="loo")
    waic_comp = az.compare({"M1a": idata_m1a, "M1b": idata_m1b}, ic="waic")

    result = {
        "m1a_elapsed_sec": round(t_m1a, 2),
        "m1b_elapsed_sec": round(t_m1b, 2),
        "m1b_divergences": int(idata_m1b.sample_stats["diverging"].values.sum()),
        "m1b_max_rhat": float(summ["r_hat"].max()),
        "m1b_min_ess_bulk": float(summ["ess_bulk"].min()),
        "m1b_coverage_90": f"{sum(r['covered_90'] for r in rows)}/{len(rows)}",
        "m1b_params": rows,
        "loo_compare": loo_comp.round(3).to_dict(orient="index"),
        "waic_compare": waic_comp.round(3).to_dict(orient="index"),
    }
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "m1b_params"}, indent=2))
    return result


if __name__ == "__main__":
    run_m1b_check()
