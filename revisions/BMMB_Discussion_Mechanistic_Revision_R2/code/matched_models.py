from typing import Dict,Any
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from src.prepare_gate2b_inputs import MMC_REF
BOUNDARY='S0'
def jax_qss_iop(r_tm,r_dev,r_bleb,n_med,p_sub,beta_med):
 q=2.5*jnp.exp(-beta_med*n_med)-.5
 rs=r_dev+r_bleb
 p0=(q*r_tm*rs+9.*rs+p_sub*r_tm)/(r_tm+rs)
 pbelow=p_sub+q*rs
 return p0 if BOUNDARY=='S0' else jnp.where(pbelow<9.,pbelow,p0)
def _get_r_dev_table(data: Dict[str, Any], r_flap_trab, equal_shunt_ablation: bool):
    if not equal_shunt_ablation:
        return jnp.array([r_flap_trab, data["r_preserflo"], data["r_xen45"], data["r_xen63"]])
    r_migs_eq = numpyro.sample("r_migs_equal", dist.LogNormal(jnp.log(2.0), 0.7))
    return jnp.array([r_flap_trab, r_migs_eq, r_migs_eq, r_migs_eq])

def model_m1c(data: Dict[str, Any], equal_shunt_ablation: bool = False):
    """M1c: Ceiling-Only Modulation (covariates + study/arm RE modulate log Delta_R; global k_fib + arm RE)."""
    n_studies = data["n_studies"]
    n_arms = data["n_arms"]

    r_bleb_0 = numpyro.sample("r_bleb_0", dist.LogNormal(jnp.log(1.0), 0.5))
    log_delta_r_ref = numpyro.sample("log_delta_r_ref", dist.Normal(jnp.log(6.0), 0.7))
    delta_r_ref = numpyro.deterministic("delta_r_ref", jnp.exp(log_delta_r_ref))
    r_flap_trab = numpyro.sample("r_flap_trab", dist.LogNormal(jnp.log(1.5), 0.6))
    log_k_ref = numpyro.sample("log_k_ref", dist.Normal(jnp.log(0.02), 1.0))
    k_fib_ref = numpyro.deterministic("k_fib_ref", jnp.exp(log_k_ref))

    gamma_r_mmc = numpyro.sample("gamma_r_mmc", dist.Normal(0.0, 2.5))
    eta_r_inj = numpyro.sample("eta_r_inj", dist.Normal(0.0, 0.8))
    delta_r_pf = numpyro.sample("delta_r_PreserFlo", dist.Normal(0.0, 0.8))
    delta_r_x45 = numpyro.sample("delta_r_XEN45", dist.Normal(0.0, 0.8))
    delta_r_x63 = numpyro.sample("delta_r_XEN63", dist.Normal(0.0, 0.8))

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
