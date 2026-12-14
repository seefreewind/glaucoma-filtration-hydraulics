"""Bleb fibrosis evolution models (Model M1 and Model M2).

- Model M1: Minimal saturating first-order remodeling ODE with closed-form solution.
- Model M2: Flow/shear-stimulated nonlinear coupled feedback ODE solved numerically.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Union

import numpy as np
from scipy.integrate import solve_ivp

from src.physics import (
    DEFAULT_BETA_MED,
    DEFAULT_P_EV,
    DEFAULT_P_SUB,
    DEFAULT_Q_IN_0,
    DEFAULT_Q_U,
    solve_qss_flows,
    solve_qss_iop,
)


def m1_bleb_resistance(
    t_days: Union[float, np.ndarray],
    r_bleb_0: Union[float, np.ndarray],
    r_max: Union[float, np.ndarray],
    k_fib: Union[float, np.ndarray],
):
    """Closed-form solution of Model M1:

        dR_bleb/dt = k_fib * (R_max - R_bleb),  R_bleb(0) = R_bleb,0
        R_bleb(t)  = R_max - (R_max - R_bleb,0) * exp(-k_fib * t)
    """
    t = np.asarray(t_days, dtype=float)
    if np.any(t < 0.0):
        raise ValueError("t_days must be non-negative.")
    r_bleb = r_max - (r_max - r_bleb_0) * np.exp(-k_fib * t)
    if np.ndim(r_bleb) == 0:
        return float(r_bleb)
    return r_bleb


def simulate_m1_trajectory(
    t_days: np.ndarray,
    r_tm: float,
    r_dev: float,
    r_bleb_0: float,
    r_max: float,
    k_fib: float,
    n_med: Union[float, np.ndarray] = 0.0,
    q_in_0: float = DEFAULT_Q_IN_0,
    q_u: float = DEFAULT_Q_U,
    p_ev: float = DEFAULT_P_EV,
    p_sub: float = DEFAULT_P_SUB,
    beta_med: float = DEFAULT_BETA_MED,
) -> Dict[str, np.ndarray]:
    """Simulate longitudinal bleb resistance, IOP, and flows under Model M1."""
    t_arr = np.asarray(t_days, dtype=float)
    r_bleb = m1_bleb_resistance(t_arr, r_bleb_0=r_bleb_0, r_max=r_max, k_fib=k_fib)
    flows = solve_qss_flows(
        r_tm=r_tm,
        r_dev=r_dev,
        r_bleb=r_bleb,
        n_med=n_med,
        q_in_0=q_in_0,
        q_u=q_u,
        p_ev=p_ev,
        p_sub=p_sub,
        beta_med=beta_med,
    )
    return {
        "t_days": t_arr,
        "r_bleb": np.asarray(r_bleb, dtype=float),
        "iop": np.asarray(flows["iop"], dtype=float),
        "q_tm": np.asarray(flows["q_tm"], dtype=float),
        "q_bleb": np.asarray(flows["q_bleb"], dtype=float),
    }


def simulate_m2_trajectory(
    t_days: np.ndarray,
    r_tm: float,
    r_dev: float,
    r_bleb_0: float,
    r_max: float,
    k_fib: float,
    alpha_q: float = 1.5,
    q_50: float = 1.0,
    hill_n: float = 2.0,
    n_med: Union[float, np.ndarray, Callable[[float], float]] = 0.0,
    q_in_0: float = DEFAULT_Q_IN_0,
    q_u: float = DEFAULT_Q_U,
    p_ev: float = DEFAULT_P_EV,
    p_sub: float = DEFAULT_P_SUB,
    beta_med: float = DEFAULT_BETA_MED,
    rtol: float = 1e-7,
    atol: float = 1e-9,
) -> Dict[str, np.ndarray]:
    """Simulate Model M2: flow/shear-stimulated coupled fibrosis feedback ODE.

        dR_bleb/dt = k_fib * (1 + alpha_q * Q_bleb(t)^n / (Q_50^n + Q_bleb(t)^n))
                     * (R_max - R_bleb(t))

    where Q_bleb(t) is instantaneously determined by the 0D QSS fluid network.
    When alpha_q == 0, Model M2 reduces identically to Model M1.
    """
    t_arr = np.asarray(t_days, dtype=float)
    if np.any(t_arr < 0.0):
        raise ValueError("t_days must be non-negative.")
    if not np.all(np.diff(t_arr) >= 0.0):
        raise ValueError("t_days must be sorted in non-decreasing order.")
    if q_50 <= 0.0:
        raise ValueError("q_50 must be strictly positive.")
    if hill_n <= 0.0:
        raise ValueError("hill_n must be strictly positive.")

    if callable(n_med):
        n_med_fn = n_med
        n_med_eval = np.array([float(n_med_fn(ti)) for ti in t_arr], dtype=float)
    elif np.ndim(n_med) == 0:
        med_val = float(n_med)
        n_med_fn = lambda _t: med_val
        n_med_eval = np.full_like(t_arr, med_val, dtype=float)
    else:
        n_med_arr = np.asarray(n_med, dtype=float)
        if n_med_arr.shape != t_arr.shape:
            raise ValueError("Array n_med must match shape of t_days.")
        n_med_fn = lambda ti: float(np.interp(ti, t_arr, n_med_arr))
        n_med_eval = n_med_arr

    t_max = float(t_arr[-1])

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        r_b = float(max(y[0], 0.0))
        med_t = n_med_fn(t)
        flows = solve_qss_flows(
            r_tm=r_tm,
            r_dev=r_dev,
            r_bleb=r_b,
            n_med=med_t,
            q_in_0=q_in_0,
            q_u=q_u,
            p_ev=p_ev,
            p_sub=p_sub,
            beta_med=beta_med,
        )
        q_b = max(float(flows["q_bleb"]), 0.0)
        q_stim = (q_b ** hill_n) / (q_50 ** hill_n + q_b ** hill_n)
        dr_dt = k_fib * (1.0 + alpha_q * q_stim) * (r_max - r_b)
        return np.array([dr_dt], dtype=float)

    if t_max == 0.0:
        r_bleb = np.full_like(t_arr, r_bleb_0, dtype=float)
    else:
        sol = solve_ivp(
            rhs,
            t_span=(0.0, t_max),
            y0=np.array([float(r_bleb_0)], dtype=float),
            t_eval=t_arr,
            method="RK45",
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            raise RuntimeError(f"M2 ODE integration failed: {sol.message}")
        r_bleb = sol.y[0]

    flows_out = solve_qss_flows(
        r_tm=r_tm,
        r_dev=r_dev,
        r_bleb=r_bleb,
        n_med=n_med_eval,
        q_in_0=q_in_0,
        q_u=q_u,
        p_ev=p_ev,
        p_sub=p_sub,
        beta_med=beta_med,
    )
    return {
        "t_days": t_arr,
        "r_bleb": np.asarray(r_bleb, dtype=float),
        "iop": np.asarray(flows_out["iop"], dtype=float),
        "q_tm": np.asarray(flows_out["q_tm"], dtype=float),
        "q_bleb": np.asarray(flows_out["q_bleb"], dtype=float),
    }


def compute_k_fib(
    k_fib_0: Union[float, np.ndarray],
    mmc_conc_mg_ml: Union[float, np.ndarray],
    gamma_mmc: Union[float, np.ndarray],
    proc_log_effect: Union[float, np.ndarray] = 0.0,
    arm_random_effect: Union[float, np.ndarray] = 0.0,
):
    """Log-linear fibrosis remodeling rate k_fib(MMC, Proc, Arm) for Model M1a.

        k_fib = k_fib_0 * exp(-gamma_mmc * mmc_conc + proc_log_effect + arm_random_effect)
    """
    return k_fib_0 * np.exp(-gamma_mmc * mmc_conc_mg_ml + proc_log_effect + arm_random_effect)


def compute_m1b_arm_params(
    r_bleb_0: float,
    delta_r_ref: float,
    k_fib_ref: float,
    mmc_conc_mg_ml: float,
    is_injection: int,
    gamma_k_sponge: float,
    eta_k_inj: float,
    delta_k_proc: float,
    gamma_r_sponge: float,
    eta_r_inj: float,
    delta_r_proc: float,
    arm_random_effect: float = 0.0,
    mmc_ref_mg_ml: float = 0.20,
) -> Dict[str, float]:
    """Compute arm-specific (k_fib, r_max) under Model M1b (rate + asymptote + MMC route separation).

    - Sponge arms (is_injection=0): concentration slope gamma_*_sponge modulates centered (c - c_ref).
    - Injection arms (is_injection=1): route offset eta_*_inj separates injection from sponge delivery.
    """
    is_sponge = 1.0 - float(is_injection)
    c_centered = float(mmc_conc_mg_ml) - float(mmc_ref_mg_ml)

    k_fib = float(
        k_fib_ref
        * np.exp(
            -gamma_k_sponge * c_centered * is_sponge
            + eta_k_inj * float(is_injection)
            + delta_k_proc
            + arm_random_effect
        )
    )
    delta_r = float(
        delta_r_ref
        * np.exp(
            -gamma_r_sponge * c_centered * is_sponge
            + eta_r_inj * float(is_injection)
            + delta_r_proc
        )
    )
    return {"k_fib": k_fib, "r_max": float(r_bleb_0 + delta_r), "delta_r": delta_r}
