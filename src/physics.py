"""0D Quasi-Steady-State (QSS) fluid network and Hagen-Poiseuille shunt resistance solver.

All clinical quantities use standardized units:
- Pressure: mmHg
- Flow rate: uL/min
- Fluid resistance: mmHg / (uL/min)
- Time: day
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Union

import numpy as np

# Physical constants and SI -> clinical unit conversions
AQUEOUS_VISCOSITY_37C_MPA_S: float = 0.75  # mPa*s at 37 deg C
AQUEOUS_VISCOSITY_37C_PA_S: float = AQUEOUS_VISCOSITY_37C_MPA_S * 1e-3  # Pa*s
PA_PER_MMHG: float = 133.322387415  # exact NIST/ISO standard
M3_PER_S_PER_UL_PER_MIN: float = 1e-9 / 60.0  # 1 uL/min in m^3/s
SI_TO_CLINICAL_RESISTANCE: float = M3_PER_S_PER_UL_PER_MIN / PA_PER_MMHG

# Physiological reference defaults (clinical units)
DEFAULT_Q_IN_0: float = 2.5   # uL/min, unmedicated aqueous inflow
DEFAULT_Q_U: float = 0.5      # uL/min, uveoscleral outflow
DEFAULT_P_EV: float = 9.0     # mmHg, episcleral venous pressure
DEFAULT_P_SUB: float = 2.0    # mmHg, subconjunctival bleb reference pressure
DEFAULT_BETA_MED: float = 0.14  # per medication log-reduction in aqueous inflow


@dataclass(frozen=True)
class DeviceSpec:
    """Geometry and resistance specification for a glaucoma filtration device."""

    name: str
    diameter_um: Optional[float]  # None for non-tubular procedures (e.g., trabeculectomy)
    length_mm: Optional[float]
    is_tubular: bool = True


def hagen_poiseuille_resistance_si(
    diameter_m: float,
    length_m: float,
    viscosity_pa_s: float = AQUEOUS_VISCOSITY_37C_PA_S,
) -> float:
    """Compute laminar circular tube resistance in SI units (Pa*s / m^3).

    R_SI = 128 * mu * L / (pi * d^4)
    """
    if diameter_m <= 0.0:
        raise ValueError(f"diameter_m must be positive, got {diameter_m}")
    if length_m < 0.0:
        raise ValueError(f"length_m must be non-negative, got {length_m}")
    if viscosity_pa_s <= 0.0:
        raise ValueError(f"viscosity_pa_s must be positive, got {viscosity_pa_s}")
    return (128.0 * viscosity_pa_s * length_m) / (math.pi * (diameter_m ** 4))


def si_resistance_to_clinical(r_si: float) -> float:
    """Convert fluid resistance from Pa*s/m^3 to mmHg/(uL/min)."""
    return r_si * SI_TO_CLINICAL_RESISTANCE


def clinical_resistance_to_si(r_clin: float) -> float:
    """Convert fluid resistance from mmHg/(uL/min) to Pa*s/m^3."""
    return r_clin / SI_TO_CLINICAL_RESISTANCE


def hagen_poiseuille_resistance_clinical(
    diameter_um: float,
    length_mm: float,
    viscosity_mpa_s: float = AQUEOUS_VISCOSITY_37C_MPA_S,
) -> float:
    """Compute Hagen-Poiseuille tube resistance directly in mmHg/(uL/min)."""
    diameter_m = diameter_um * 1e-6
    length_m = length_mm * 1e-3
    viscosity_pa_s = viscosity_mpa_s * 1e-3
    r_si = hagen_poiseuille_resistance_si(diameter_m, length_m, viscosity_pa_s)
    return si_resistance_to_clinical(r_si)


DEVICE_SPECS: Dict[str, DeviceSpec] = {
    "XEN45": DeviceSpec(name="XEN45", diameter_um=45.0, length_mm=6.0, is_tubular=True),
    "XEN63": DeviceSpec(name="XEN63", diameter_um=63.0, length_mm=6.0, is_tubular=True),
    "PreserFlo": DeviceSpec(name="PreserFlo", diameter_um=70.0, length_mm=8.5, is_tubular=True),
    "Trab": DeviceSpec(name="Trab", diameter_um=None, length_mm=None, is_tubular=False),
}


def get_device_resistance(procedure: str, r_flap: Optional[float] = None) -> float:
    """Return fixed shunt resistance in mmHg/(uL/min) or r_flap for Trabeculectomy."""
    if procedure not in DEVICE_SPECS:
        raise KeyError(f"Unknown procedure '{procedure}'. Known: {list(DEVICE_SPECS)}")
    spec = DEVICE_SPECS[procedure]
    if spec.is_tubular:
        assert spec.diameter_um is not None and spec.length_mm is not None
        return hagen_poiseuille_resistance_clinical(spec.diameter_um, spec.length_mm)
    if r_flap is None:
        raise ValueError("Trabeculectomy requires an explicit effective scleral flap resistance r_flap.")
    if r_flap < 0.0:
        raise ValueError(f"r_flap must be non-negative, got {r_flap}")
    return float(r_flap)


def aqueous_inflow(
    n_med: Union[float, np.ndarray],
    q_in_0: float = DEFAULT_Q_IN_0,
    beta_med: float = DEFAULT_BETA_MED,
):
    """Medication-adjusted aqueous inflow Q_in(t) = Q_in,0 * exp(-beta_med * N_med(t))."""
    return q_in_0 * np.exp(-beta_med * n_med)


def compute_baseline_rtm(
    iop_baseline: Union[float, np.ndarray],
    n_med_baseline: Union[float, np.ndarray] = 0.0,
    q_in_0: float = DEFAULT_Q_IN_0,
    q_u: float = DEFAULT_Q_U,
    p_ev: float = DEFAULT_P_EV,
    beta_med: float = DEFAULT_BETA_MED,
):
    """Anchor native trabecular meshwork resistance R_TM from preoperative baseline IOP.

    At baseline (no surgical outflow pathway):
        Q_in(0) - Q_u = (IOP_0 - P_ev) / R_TM
    """
    q_net = aqueous_inflow(n_med_baseline, q_in_0=q_in_0, beta_med=beta_med) - q_u
    if np.any(np.asarray(q_net) <= 0.0):
        raise ValueError("Net trabecular inflow (Q_in - Q_u) must be strictly positive at baseline.")
    if np.any(np.asarray(iop_baseline) <= p_ev):
        raise ValueError("Baseline IOP must exceed episcleral venous pressure P_ev.")
    return (iop_baseline - p_ev) / q_net


def solve_qss_iop(
    r_tm: Union[float, np.ndarray],
    r_dev: Union[float, np.ndarray],
    r_bleb: Union[float, np.ndarray],
    n_med: Union[float, np.ndarray] = 0.0,
    q_in_0: float = DEFAULT_Q_IN_0,
    q_u: float = DEFAULT_Q_U,
    p_ev: float = DEFAULT_P_EV,
    p_sub: float = DEFAULT_P_SUB,
    beta_med: float = DEFAULT_BETA_MED,
):
    """Closed-form 0D quasi-steady-state IOP solver.

    Solves:
        Q_in(t) - Q_u = (IOP - P_ev) / R_TM + (IOP - P_sub) / (R_dev + R_bleb)

    Uses conductance-free algebraic form to avoid division by zero at R_dev + R_bleb = 0,
    and gracefully handles R_bleb = +inf (converging to preoperative baseline IOP).
    """
    q_net = aqueous_inflow(n_med, q_in_0=q_in_0, beta_med=beta_med) - q_u
    r_surg = np.asarray(r_dev, dtype=float) + np.asarray(r_bleb, dtype=float)
    r_tm_arr = np.asarray(r_tm, dtype=float)

    if np.any(r_tm_arr <= 0.0):
        raise ValueError("r_tm must be strictly positive.")
    if np.any(r_surg < 0.0):
        raise ValueError("Total surgical resistance r_dev + r_bleb must be non-negative.")

    baseline_iop = p_ev + q_net * r_tm_arr
    finite_mask = np.isfinite(r_surg)

    # Safe calculation avoiding inf/inf NaNs
    r_surg_safe = np.where(finite_mask, r_surg, 1.0)
    iop_finite = (
        q_net * r_tm_arr * r_surg_safe + p_ev * r_surg_safe + p_sub * r_tm_arr
    ) / (r_tm_arr + r_surg_safe)
    iop = np.where(finite_mask, iop_finite, baseline_iop)

    if np.ndim(iop) == 0:
        return float(iop)
    return iop


def solve_qss_flows(
    r_tm: Union[float, np.ndarray],
    r_dev: Union[float, np.ndarray],
    r_bleb: Union[float, np.ndarray],
    n_med: Union[float, np.ndarray] = 0.0,
    q_in_0: float = DEFAULT_Q_IN_0,
    q_u: float = DEFAULT_Q_U,
    p_ev: float = DEFAULT_P_EV,
    p_sub: float = DEFAULT_P_SUB,
    beta_med: float = DEFAULT_BETA_MED,
) -> Dict[str, Union[float, np.ndarray]]:
    """Compute IOP, native trabecular outflow Q_TM, and surgical bleb outflow Q_bleb."""
    iop = solve_qss_iop(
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
    q_net = aqueous_inflow(n_med, q_in_0=q_in_0, beta_med=beta_med) - q_u
    q_tm = (iop - p_ev) / r_tm
    r_surg = np.asarray(r_dev, dtype=float) + np.asarray(r_bleb, dtype=float)
    q_bleb = np.where(
        np.isfinite(r_surg) & (r_surg > 0.0),
        (iop - p_sub) / np.where(r_surg > 0.0, r_surg, 1.0),
        np.where(r_surg == 0.0, q_net - q_tm, 0.0),
    )
    if np.ndim(iop) == 0:
        return {"iop": float(iop), "q_tm": float(q_tm), "q_bleb": float(q_bleb)}
    return {"iop": iop, "q_tm": q_tm, "q_bleb": q_bleb}
