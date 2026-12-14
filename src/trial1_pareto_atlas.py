"""Gate 3B Task 1: In Silico Trial 1 — 2D Lumen Diameter x MMC Dose Pareto Safety-Efficacy Atlas.

Scans d in [35, 40, 45, 50, 55, 60, 63, 70, 80, 90] um (at L=6.0 mm) x MMC in [0.0..0.5] mg/mL
under two biophysical regimes:
- Regime A: Ideal Surgical Seal (G_leak = 0, pure Hagen-Poiseuille)
- Regime B: Real-World Peri-Stent Leak (calibrated ab-interno g_leak_xen + PreserFlo 70um/8.5mm g_leak_pf)

Quantifies the "45 um Lumen Paradox" and identifies the Pareto safety-efficacy frontier.
Writes: outputs/gate3b/trial1_pareto_atlas.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.insilico_engine import (
    build_paired_cohort_crn,
    load_posterior_draws,
    load_variance_engine,
    simulate_trial_arm,
)

OUT3B = Path("outputs/gate3b")

DIAMETERS_UM = [35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 63.0, 70.0, 80.0, 90.0]
MMC_CONCS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]


def _pareto_front(records: List[Dict[str, Any]], eff_key: str = "wga18_2y_pct", risk_key: str = "hyp_layerB_pct") -> List[Dict[str, Any]]:
    """Identify non-dominated Pareto points (maximize efficacy, minimize risk)."""
    front = []
    for r in records:
        e_i = r[eff_key]["mean"]
        k_i = r[risk_key]["mean"]
        dominated = any(
            (o[eff_key]["mean"] >= e_i and o[risk_key]["mean"] <= k_i)
            and (o[eff_key]["mean"] > e_i or o[risk_key]["mean"] < k_i)
            for o in records
        )
        if not dominated:
            front.append({"diameter_um": r["diameter_um"], "mmc_conc": r["mmc_conc"], "eff_mean": e_i, "risk_mean": k_i})
    return sorted(front, key=lambda x: x["risk_mean"])


def main() -> None:
    post = load_posterior_draws(n_draws=200)
    var_rec = load_variance_engine()
    crn = build_paired_cohort_crn(n_draws=200, n_eyes=500, seed=10101)

    grid_results: Dict[str, List[Dict[str, Any]]] = {"regime_A_ideal_seal": [], "regime_B_real_leak_xen": []}

    for regime_key, leak_mode in [("regime_A_ideal_seal", "none"), ("regime_B_real_leak_xen", "xen")]:
        for d_um in DIAMETERS_UM:
            for mmc in MMC_CONCS:
                res = simulate_trial_arm(
                    post=post, var_rec=var_rec, crn=crn,
                    arm_type="shunt", mmc_conc=mmc, is_injection=0.0, proc_offset_key="PreserFlo",
                    diameter_um=d_um, length_mm=6.0, leak_regime=leak_mode,
                    base_iop_mean=25.0, base_iop_sd=4.5, base_meds_at_iop=0.0,
                )
                grid_results[regime_key].append({
                    "diameter_um": d_um,
                    "length_mm": 6.0,
                    "mmc_conc": mmc,
                    "raw_neg_iop_pct": res["raw_neg_iop_pct"],
                    "hyp_layerA_pct": res["hyp_layerA_pct"],
                    "hyp_layerB_pct": res["hyp_layerB_pct"],
                    "wga18_1y_pct": res["wga18_1y_pct"],
                    "wga18_2y_pct": res["wga18_2y_pct"],
                    "wga18_3y_pct": res["wga18_3y_pct"],
                    "wga14_2y_pct": res["wga14_2y_pct"],
                    "wga14_3y_pct": res["wga14_3y_pct"],
                    "iop_2y_mmhg": res["iop_2y_mmhg"],
                })

    # Commercial device overlay benchmarks at MMC 0.2 and 0.4 mg/mL
    benchmarks = []
    dev_specs = [
        ("XEN45_02", "XEN 45 (0.2 MMC)", 45.0, 6.0, 0.2, 1.0, "XEN45", "xen"),
        ("XEN45_04", "XEN 45 (0.4 MMC)", 45.0, 6.0, 0.4, 1.0, "XEN45", "xen"),
        ("XEN63_02", "XEN 63 (0.2 MMC)", 63.0, 6.0, 0.2, 1.0, "XEN63", "xen"),
        ("XEN63_04", "XEN 63 (0.4 MMC)", 63.0, 6.0, 0.4, 1.0, "XEN63", "xen"),
        ("PreserFlo_02", "PreserFlo 70 (0.2 MMC)", 70.0, 8.5, 0.2, 0.0, "PreserFlo", "pf"),
        ("PreserFlo_04", "PreserFlo 70 (0.4 MMC)", 70.0, 8.5, 0.4, 0.0, "PreserFlo", "pf"),
    ]
    for bid, lbl, d_um, l_mm, mmc, is_inj, pkey, lmode in dev_specs:
        r_real = simulate_trial_arm(
            post=post, var_rec=var_rec, crn=crn, arm_type="shunt", mmc_conc=mmc,
            is_injection=is_inj, proc_offset_key=pkey, diameter_um=d_um, length_mm=l_mm, leak_regime=lmode,
            base_iop_mean=25.0, base_iop_sd=4.5, base_meds_at_iop=0.0,
        )
        r_ideal = simulate_trial_arm(
            post=post, var_rec=var_rec, crn=crn, arm_type="shunt", mmc_conc=mmc,
            is_injection=is_inj, proc_offset_key=pkey, diameter_um=d_um, length_mm=l_mm, leak_regime="none",
            base_iop_mean=25.0, base_iop_sd=4.5, base_meds_at_iop=0.0,
        )
        benchmarks.append({
            "id": bid, "label": lbl, "diameter_um": d_um, "length_mm": l_mm, "mmc_conc": mmc,
            "real_leak": {k: r_real[k] for k in ["hyp_layerA_pct", "hyp_layerB_pct", "wga18_2y_pct", "wga14_2y_pct", "iop_2y_mmhg", "raw_neg_iop_pct"]},
            "ideal_seal": {k: r_ideal[k] for k in ["hyp_layerA_pct", "hyp_layerB_pct", "wga18_2y_pct", "wga14_2y_pct", "iop_2y_mmhg", "raw_neg_iop_pct"]},
        })

    # Quantify the "45 um Lumen Paradox" at MMC=0.4 mg/mL (45 um vs 63 um at L=6.0 mm)
    def _lookup(reg, d_um, mmc):
        return [r for r in grid_results[reg] if r["diameter_um"] == d_um and r["mmc_conc"] == mmc][0]

    r45_ideal = _lookup("regime_A_ideal_seal", 45.0, 0.4)
    r63_ideal = _lookup("regime_A_ideal_seal", 63.0, 0.4)
    r45_leak = _lookup("regime_B_real_leak_xen", 45.0, 0.4)
    r63_leak = _lookup("regime_B_real_leak_xen", 63.0, 0.4)

    paradox = {
        "mmc_conc": 0.4,
        "ideal_seal_45_vs_63": {
            "hyp_layerA_45_vs_63": [r45_ideal["hyp_layerA_pct"]["mean"], r63_ideal["hyp_layerA_pct"]["mean"]],
            "hyp_layerB_45_vs_63": [r45_ideal["hyp_layerB_pct"]["mean"], r63_ideal["hyp_layerB_pct"]["mean"]],
            "wga18_2y_45_vs_63": [r45_ideal["wga18_2y_pct"]["mean"], r63_ideal["wga18_2y_pct"]["mean"]],
            "wga14_2y_45_vs_63": [r45_ideal["wga14_2y_pct"]["mean"], r63_ideal["wga14_2y_pct"]["mean"]],
            "iop_2y_45_vs_63": [r45_ideal["iop_2y_mmhg"]["mean"], r63_ideal["iop_2y_mmhg"]["mean"]],
        },
        "real_leak_45_vs_63": {
            "hyp_layerA_45_vs_63": [r45_leak["hyp_layerA_pct"]["mean"], r63_leak["hyp_layerA_pct"]["mean"]],
            "hyp_layerB_45_vs_63": [r45_leak["hyp_layerB_pct"]["mean"], r63_leak["hyp_layerB_pct"]["mean"]],
            "wga18_2y_45_vs_63": [r45_leak["wga18_2y_pct"]["mean"], r63_leak["wga18_2y_pct"]["mean"]],
            "wga14_2y_45_vs_63": [r45_leak["wga14_2y_pct"]["mean"], r63_leak["wga14_2y_pct"]["mean"]],
            "iop_2y_45_vs_63": [r45_leak["iop_2y_mmhg"]["mean"], r63_leak["iop_2y_mmhg"]["mean"]],
        },
        "leak_erosion_of_45um_hypotony_advantage_pct": round(
            (r63_ideal["hyp_layerA_pct"]["mean"] - r45_ideal["hyp_layerA_pct"]["mean"])
            - (r63_leak["hyp_layerA_pct"]["mean"] - r45_leak["hyp_layerA_pct"]["mean"]),
            2,
        ),
        "steady_state_wga18_2y_penalty_45_minus_63_pct": round(
            r45_leak["wga18_2y_pct"]["mean"] - r63_leak["wga18_2y_pct"]["mean"], 2
        ),
        "steady_state_wga14_2y_penalty_45_minus_63_pct": round(
            r45_leak["wga14_2y_pct"]["mean"] - r63_leak["wga14_2y_pct"]["mean"], 2
        ),
    }

    out = {
        "n_posterior_draws": 200,
        "n_eyes_per_draw": 500,
        "total_trajectories_per_cell": 100000,
        "diameters_um": DIAMETERS_UM,
        "mmc_concs": MMC_CONCS,
        "pareto_front_ideal_seal": _pareto_front(grid_results["regime_A_ideal_seal"]),
        "pareto_front_real_leak": _pareto_front(grid_results["regime_B_real_leak_xen"]),
        "lumen_45um_paradox": paradox,
        "commercial_benchmarks": benchmarks,
        "grid": grid_results,
    }
    (OUT3B / "trial1_pareto_atlas.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Trial 1 Complete -> outputs/gate3b/trial1_pareto_atlas.json")
    print("45um Paradox Summary:", json.dumps(paradox, indent=2))


if __name__ == "__main__":
    main()
