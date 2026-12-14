"""Gate 3B Task 2: In Silico Trial 2 — Paired 5-Arm Virtual RCT of Delayed-Opening ("Smart/Ripcord") Shunt
vs Fixed XEN 45, Fixed XEN 63, Fixed PreserFlo 70, and Trabeculectomy.

Runs at both MMC = 0.2 mg/mL (standard) and MMC = 0.4 mg/mL (augmented), plus release-window
sensitivity (Day 14, Day 21, Day 30) and ideal-seal vs ab-externo leak check.
Writes: outputs/gate3b/trial2_smart_shunt_rct.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from src.insilico_engine import (
    build_paired_cohort_crn,
    load_posterior_draws,
    load_variance_engine,
    simulate_trial_arm,
)

OUT3B = Path("outputs/gate3b")


def _paired_diff(a_draws: np.ndarray, b_draws: np.ndarray) -> Dict[str, Any]:
    diff = a_draws - b_draws
    lo, hi = np.percentile(diff, [5.0, 95.0])
    mean_d = float(np.mean(diff))
    nnt = round(100.0 / abs(mean_d), 1) if abs(mean_d) >= 0.5 else None
    return {
        "rd_mean_pct": round(mean_d, 2),
        "cri5_pct": round(float(lo), 2),
        "cri95_pct": round(float(hi), 2),
        "prob_gt_0": round(float(np.mean(diff > 0.0)), 4),
        "nnt_or_nnh": nnt,
    }


def run_trial2(engine_key: str | None = None, seed: int = 20202) -> Dict[str, Any]:
    post = load_posterior_draws(n_draws=200)
    var_rec = load_variance_engine(engine_key=engine_key)
    crn = build_paired_cohort_crn(n_draws=200, n_eyes=500, seed=seed)

    results_by_mmc: Dict[str, Any] = {}
    for mmc_label, mmc_val in [("MMC_02", 0.2), ("MMC_04", 0.4)]:
        arms_cfg = [
            ("Arm1_XEN45", "Fixed XEN 45", dict(arm_type="shunt", is_injection=1.0, proc_offset_key="XEN45", diameter_um=45.0, length_mm=6.0, leak_regime="xen")),
            ("Arm2_XEN63", "Fixed XEN 63", dict(arm_type="shunt", is_injection=1.0, proc_offset_key="XEN63", diameter_um=63.0, length_mm=6.0, leak_regime="xen")),
            ("Arm3_PreserFlo70", "Fixed PreserFlo 70", dict(arm_type="shunt", is_injection=0.0, proc_offset_key="PreserFlo", diameter_um=70.0, length_mm=8.5, leak_regime="pf")),
            ("Arm4_Trab", "Trabeculectomy", dict(arm_type="trab", is_injection=0.0, proc_offset_key="Trab")),
            ("Arm5_SmartShunt_D21_Ideal", "Smart Ripcord Shunt (D21, Ideal Seal)", dict(arm_type="smart_shunt", is_injection=0.0, proc_offset_key="PreserFlo", smart_open_day=21.0, leak_regime="none")),
            ("Arm5b_SmartShunt_D21_PFLeak", "Smart Ripcord Shunt (D21, Ab-Ext Leak)", dict(arm_type="smart_shunt", is_injection=0.0, proc_offset_key="PreserFlo", smart_open_day=21.0, leak_regime="pf")),
        ]
        arm_outs = {}
        draws_map = {}
        for aid, lbl, kw in arms_cfg:
            res = simulate_trial_arm(
                post=post, var_rec=var_rec, crn=crn, mmc_conc=mmc_val,
                base_iop_mean=25.0, base_iop_sd=4.5, base_meds_at_iop=0.0,
                return_draw_arrays=True, **kw,
            )
            draws_map[aid] = res.pop("_draws")
            res["label"] = lbl
            arm_outs[aid] = res

        # Paired head-to-head comparisons of Smart Shunt (D21 Ideal & PFLeak) vs Fixed MIGS & Trab
        comparisons = {}
        for smart_id in ["Arm5_SmartShunt_D21_Ideal", "Arm5b_SmartShunt_D21_PFLeak"]:
            comparisons[smart_id] = {}
            for ref_id in ["Arm1_XEN45", "Arm2_XEN63", "Arm3_PreserFlo70", "Arm4_Trab"]:
                comparisons[smart_id][f"vs_{ref_id}"] = {
                    "hyp_layerA_rd": _paired_diff(draws_map[smart_id]["hyp_A"], draws_map[ref_id]["hyp_A"]),
                    "hyp_layerB_rd": _paired_diff(draws_map[smart_id]["hyp_B"], draws_map[ref_id]["hyp_B"]),
                    "wga18_2y_rd": _paired_diff(draws_map[smart_id]["wga18_2y"], draws_map[ref_id]["wga18_2y"]),
                    "wga18_3y_rd": _paired_diff(draws_map[smart_id]["wga18_3y"], draws_map[ref_id]["wga18_3y"]),
                    "wga14_2y_rd": _paired_diff(draws_map[smart_id]["wga14_2y"], draws_map[ref_id]["wga14_2y"]),
                }

        results_by_mmc[mmc_label] = {"mmc_conc": mmc_val, "arms": arm_outs, "paired_comparisons": comparisons}

    # Release-window sensitivity at MMC = 0.4 mg/mL (Day 14 vs Day 21 vs Day 30)
    release_sens = {}
    for open_d in [14.0, 21.0, 30.0]:
        res = simulate_trial_arm(
            post=post, var_rec=var_rec, crn=crn, arm_type="smart_shunt", mmc_conc=0.4,
            is_injection=0.0, proc_offset_key="PreserFlo", smart_open_day=open_d, leak_regime="none",
            base_iop_mean=25.0, base_iop_sd=4.5, base_meds_at_iop=0.0,
        )
        release_sens[f"Day_{int(open_d)}"] = {
            "open_day": int(open_d),
            "hyp_layerA_pct": res["hyp_layerA_pct"],
            "hyp_layerB_pct": res["hyp_layerB_pct"],
            "wga18_2y_pct": res["wga18_2y_pct"],
            "wga14_2y_pct": res["wga14_2y_pct"],
            "iop_2y_mmhg": res["iop_2y_mmhg"],
        }

    return {
        "variance_engine": var_rec["model_name"],
        "n_posterior_draws": 200,
        "n_eyes_per_draw": 500,
        "total_trajectories_per_arm": 100000,
        "strata": results_by_mmc,
        "release_day_sensitivity_mmc04": release_sens,
    }


def main() -> None:
    out = run_trial2()
    (OUT3B / "trial2_smart_shunt_rct.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Trial 2 Complete -> outputs/gate3b/trial2_smart_shunt_rct.json")
    for aid, rec in out["strata"]["MMC_04"]["arms"].items():
        print(
            f"  [MMC 0.4] {aid:28s}: HypA={rec['hyp_layerA_pct']['mean']:5.1f}% | HypB={rec['hyp_layerB_pct']['mean']:4.1f}% | "
            f"WGA18_2y={rec['wga18_2y_pct']['mean']:5.1f}% | WGA14_2y={rec['wga14_2y_pct']['mean']:5.1f}% | IOP2y={rec['iop_2y_mmhg']['mean']:.2f}"
        )


if __name__ == "__main__":
    main()
