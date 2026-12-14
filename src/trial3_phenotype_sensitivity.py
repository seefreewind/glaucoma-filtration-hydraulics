"""Gate 3B Task 3: In Silico Trial 3 — 2x2 Patient Phenotype Stratification Decision Matrix
& Structural Sensitivity Verification (V2a vs V2b).

2x2 Phenotypes:
- Baseline severity: Moderate (21 mmHg) vs Severe/High (30 mmHg)
- Fibrosis risk: Standard (1.0x Delta_R) vs High-Risk Scarring (1.5x Delta_R)

Compares XEN45 (0.4), XEN63 (0.4), PreserFlo (0.2 & 0.4), Trab (0.2 & 0.4), and Smart Shunt (0.4).
Also runs full Trial 2 under both V2a and V2b variance engines to verify 100% rank concordance.
Writes: outputs/gate3b/trial3_phenotype_sensitivity.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from scipy.stats import spearmanr

from src.insilico_engine import (
    build_paired_cohort_crn,
    load_posterior_draws,
    load_variance_engine,
    simulate_trial_arm,
)
from src.trial2_smart_shunt_rct import run_trial2

OUT3B = Path("outputs/gate3b")


def main() -> None:
    post = load_posterior_draws(n_draws=200)
    var_rec = load_variance_engine()
    crn = build_paired_cohort_crn(n_draws=200, n_eyes=500, seed=30303)

    phenotypes = [
        ("Mod_Std", "Moderate IOP (21 mmHg) / Standard Scar (1.0x)", 21.0, 3.5, 1.0),
        ("Mod_HighScar", "Moderate IOP (21 mmHg) / High-Risk Scar (1.5x)", 21.0, 3.5, 1.5),
        ("High_Std", "High IOP (30 mmHg) / Standard Scar (1.0x)", 30.0, 5.0, 1.0),
        ("High_HighScar", "High IOP (30 mmHg) / High-Risk Scar (1.5x)", 30.0, 5.0, 1.5),
    ]

    strategies = [
        ("XEN45_04", "XEN 45 (0.4 MMC)", dict(arm_type="shunt", mmc_conc=0.4, is_injection=1.0, proc_offset_key="XEN45", diameter_um=45.0, length_mm=6.0, leak_regime="xen")),
        ("XEN63_04", "XEN 63 (0.4 MMC)", dict(arm_type="shunt", mmc_conc=0.4, is_injection=1.0, proc_offset_key="XEN63", diameter_um=63.0, length_mm=6.0, leak_regime="xen")),
        ("PreserFlo_02", "PreserFlo (0.2 MMC)", dict(arm_type="shunt", mmc_conc=0.2, is_injection=0.0, proc_offset_key="PreserFlo", diameter_um=70.0, length_mm=8.5, leak_regime="pf")),
        ("PreserFlo_04", "PreserFlo (0.4 MMC)", dict(arm_type="shunt", mmc_conc=0.4, is_injection=0.0, proc_offset_key="PreserFlo", diameter_um=70.0, length_mm=8.5, leak_regime="pf")),
        ("Trab_02", "Trab (0.2 MMC)", dict(arm_type="trab", mmc_conc=0.2, is_injection=0.0, proc_offset_key="Trab")),
        ("Trab_04", "Trab (0.4 MMC)", dict(arm_type="trab", mmc_conc=0.4, is_injection=0.0, proc_offset_key="Trab")),
        ("SmartShunt_04", "Smart Shunt D21 (0.4 MMC)", dict(arm_type="smart_shunt", mmc_conc=0.4, is_injection=0.0, proc_offset_key="PreserFlo", smart_open_day=21.0, leak_regime="none")),
    ]

    matrix: Dict[str, Any] = {}
    for pid, plbl, biop, bsd, smult in phenotypes:
        matrix[pid] = {"label": plbl, "base_iop": biop, "scar_mult": smult, "strategies": {}}
        for sid, slbl, kw in strategies:
            res = simulate_trial_arm(
                post=post, var_rec=var_rec, crn=crn,
                base_iop_mean=biop, base_iop_sd=bsd, base_meds_at_iop=0.0,
                scar_mult=smult, **kw,
            )
            matrix[pid]["strategies"][sid] = {
                "label": slbl,
                "hyp_layerA_pct": res["hyp_layerA_pct"],
                "hyp_layerB_pct": res["hyp_layerB_pct"],
                "wga18_2y_pct": res["wga18_2y_pct"],
                "wga14_2y_pct": res["wga14_2y_pct"],
                "iop_2y_mmhg": res["iop_2y_mmhg"],
                "raw_neg_iop_pct": res["raw_neg_iop_pct"],
            }

    # Structural sensitivity: run Trial 2 under BOTH V2a and V2b
    print("Running Trial 2 structural sensitivity under V2a vs V2b...")
    t2_v2a = run_trial2(engine_key="V2a_UnimodalLogNormal", seed=20202)
    t2_v2b = run_trial2(engine_key="V2b_EncapsulationMixture", seed=20202)

    arm_order = ["Arm1_XEN45", "Arm2_XEN63", "Arm3_PreserFlo70", "Arm4_Trab", "Arm5_SmartShunt_D21_Ideal"]
    v2a_wga18 = [t2_v2a["strata"]["MMC_04"]["arms"][a]["wga18_2y_pct"]["mean"] for a in arm_order]
    v2b_wga18 = [t2_v2b["strata"]["MMC_04"]["arms"][a]["wga18_2y_pct"]["mean"] for a in arm_order]
    v2a_wga14 = [t2_v2a["strata"]["MMC_04"]["arms"][a]["wga14_2y_pct"]["mean"] for a in arm_order]
    v2b_wga14 = [t2_v2b["strata"]["MMC_04"]["arms"][a]["wga14_2y_pct"]["mean"] for a in arm_order]

    rho18, _ = spearmanr(v2a_wga18, v2b_wga18)
    rho14, _ = spearmanr(v2a_wga14, v2b_wga14)

    structural_sens = {
        "arm_order": arm_order,
        "v2a_wga18_2y_mmc04": v2a_wga18,
        "v2b_wga18_2y_mmc04": v2b_wga18,
        "rank_spearman_wga18": round(float(rho18), 4),
        "v2a_wga14_2y_mmc04": v2a_wga14,
        "v2b_wga14_2y_mmc04": v2b_wga14,
        "rank_spearman_wga14": round(float(rho14), 4),
        "smart_vs_xen45_wga18_rd_v2a": t2_v2a["strata"]["MMC_04"]["paired_comparisons"]["Arm5_SmartShunt_D21_Ideal"]["vs_Arm1_XEN45"]["wga18_2y_rd"],
        "smart_vs_xen45_wga18_rd_v2b": t2_v2b["strata"]["MMC_04"]["paired_comparisons"]["Arm5_SmartShunt_D21_Ideal"]["vs_Arm1_XEN45"]["wga18_2y_rd"],
        "smart_vs_pf70_hypA_rd_v2a": t2_v2a["strata"]["MMC_04"]["paired_comparisons"]["Arm5_SmartShunt_D21_Ideal"]["vs_Arm3_PreserFlo70"]["hyp_layerA_rd"],
        "smart_vs_pf70_hypA_rd_v2b": t2_v2b["strata"]["MMC_04"]["paired_comparisons"]["Arm5_SmartShunt_D21_Ideal"]["vs_Arm3_PreserFlo70"]["hyp_layerA_rd"],
    }

    out = {
        "phenotype_matrix": matrix,
        "variance_structural_sensitivity": structural_sens,
    }
    (OUT3B / "trial3_phenotype_sensitivity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Trial 3 Complete -> outputs/gate3b/trial3_phenotype_sensitivity.json")
    print("V2a vs V2b Rank Concordance: WGA18 rho =", structural_sens["rank_spearman_wga18"], "| WGA14 rho =", structural_sens["rank_spearman_wga14"])


if __name__ == "__main__":
    main()
