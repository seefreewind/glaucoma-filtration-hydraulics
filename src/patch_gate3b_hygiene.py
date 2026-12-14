"""Gate 4A Task 1: Pre-Manuscript Hygiene Patch for Gate 3B Outputs.

Strictly read-only on data/real/*.csv, outputs/gate3a/best_gate3a_idata.nc, and
outputs/gate3b/variance_engine_locked.json.

Fixes 3 reviewer-level micro-details:
1. Exports exact Trial 1 decomposition explaining Pure-Geometry Sweep (-6.5% / -13.7%) vs
   Commercial Device Benchmarks (including empirical procedure-level ceiling offsets & Layer B hypotony).
2. Re-runs Trial 2 ripcord release-window sensitivity (Day 14 vs Day 21 vs Day 30) on a dense early
   monitoring grid [1, 7, 14, 21, 28, 35, 42, 90, 180, 365, 540, 730, 1095] days to eliminate
   discrete grid-aliasing artifacts, and refreshes fig3_smart_shunt_virtual_rct.png/.pdf.
3. Enforces biostatistical NNT/NNH reporting rule: report NNT/NNH ONLY when 90% CrI strictly
   excludes 0; otherwise mark 'NS (90% CrI spans 0)'.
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
from src.plot_gate3b_figures import plot_fig3_smart_shunt_rct
from src.render_gate3b_report import render_gate3b_report

OUT3B = Path("outputs/gate3b")
DENSE_T_SCHED = np.array([1.0, 7.0, 14.0, 21.0, 28.0, 35.0, 42.0, 90.0, 180.0, 365.0, 540.0, 730.0, 1095.0], dtype=float)


def _apply_strict_nnt_rule(rd_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Biostatistical rule: only compute NNT/NNH when 90% CrI strictly excludes 0."""
    lo = float(rd_dict["cri5_pct"])
    hi = float(rd_dict["cri95_pct"])
    mean_d = float(rd_dict["rd_mean_pct"])
    sig = (lo > 0.0) or (hi < 0.0)
    out = dict(rd_dict)
    out["statistically_excludes_zero_90cri"] = sig
    if sig and abs(mean_d) >= 0.5:
        out["nnt_or_nnh"] = round(100.0 / abs(mean_d), 1)
        out["nnt_display"] = f"NNT/H={out['nnt_or_nnh']}"
    else:
        out["nnt_or_nnh"] = None
        out["nnt_display"] = "NS (90% CrI spans 0)"
    return out


def patch_trial1_decomposition() -> Dict[str, Any]:
    t1 = json.loads((OUT3B / "trial1_pareto_atlas.json").read_text(encoding="utf-8"))
    px = t1["lumen_45um_paradox"]
    b_map = {b["id"]: b for b in t1["commercial_benchmarks"]}
    x45 = b_map["XEN45_04"]["real_leak"]
    x63 = b_map["XEN63_04"]["real_leak"]

    decomp = {
        "mmc_conc": 0.4,
        "pure_geometry_sweep_controlled_bleb_L6mm": {
            "description": "Holds procedure bleb-ceiling offset constant (PreserFlo reference, sponge route, L=6.0 mm) and varies ONLY lumen diameter d = 45 vs 63 um.",
            "d45_wga18_2y_pct": px["real_leak_45_vs_63"]["wga18_2y_45_vs_63"][0],
            "d63_wga18_2y_pct": px["real_leak_45_vs_63"]["wga18_2y_45_vs_63"][1],
            "diff_45_minus_63_wga18_pct": px["steady_state_wga18_2y_penalty_45_minus_63_pct"],
            "d45_wga14_2y_pct": px["real_leak_45_vs_63"]["wga14_2y_45_vs_63"][0],
            "d63_wga14_2y_pct": px["real_leak_45_vs_63"]["wga14_2y_45_vs_63"][1],
            "diff_45_minus_63_wga14_pct": px["steady_state_wga14_2y_penalty_45_minus_63_pct"],
            "d45_hypB_pct": px["real_leak_45_vs_63"]["hyp_layerB_45_vs_63"][0],
            "d63_hypB_pct": px["real_leak_45_vs_63"]["hyp_layerB_45_vs_63"][1],
        },
        "commercial_device_benchmarks_empirical_bleb_offsets": {
            "description": "Applies each device's full empirical posterior bleb-ceiling offset (delta_r_XEN45 vs delta_r_XEN63, ab-interno injection route) estimated from clinical cohorts.",
            "xen45_wga18_2y_pct": x45["wga18_2y_pct"]["mean"],
            "xen63_wga18_2y_pct": x63["wga18_2y_pct"]["mean"],
            "diff_xen45_minus_xen63_wga18_pct": round(x45["wga18_2y_pct"]["mean"] - x63["wga18_2y_pct"]["mean"], 2),
            "xen45_wga14_2y_pct": x45["wga14_2y_pct"]["mean"],
            "xen63_wga14_2y_pct": x63["wga14_2y_pct"]["mean"],
            "diff_xen45_minus_xen63_wga14_pct": round(x45["wga14_2y_pct"]["mean"] - x63["wga14_2y_pct"]["mean"], 2),
            "xen45_hypB_pct": x45["hyp_layerB_pct"]["mean"],
            "xen63_hypB_pct": x63["hyp_layerB_pct"]["mean"],
            "xen45_iop2y_mmhg": x45["iop_2y_mmhg"]["mean"],
            "xen63_iop2y_mmhg": x63["iop_2y_mmhg"]["mean"],
        },
        "biophysical_reconciliation": (
            "In the pure-geometry sweep (fixed bleb biology), widening 45 -> 63 um raises 2-year WGA <=18 mmHg by +6.5% "
            "and <=14 mmHg by +13.7%. In the commercial benchmark comparison, XEN 63 still achieves lower 2-year IOP "
            "(11.65 vs 14.12 mmHg) and higher strict <=14 mmHg success (41.9% vs 33.3%, +8.6%), but its much higher "
            "persistent early hypotony rate (Layer B: 21.6% vs 7.7%) deducts directly from WGA <=18 mmHg composite "
            "survival, causing commercial XEN 45 (63.9%) to slightly edge out XEN 63 (60.6%) on the loose <=18 mmHg composite."
        ),
    }
    (OUT3B / "trial1_geometry_vs_commercial_decomposition.json").write_text(json.dumps(decomp, indent=2), encoding="utf-8")
    return decomp


def patch_trial2_dense_release_and_nnt() -> Dict[str, Any]:
    t2 = json.loads((OUT3B / "trial2_smart_shunt_rct.json").read_text(encoding="utf-8"))

    # 1. Apply strict NNT/NNH rule across all paired comparisons in Trial 2
    for mmc_k, stratum in t2["strata"].items():
        for smart_id, comps in stratum["paired_comparisons"].items():
            for ref_k, metrics in comps.items():
                for m_k, rd_val in metrics.items():
                    metrics[m_k] = _apply_strict_nnt_rule(rd_val)

    # 2. Re-run release-window sensitivity on DENSE early grid [1, 7, 14, 21, 28, 35, 42, 90, 180, 365, 540, 730, 1095]
    # Note: early hypotony Layer A evaluates D1-D42 (indices 0..6); Layer B evaluates consecutive early pairs
    # (D7&D14, D14&D21, D21&D28, D28&D35, D35&D42) so post-release drops at Day 14, 21, or 30 are cleanly resolved!
    post = load_posterior_draws(n_draws=200)
    var_rec = load_variance_engine()
    crn = build_paired_cohort_crn(n_draws=200, n_eyes=500, n_t=len(DENSE_T_SCHED), seed=40404)

    # Custom dense evaluation helper for release sensitivity
    from src.physics import DEFAULT_BETA_MED, DEFAULT_P_EV, DEFAULT_P_SUB, DEFAULT_Q_IN_0, DEFAULT_Q_U, compute_baseline_rtm
    from src.prepare_gate2b_inputs import MMC_REF
    from src.virtual_patient_calibrator_v2 import anchor_sigma_log_rtm_exact
    import math

    vp = var_rec["params"]
    S = post["n_draws"]
    t_row = DENSE_T_SCHED[None, None, :]
    r_tm_0 = float(compute_baseline_rtm(25.0, n_med_baseline=0.0))
    sig_rtm = anchor_sigma_log_rtm_exact(25.0, 4.5, vp["sigma_log_qin"], vp["sigma_meas"])
    r_tm_i = r_tm_0 * np.exp(sig_rtm * crn["z_tm"] - 0.5 * sig_rtm ** 2)
    q_in0_i = DEFAULT_Q_IN_0 * np.exp(vp["sigma_log_qin"] * crn["z_q"] - 0.5 * vp["sigma_log_qin"] ** 2)
    iop_base_i = DEFAULT_P_EV + np.maximum(q_in0_i - DEFAULT_Q_U, 0.15) * r_tm_i + vp["sigma_meas"] * crn["z_base_meas"]
    q_net_post = np.maximum(q_in0_i - DEFAULT_Q_U, 0.05)[:, :, None]

    log_dr_pop = post["log_delta_r_ref"] - post["gamma_r_mmc"] * (0.4 - MMC_REF) + post["delta_r_PreserFlo"]
    delta_r_pop = np.exp(log_dr_pop)
    r_b0_i = post["r_bleb_0"][:, None] * np.exp(vp["sigma_log_r0"] * crn["z_r0"] - 0.5 * vp["sigma_log_r0"] ** 2)
    r_max_i = r_b0_i + delta_r_pop[:, None] * np.exp(vp["sigma_log_rmax"] * crn["z_rm"] - 0.5 * vp["sigma_log_rmax"] ** 2)
    logit_p = vp["logit_p_encap_ref"] - vp["beta_encap_mmc"] * (0.4 - MMC_REF)
    p_encap = 1.0 / (1.0 + math.exp(-float(np.clip(logit_p, -12.0, 12.0))))
    is_encap = crn["u_encap"] < p_encap
    r_max_i = np.where(is_encap, r_b0_i + delta_r_pop[:, None] * vp["encap_rmax_mult"] * np.exp(0.35 * crn["z_rm"]), r_max_i)
    k_i = np.exp(post["log_k_ref"])[:, None] * np.exp(0.40 * crn["z_k"] - 0.5 * 0.40 ** 2)
    r_bleb_t = r_max_i[:, :, None] - (r_max_i[:, :, None] - r_b0_i[:, :, None]) * np.exp(-k_i[:, :, None] * t_row)

    dense_sens = {}
    for open_d in [14.0, 21.0, 30.0]:
        r_dev_t = np.where(t_row < open_d, 5.589439, 1.352365)
        r_surg = r_dev_t + r_bleb_t
        r_tm_3d = r_tm_i[:, :, None]
        y = (q_net_post * r_tm_3d * r_surg + DEFAULT_P_EV * r_surg + DEFAULT_P_SUB * r_tm_3d) / (r_tm_3d + r_surg) + vp["sigma_meas"] * crn["z_meas"]

        # Dense Layer A: any early visit D1..D42 < 6 mmHg
        hyp_A_s = 100.0 * np.mean(np.min(y[:, :, 0:7], axis=2) < 6.0, axis=1)
        # Dense Layer B: ANY consecutive weekly early pair (D7&D14, D14&D21, D21&D28, D28&D35, D35&D42) both < 6 mmHg
        consec = np.zeros_like(y[:, :, 0], dtype=bool)
        for j in range(1, 6):
            consec |= (y[:, :, j] < 6.0) & (y[:, :, j + 1] < 6.0)
        hyp_B_s = 100.0 * np.mean(consec, axis=1)
        no_hyp = ~consec

        ok18 = (y >= 5.5) & (y <= 18.0) & (y <= 0.80 * iop_base_i[:, :, None])
        ok14 = (y >= 5.5) & (y <= 14.0) & (y <= 0.80 * iop_base_i[:, :, None])
        # M3=idx7, M6=idx8, M12=idx9, M18=idx10, M24=idx11
        w18_2y = 100.0 * np.mean(no_hyp & np.all(ok18[:, :, 7:12], axis=2), axis=1)
        w14_2y = 100.0 * np.mean(no_hyp & np.all(ok14[:, :, 7:12], axis=2), axis=1)
        # First post-release visit mean IOP (next scheduled visit >= open_d)
        first_post_idx = int(np.argmax(DENSE_T_SCHED >= open_d))
        iop_post_open = np.mean(y[:, :, first_post_idx], axis=1)

        def _summ(a):
            lo, hi = np.percentile(a, [5.0, 95.0])
            return {"mean": round(float(np.mean(a)), 3), "cri5": round(float(lo), 3), "cri95": round(float(hi), 3)}

        dense_sens[f"Day_{int(open_d)}"] = {
            "open_day": int(open_d),
            "first_post_release_visit_day": int(DENSE_T_SCHED[first_post_idx]),
            "first_post_release_iop_mmhg": _summ(iop_post_open),
            "hyp_layerA_pct": _summ(hyp_A_s),
            "hyp_layerB_pct": _summ(hyp_B_s),
            "wga18_2y_pct": _summ(w18_2y),
            "wga14_2y_pct": _summ(w14_2y),
        }

    t2["release_day_sensitivity_dense_grid_days"] = DENSE_T_SCHED.tolist()
    t2["release_day_sensitivity_mmc04"] = dense_sens
    (OUT3B / "trial2_smart_shunt_rct.json").write_text(json.dumps(t2, indent=2), encoding="utf-8")

    # Also apply strict NNT rule to trial3 structural sensitivity RDs
    t3 = json.loads((OUT3B / "trial3_phenotype_sensitivity.json").read_text(encoding="utf-8"))
    for k in ["smart_vs_xen45_wga18_rd_v2a", "smart_vs_xen45_wga18_rd_v2b", "smart_vs_pf70_hypA_rd_v2a", "smart_vs_pf70_hypA_rd_v2b"]:
        t3["variance_structural_sensitivity"][k] = _apply_strict_nnt_rule(t3["variance_structural_sensitivity"][k])
    (OUT3B / "trial3_phenotype_sensitivity.json").write_text(json.dumps(t3, indent=2), encoding="utf-8")
    return dense_sens


def main() -> None:
    decomp = patch_trial1_decomposition()
    dense_sens = patch_trial2_dense_release_and_nnt()
    plot_fig3_smart_shunt_rct()
    print("Trial 1 Decomposition saved.")
    print("Dense Release-Window Sensitivity (D14 vs D21 vs D30):")
    for k, v in dense_sens.items():
        print(f"  {k} (first post-open visit D{v['first_post_release_visit_day']}, IOP={v['first_post_release_iop_mmhg']['mean']:.2f}): HypA={v['hyp_layerA_pct']['mean']:.1f}%, HypB={v['hyp_layerB_pct']['mean']:.2f}%, WGA18_2y={v['wga18_2y_pct']['mean']:.1f}%")


if __name__ == "__main__":
    main()
