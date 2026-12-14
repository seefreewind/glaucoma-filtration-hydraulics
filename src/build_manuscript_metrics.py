"""
Gate 4A — Task 3: Single-Source-of-Truth Manuscript Metrics & LaTeX Macros Builder.

Reads all frozen Gate 1 – Gate 3B JSON artifacts (read-only) and produces:
  1. manuscript/manuscript_metrics.json
  2. manuscript/metrics_macros.tex  (strictly ASCII [A-Za-z]+ \\newcommand macros)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Tuple


def _load(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fmt_pm(d: Dict[str, Any], nd: int = 2) -> str:
    return f"{d['mean']:.{nd}f} ({d['hdi_5']:.{nd}f} to {d['hdi_95']:.{nd}f})"


def _fmt_cri(d: Dict[str, Any], mean_key: str, lo_key: str, hi_key: str, nd: int = 1) -> str:
    return f"{d[mean_key]:.{nd}f} ({d[lo_key]:.{nd}f} to {d[hi_key]:.{nd}f})"


def build_metrics() -> Tuple[Dict[str, Any], Dict[str, str]]:
    g2a_master = _load("outputs/gate2a_master_validation.json")
    g2b_comp = _load("outputs/gate2b/model_comparison_summary.json")
    g2b_mech = _load("outputs/gate2b/mechanistic_audit.json")
    g2b_ext = _load("outputs/gate2b/external_validation_results.json")
    g3a_comp = _load("outputs/gate3a/transient_model_comparison.json")
    g3a_loso = _load("outputs/gate3a/transient_loso_cv.json")
    g3a_m60 = _load("outputs/gate3a/panarelli_m60_transient_comparison.json")
    g3b_var = _load("outputs/gate3b/variance_engine_locked.json")
    g3b_t1 = _load("outputs/gate3b/trial1_pareto_atlas.json")
    g3b_t1_dec = _load("outputs/gate3b/trial1_geometry_vs_commercial_decomposition.json")
    g3b_t2 = _load("outputs/gate3b/trial2_smart_shunt_rct.json")
    g3b_t3 = _load("outputs/gate3b/trial3_phenotype_sensitivity.json")

    trn = g3a_comp["models"]["M1c_TransientMech"]
    trn_p = trn["posterior_summary"]
    m1c_static = g3a_comp["models"]["M1c_CeilingOnly"]
    v2b = g3b_var["V2b_EncapsulationMixture"]
    v2a = g3b_var["V2a_UnimodalLogNormal"]

    m60_trn = g3a_m60["M1c_TransientMech"]
    m60_pf = next(a for a in m60_trn["arms"] if a["procedure"] == "PreserFlo")
    m60_trab = next(a for a in m60_trn["arms"] if a["procedure"] == "Trab")

    t2_04 = g3b_t2["strata"]["MMC_04"]
    arms04 = t2_04["arms"]
    pc_ideal = t2_04["paired_comparisons"]["Arm5_SmartShunt_D21_Ideal"]
    pc_pfleak = t2_04["paired_comparisons"]["Arm5b_SmartShunt_D21_PFLeak"]
    t2_dense = g3b_t2["release_day_sensitivity_mmc04"]

    t1_pure = g3b_t1_dec["pure_geometry_sweep_controlled_bleb_L6mm"]
    t1_comm = g3b_t1_dec["commercial_device_benchmarks_empirical_bleb_offsets"]
    t1_paradox = g3b_t1["lumen_45um_paradox"]

    t3_var = g3b_t3["variance_structural_sensitivity"]

    metrics: Dict[str, Any] = {
        "dataset": {
            "n_studies": int(g2a_master["n_studies"]),
            "n_arms": int(g2a_master["n_arms"]),
            "n_eyes": int(g2a_master["total_eyes"]),
            "n_rows": int(g2a_master["n_rows"]),
            "tan2024_mae_mmhg": float(g2b_ext["tier2_tan_2024_registry"]["mae_mmhg"]),
        },
        "physics_shunt_resistance_mmhg_min_per_uL": {
            "XEN45": 5.59,
            "XEN63": 1.46,
            "PreserFlo": 1.35,
            "Trab": 0.00,
        },
        "gate2b_static_comparison": {
            "delta_elpd_m2_minus_m1c": float(g2b_mech["m2_flow_feedback"]["delta_elpd_m2_minus_best_m1"]),
            "delta_elpd_m1c_minus_ablation": float(g2b_mech["shunt_physics_ablation"]["delta_elpd_loo_phys_minus_abl"]),
        },
        "gate3a_transient_model": {
            "elpd_loo": float(trn["elpd_loo"]),
            "elpd_loo_se": float(trn["elpd_loo_se"]),
            "static_m1c_elpd_loo": float(m1c_static["elpd_loo"]),
            "delta_elpd_vs_static_m1c": float(g3a_comp["paired_trn_vs_m1c"]["delta_elpd"]),
            "delta_elpd_vs_static_m1c_se": float(g3a_comp["paired_trn_vs_m1c"]["dse"]),
            "delta_elpd_vs_ablation": float(g3a_comp["paired_trn_vs_ablation"]["delta_elpd"]),
            "delta_elpd_vs_ablation_se": float(g3a_comp["paired_trn_vs_ablation"]["dse"]),
            "in_sample_rmse_mmhg": float(trn["in_sample_rmse_mmhg"]),
            "rmse_early_le30d_mmhg": float(trn["rmse_early_le30d"]),
            "rmse_late_ge180d_mmhg": float(trn["rmse_late_ge180d"]),
            "rmse_trab_early_le30d_mmhg": float(trn["rmse_trab_early_le30d"]),
            "static_rmse_early_le30d_mmhg": float(m1c_static["rmse_early_le30d"]),
            "loso_rmse_mmhg": float(g3a_loso["overall_loso_rmse_mmhg"]),
            "loso_mae_mmhg": float(g3a_loso["overall_loso_mae_mmhg"]),
            "loso_90_coverage": float(g3a_loso["overall_loso_90_coverage"]),
            "panarelli_m60_mae_mmhg": float(m60_trn["mae_mmhg"]),
            "panarelli_m60_pf_obs": float(m60_pf["obs_m60_iop"]),
            "panarelli_m60_pf_pred": float(m60_pf["pred_m60_mean"]),
            "panarelli_m60_pf_err": float(m60_pf["abs_err_mmhg"]),
            "panarelli_m60_trab_obs": float(m60_trab["obs_m60_iop"]),
            "panarelli_m60_trab_pred": float(m60_trab["pred_m60_mean"]),
            "panarelli_m60_trab_err": float(m60_trab["abs_err_mmhg"]),
            "posterior": {
                k: {
                    "mean": float(trn_p[k]["mean"]),
                    "hdi_5": float(trn_p[k]["hdi_5%"]),
                    "hdi_95": float(trn_p[k]["hdi_95%"]),
                }
                for k in [
                    "r_bleb_0", "delta_r_ref", "k_fib_ref", "gamma_r_mmc",
                    "eta_r_inj", "r_flap_inf", "delta_r_suture", "tau_lysis",
                    "g_leak_xen", "g_leak_pf", "tau_leak", "sigma_res",
                ]
            },
        },
        "gate3b_variance_engine": {
            "v2b_loglik": float(v2b["chi2_loglik"]),
            "v2a_loglik": float(v2a["chi2_loglik"]),
            "delta_loglik_v2b_minus_v2a": float(g3b_var["nested_delta_loglik_v2b_minus_v2a"]),
            "delta_aic_v2b_minus_v2a": float(g3b_var["delta_aic_v2b_minus_v2a"]),
            "v2b_sd_rmse_mmhg": float(v2b["sd_rmse_mmhg"]),
            "v2b_spearman_rho": float(v2b["spearman_rho"]),
            "v2b_calibration_slope": float(v2b["calibration_slope"]),
            "v2b_raw_neg_iop_pct": float(v2b["raw_neg_iop_pct"]),
            "v2b_boundary_hits": len(v2b["boundary_hits"]),
        },
        "trial1_pareto": {
            "pure_d45_wga18_pct": float(t1_pure["d45_wga18_2y_pct"]),
            "pure_d63_wga18_pct": float(t1_pure["d63_wga18_2y_pct"]),
            "pure_diff_wga18_pct": float(t1_pure["diff_45_minus_63_wga18_pct"]),
            "pure_d45_wga14_pct": float(t1_pure["d45_wga14_2y_pct"]),
            "pure_d63_wga14_pct": float(t1_pure["d63_wga14_2y_pct"]),
            "pure_diff_wga14_pct": float(t1_pure["diff_45_minus_63_wga14_pct"]),
            "leak_erosion_hypA_pct_pts": float(t1_paradox["leak_erosion_of_45um_hypotony_advantage_pct"]),
            "comm_xen45_wga18_pct": float(t1_comm["xen45_wga18_2y_pct"]),
            "comm_xen63_wga18_pct": float(t1_comm["xen63_wga18_2y_pct"]),
            "comm_xen45_wga14_pct": float(t1_comm["xen45_wga14_2y_pct"]),
            "comm_xen63_wga14_pct": float(t1_comm["xen63_wga14_2y_pct"]),
            "comm_xen45_hypB_pct": float(t1_comm["xen45_hypB_pct"]),
            "comm_xen63_hypB_pct": float(t1_comm["xen63_hypB_pct"]),
        },
        "trial2_smart_shunt_mmc04": {
            "n_posterior_draws": int(g3b_t2["n_posterior_draws"]),
            "n_eyes_per_draw": int(g3b_t2["n_eyes_per_draw"]),
            "total_trajectories_per_arm": int(g3b_t2["total_trajectories_per_arm"]),
            "arms": {
                k: {
                    "wga18_2y_pct": float(v["wga18_2y_pct"]["mean"]),
                    "wga14_2y_pct": float(v["wga14_2y_pct"]["mean"]),
                    "hypA_pct": float(v["hyp_layerA_pct"]["mean"]),
                    "hypB_pct": float(v["hyp_layerB_pct"]["mean"]),
                    "iop_2y_mean": float(v["iop_2y_mmhg"]["mean"]),
                }
                for k, v in arms04.items()
            },
            "smart_ideal_vs_pf70_wga18_rd_pct": float(pc_ideal["vs_Arm3_PreserFlo70"]["wga18_2y_rd"]["rd_mean_pct"]),
            "smart_ideal_vs_pf70_wga18_nnt": pc_ideal["vs_Arm3_PreserFlo70"]["wga18_2y_rd"]["nnt_display"],
            "smart_ideal_vs_pf70_hypA_rd_pct": float(pc_ideal["vs_Arm3_PreserFlo70"]["hyp_layerA_rd"]["rd_mean_pct"]),
            "smart_ideal_vs_pf70_hypA_nnt": pc_ideal["vs_Arm3_PreserFlo70"]["hyp_layerA_rd"]["nnt_display"],
            "smart_ideal_vs_pf70_hypB_rd_pct": float(pc_ideal["vs_Arm3_PreserFlo70"]["hyp_layerB_rd"]["rd_mean_pct"]),
            "smart_ideal_vs_pf70_hypB_nnt": pc_ideal["vs_Arm3_PreserFlo70"]["hyp_layerB_rd"]["nnt_display"],
            "smart_ideal_vs_xen45_wga18_rd_pct": float(pc_ideal["vs_Arm1_XEN45"]["wga18_2y_rd"]["rd_mean_pct"]),
            "smart_ideal_vs_xen45_wga18_nnt": pc_ideal["vs_Arm1_XEN45"]["wga18_2y_rd"]["nnt_display"],
            "smart_ideal_vs_xen45_wga14_rd_pct": float(pc_ideal["vs_Arm1_XEN45"]["wga14_2y_rd"]["rd_mean_pct"]),
            "smart_ideal_vs_xen45_wga14_nnt": pc_ideal["vs_Arm1_XEN45"]["wga14_2y_rd"]["nnt_display"],
            "smart_ideal_vs_trab_wga18_rd_pct": float(pc_ideal["vs_Arm4_Trab"]["wga18_2y_rd"]["rd_mean_pct"]),
            "smart_ideal_vs_trab_wga18_nnt": pc_ideal["vs_Arm4_Trab"]["wga18_2y_rd"]["nnt_display"],
            "smart_pfleak_vs_pf70_hypA_rd_pct": float(pc_pfleak["vs_Arm3_PreserFlo70"]["hyp_layerA_rd"]["rd_mean_pct"]),
            "dense_release_window": {
                k: {
                    "hypA_pct": float(v["hyp_layerA_pct"]["mean"]),
                    "hypB_pct": float(v["hyp_layerB_pct"]["mean"]),
                    "wga18_2y_pct": float(v["wga18_2y_pct"]["mean"]),
                    "first_post_open_day": int(v["first_post_release_visit_day"]),
                }
                for k, v in t2_dense.items()
            },
        },
        "trial3_phenotypes": {
            "v2a_vs_v2b_spearman_wga18": float(t3_var["rank_spearman_wga18"]),
            "v2a_vs_v2b_spearman_wga14": float(t3_var["rank_spearman_wga14"]),
        },
    }

    # Build flat LaTeX macro table (strictly ASCII letters [A-Za-z]+ only!)
    macros: Dict[str, str] = {
        "MasterStudies": f"{metrics['dataset']['n_studies']}",
        "MasterArms": f"{metrics['dataset']['n_arms']}",
        "MasterEyes": f"{metrics['dataset']['n_eyes']:,}",
        "MasterObsRows": f"{metrics['dataset']['n_rows']}",
        "ResXenFortyFive": "5.59",
        "ResXenSixtyThree": "1.46",
        "ResPreserFlo": "1.35",
        "DeltaElpdFlowFeedback": f"{metrics['gate2b_static_comparison']['delta_elpd_m2_minus_m1c']:+.2f}",
        "TrnElpdLoo": f"{metrics['gate3a_transient_model']['elpd_loo']:.1f}",
        "StaticElpdLoo": f"{metrics['gate3a_transient_model']['static_m1c_elpd_loo']:.1f}",
        "DeltaElpdTrnVsStatic": f"+{metrics['gate3a_transient_model']['delta_elpd_vs_static_m1c']:.1f}",
        "DeltaElpdTrnVsStaticSE": f"{metrics['gate3a_transient_model']['delta_elpd_vs_static_m1c_se']:.1f}",
        "DeltaElpdTrnVsAblation": f"+{metrics['gate3a_transient_model']['delta_elpd_vs_ablation']:.1f}",
        "DeltaElpdTrnVsAblationSE": f"{metrics['gate3a_transient_model']['delta_elpd_vs_ablation_se']:.1f}",
        "TrnInSampleRMSE": f"{metrics['gate3a_transient_model']['in_sample_rmse_mmhg']:.2f}",
        "TrnEarlyRMSE": f"{metrics['gate3a_transient_model']['rmse_early_le30d_mmhg']:.2f}",
        "StaticEarlyRMSE": f"{metrics['gate3a_transient_model']['static_rmse_early_le30d_mmhg']:.2f}",
        "TrnLateRMSE": f"{metrics['gate3a_transient_model']['rmse_late_ge180d_mmhg']:.2f}",
        "TrnLosoRMSE": f"{metrics['gate3a_transient_model']['loso_rmse_mmhg']:.2f}",
        "TrnLosoMAE": f"{metrics['gate3a_transient_model']['loso_mae_mmhg']:.2f}",
        "TrnLosoCovNinety": f"{metrics['gate3a_transient_model']['loso_90_coverage'] * 100:.1f}",
        "PanarelliFiveYrMAE": f"{metrics['gate3a_transient_model']['panarelli_m60_mae_mmhg']:.2f}",
        "PanarelliFiveYrPFObs": f"{metrics['gate3a_transient_model']['panarelli_m60_pf_obs']:.1f}",
        "PanarelliFiveYrPFPred": f"{metrics['gate3a_transient_model']['panarelli_m60_pf_pred']:.2f}",
        "PanarelliFiveYrPFErr": f"{metrics['gate3a_transient_model']['panarelli_m60_pf_err']:.2f}",
        "PanarelliFiveYrTrabObs": f"{metrics['gate3a_transient_model']['panarelli_m60_trab_obs']:.1f}",
        "PanarelliFiveYrTrabPred": f"{metrics['gate3a_transient_model']['panarelli_m60_trab_pred']:.2f}",
        "PanarelliFiveYrTrabErr": f"{metrics['gate3a_transient_model']['panarelli_m60_trab_err']:.2f}",
        "TanNoMmcMAE": f"{metrics['dataset']['tan2024_mae_mmhg']:.2f}",
        "PostTauLeakDays": f"{trn_p['tau_leak']['mean']:.1f}",
        "PostTauLysisDays": f"{trn_p['tau_lysis']['mean']:.1f}",
        "PostDeltaRSuture": f"{trn_p['delta_r_suture']['mean']:.2f}",
        "PostGLeakXen": f"{trn_p['g_leak_xen']['mean']:.2f}",
        "PostGLeakPF": f"{trn_p['g_leak_pf']['mean']:.2f}",
        "PostGammaMmc": f"{trn_p['gamma_r_mmc']['mean']:.2f}",
        "PostSigmaRes": f"{trn_p['sigma_res']['mean']:.2f}",
        "VarDeltaLogLik": f"+{metrics['gate3b_variance_engine']['delta_loglik_v2b_minus_v2a']:.2f}",
        "VarDeltaAIC": f"{metrics['gate3b_variance_engine']['delta_aic_v2b_minus_v2a']:.2f}",
        "VarSdRMSE": f"{metrics['gate3b_variance_engine']['v2b_sd_rmse_mmhg']:.2f}",
        "VarSpearmanRho": f"{metrics['gate3b_variance_engine']['v2b_spearman_rho']:.3f}",
        "VarRawNegIopPct": f"{metrics['gate3b_variance_engine']['v2b_raw_neg_iop_pct']:.4f}",
        "TrialTrajPerArm": f"{metrics['trial2_smart_shunt_mmc04']['total_trajectories_per_arm']:,}",
        "PureLumenDiffWgaEighteen": f"{metrics['trial1_pareto']['pure_diff_wga18_pct']:+.1f}",
        "PureLumenDiffWgaFourteen": f"{metrics['trial1_pareto']['pure_diff_wga14_pct']:+.1f}",
        "LeakErosionFortyFivePctPts": f"{metrics['trial1_pareto']['leak_erosion_hypA_pct_pts']:.1f}",
        "SmartShuntWgaEighteen": f"{arms04['Arm5_SmartShunt_D21_Ideal']['wga18_2y_pct']['mean']:.1f}",
        "SmartShuntWgaFourteen": f"{arms04['Arm5_SmartShunt_D21_Ideal']['wga14_2y_pct']['mean']:.1f}",
        "SmartShuntHypA": f"{arms04['Arm5_SmartShunt_D21_Ideal']['hyp_layerA_pct']['mean']:.1f}",
        "SmartShuntHypB": f"{arms04['Arm5_SmartShunt_D21_Ideal']['hyp_layerB_pct']['mean']:.1f}",
        "PreserFloWgaEighteen": f"{arms04['Arm3_PreserFlo70']['wga18_2y_pct']['mean']:.1f}",
        "PreserFloHypA": f"{arms04['Arm3_PreserFlo70']['hyp_layerA_pct']['mean']:.1f}",
        "PreserFloHypB": f"{arms04['Arm3_PreserFlo70']['hyp_layerB_pct']['mean']:.1f}",
        "XenFortyFiveWgaEighteen": f"{arms04['Arm1_XEN45']['wga18_2y_pct']['mean']:.1f}",
        "XenFortyFiveWgaFourteen": f"{arms04['Arm1_XEN45']['wga14_2y_pct']['mean']:.1f}",
        "XenSixtyThreeWgaEighteen": f"{arms04['Arm2_XEN63']['wga18_2y_pct']['mean']:.1f}",
        "XenSixtyThreeWgaFourteen": f"{arms04['Arm2_XEN63']['wga14_2y_pct']['mean']:.1f}",
        "TrabWgaEighteen": f"{arms04['Arm4_Trab']['wga18_2y_pct']['mean']:.1f}",
        "TrabWgaFourteen": f"{arms04['Arm4_Trab']['wga14_2y_pct']['mean']:.1f}",
        "SmartVsPfWgaEighteenRD": f"{metrics['trial2_smart_shunt_mmc04']['smart_ideal_vs_pf70_wga18_rd_pct']:+.1f}",
        "SmartVsPfHypARD": f"{metrics['trial2_smart_shunt_mmc04']['smart_ideal_vs_pf70_hypA_rd_pct']:+.1f}",
        "SmartVsPfHypBRD": f"{metrics['trial2_smart_shunt_mmc04']['smart_ideal_vs_pf70_hypB_rd_pct']:+.1f}",
        "SmartVsXenWgaEighteenRD": f"{metrics['trial2_smart_shunt_mmc04']['smart_ideal_vs_xen45_wga18_rd_pct']:+.1f}",
        "SmartVsXenWgaFourteenRD": f"{metrics['trial2_smart_shunt_mmc04']['smart_ideal_vs_xen45_wga14_rd_pct']:+.1f}",
        "SmartVsTrabWgaEighteenRD": f"{metrics['trial2_smart_shunt_mmc04']['smart_ideal_vs_trab_wga18_rd_pct']:+.1f}",
        "DenseDayFourteenHypA": f"{t2_dense['Day_14']['hyp_layerA_pct']['mean']:.1f}",
        "DenseDayTwentyOneHypA": f"{t2_dense['Day_21']['hyp_layerA_pct']['mean']:.1f}",
        "DenseDayThirtyHypA": f"{t2_dense['Day_30']['hyp_layerA_pct']['mean']:.1f}",
        "DenseDayFourteenWgaEighteen": f"{t2_dense['Day_14']['wga18_2y_pct']['mean']:.1f}",
        "DenseDayTwentyOneWgaEighteen": f"{t2_dense['Day_21']['wga18_2y_pct']['mean']:.1f}",
        "DenseDayThirtyWgaEighteen": f"{t2_dense['Day_30']['wga18_2y_pct']['mean']:.1f}",
        "VarSensSpearmanWgaEighteen": f"{metrics['trial3_phenotypes']['v2a_vs_v2b_spearman_wga18']:.2f}",
        "VarSensSpearmanWgaFourteen": f"{metrics['trial3_phenotypes']['v2a_vs_v2b_spearman_wga14']:.2f}",
    }

    # Validate macro names strictly
    for k in macros:
        if not re.fullmatch(r"[A-Za-z]+", k):
            raise ValueError(f"Invalid LaTeX macro name (must be ASCII letters only): {k}")

    return metrics, macros


def main() -> None:
    metrics, macros = build_metrics()
    out_dir = Path("manuscript")
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "manuscript_metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    tex_lines = [
        "% Auto-generated Single-Source-of-Truth Manuscript Metrics Macros",
        "% Source: src/build_manuscript_metrics.py (Gate 4A)",
        "% DO NOT EDIT MANUALLY — regenerate from frozen Gate 1-3B JSON artifacts.",
        "",
    ]
    for name, val in macros.items():
        tex_lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    tex_lines.append("")

    tex_path = out_dir / "metrics_macros.tex"
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")
    print(f"Wrote {json_path} and {tex_path} ({len(macros)} macros).")


if __name__ == "__main__":
    main()
