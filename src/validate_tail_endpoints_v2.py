"""Gate 3A-Patch Task 3: Stratified Hypotony & Longitudinal Cumulative Survival External Validation.

Strictly zero-leakage: consumes only the winning V2 physical multiplicative variance model
(outputs/gate3a_patch/variance_model_comparison_v2.json) and locked Gate 3A mean physics
(outputs/gate3a/best_gate3a_idata.nc). Never refits on hypotony or success endpoints.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

import arviz as az
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.prepare_gate2b_inputs import MMC_REF, prepare_gate2b_data
from src.virtual_patient_calibrator import _extract_mean_params
from src.virtual_patient_calibrator_v2 import simulate_virtual_arm_v2

OUT3A = Path("outputs/gate3a")
OUTP = Path("outputs/gate3a_patch")


def classify_hypotony_layer(defn: str, study_id: str) -> str:
    """Classify arm hypotony definition into Layer A (transient numerical) vs Layer B (persistent/clinical)."""
    s = str(defn).lower()
    if any(k in s for k in ["clinical", "choroidal", "persistent", "consecutive", "extension-phase", "symptomatic"]):
        return "LayerB_Persistent_Clinical"
    return "LayerA_Numerical_Transient"


def _parse_hyp_cutoff(defn: str) -> float:
    s = str(defn).lower()
    if "<= 5" in s or "<=5" in s or "< 5" in s:
        return 5.5
    return 6.0


def _parse_suc_cutoff(defn: str) -> float:
    s = str(defn).lower()
    m = re.search(r"(?:<=|≤|<|6\s*(?:to|-)\s*)(\d{2})", s)
    if m:
        val = float(m.group(1))
        if 12.0 <= val <= 21.0:
            return val
    return 18.0


def main() -> None:
    idata = az.from_netcdf(OUT3A / "best_gate3a_idata.nc")
    train_data = prepare_gate2b_data(meds_mode="postop_zero_anchor")
    mp = _extract_mean_params(idata)

    v2_comp = json.loads((OUTP / "variance_model_comparison_v2.json").read_text(encoding="utf-8"))
    win_name = v2_comp["winning_variance_model"]
    win_rec = v2_comp[win_name]
    vp = win_rec["params"]
    use_encap = bool(win_rec["use_encap_mixture"])

    ep = pd.read_csv("data/real/external_validation_arm_endpoints.csv", dtype={"pmid": str})
    master_arms = train_data["arm_meta"].set_index("arm_id")
    post_df = train_data["post_df"]
    arm_to_idx = {aid: i for i, aid in enumerate(train_data["arm_ids"])}

    # Baselines & terminal meds for non-master arms
    ext_specs = {
        "TAN_XEN45_Registry_NR": (22.4, 7.9, 2.9, 0.30, 1.0, 1.1),
        "TAN_Trab_Registry_NR": (19.9, 8.1, 3.4, 0.30, 0.0, 0.54),
        "BERKACHE_PreserFlo_MMC04": (23.0, 5.2, 4.0, 0.40, 0.0, 0.4),
        "BERKACHE_XEN45_MMC04": (20.0, 5.9, 3.0, 0.40, 1.0, 0.9),
        "BERKACHE_Trab_MMC04": (22.0, 7.4, 3.0, 0.40, 0.0, 0.5),
        "INN005_EXT_PreserFlo_M60": (20.8, 4.9, 3.0, 0.20, 0.0, 1.1),
        "INN005_EXT_Trab_M60": (20.1, 3.9, 3.0, 0.20, 0.0, 0.7),
    }

    # Standard dense longitudinal schedule for continuous virtual-eye trajectories
    # Indices: 0:D1, 1:D7, 2:D14, 3:D30, 4:M3(90), 5:M6(180), 6:M12(365), 7:M24(730), 8:M36(1095), 9:M48(1460), 10:M60(1825)
    t_sched = np.array([1.0, 7.0, 14.0, 30.0, 90.0, 180.0, 365.0, 730.0, 1095.0, 1460.0, 1825.0])

    rows_out: List[Dict[str, Any]] = []
    for r_idx, row in ep.iterrows():
        aid = str(row["arm_id"])
        sid = str(row["study_id"])
        proc = str(row["procedure"])

        if aid in arm_to_idx:
            idx = arm_to_idx[aid]
            b_iop = float(master_arms.loc[aid, "baseline_iop_mean"])
            b_sd = float(master_arms.loc[aid, "baseline_iop_sd"])
            b_meds = float(master_arms.loc[aid, "baseline_meds_at_iop_measurement"])
            mmc_c = float(master_arms.loc[aid, "mmc_conc_mg_ml"])
            r_max = float(mp["r_max_arm"][idx])
            k_m = float(mp["k_arm"][idx])
            sub_m = post_df[post_df["arm_id"] == aid].sort_values("time_day")
            term_meds = float(sub_m["meds_imputed"].iloc[-1])
        else:
            b_iop, b_sd, b_meds, mmc_c, is_inj, term_meds = ext_specs[aid]
            proc_off = {"Trab": 0.0, "PreserFlo": mp["delta_r_PreserFlo"], "XEN45": mp["delta_r_XEN45"], "XEN63": mp["delta_r_XEN63"]}[proc]
            log_dr = mp["log_delta_r_ref"] - mp["gamma_r_mmc"] * (mmc_c - MMC_REF) + mp["eta_r_inj"] * is_inj + proc_off
            r_max = mp["r_bleb_0"] + float(np.exp(log_dr))
            k_m = float(np.exp(mp["log_k_ref"]))

        # Unmedicated continuous trajectory simulation (N_sim = 3,000 eyes)
        sim_nomed = simulate_virtual_arm_v2(
            proc=proc, mmc_conc=mmc_c, base_iop_mean=b_iop, base_iop_sd=b_sd, base_meds_at_iop=b_meds,
            r_max_mean=r_max, k_mean=k_m, t_days=t_sched, meds_at_t=np.zeros_like(t_sched),
            mp=mp, vp=vp, n_sim=3000, seed=75000 + r_idx, use_encap_mixture=use_encap,
        )
        # Medicated trajectory for Qualified Success (meds ramps from 0 at D1-D30 to term_meds at M6-M60)
        meds_qual = np.array([0.0, 0.0, 0.0, 0.0, 0.3 * term_meds, 0.7 * term_meds, term_meds, term_meds, term_meds, term_meds, term_meds])
        sim_qual = simulate_virtual_arm_v2(
            proc=proc, mmc_conc=mmc_c, base_iop_mean=b_iop, base_iop_sd=b_sd, base_meds_at_iop=b_meds,
            r_max_mean=r_max, k_mean=k_m, t_days=t_sched, meds_at_t=meds_qual,
            mp=mp, vp=vp, n_sim=3000, seed=75000 + r_idx, use_encap_mixture=use_encap,
        )

        iop_b = sim_nomed["iop_base"]
        y = sim_nomed["iop_sim"]
        yq = sim_qual["iop_sim"]

        # 1. Stratified early hypotony
        hyp_layer = classify_hypotony_layer(row.get("hypotony_definition", ""), sid)
        hyp_cut = _parse_hyp_cutoff(row.get("hypotony_definition", ""))
        # Layer A: any single early visit D1, D7, D14, D30 below cutoff
        min_early_any = np.min(y[:, 0:4], axis=1)
        pred_hyp_layerA = float(100.0 * np.mean(min_early_any < hyp_cut))
        # Layer B: persistent/clinical hypotony (consecutive early visits D7 & D14 below cutoff, OR severe <4 mmHg at D1-7)
        persist_hyp = ((y[:, 1] < hyp_cut) & (y[:, 2] < hyp_cut)) | ((y[:, 0] < 4.5) & (y[:, 1] < hyp_cut))
        pred_hyp_layerB = float(100.0 * np.mean(persist_hyp))
        pred_hyp_aligned = pred_hyp_layerA if hyp_layer == "LayerA_Numerical_Transient" else pred_hyp_layerB

        # 2. Apples-to-apples success metrics
        suc_cut = _parse_suc_cutoff(row.get("success_definition", ""))

        def _visit_ok(arr_col: np.ndarray) -> np.ndarray:
            return (arr_col >= 5.5) & (arr_col <= suc_cut) & (arr_col <= 0.80 * iop_b)

        # Cross-sectional unmedicated control at M12 (idx 6), M24 (idx 7), M60 (idx 10)
        cs_xsec_12m = float(100.0 * np.mean(_visit_ok(y[:, 6])))
        cs_xsec_24m = float(100.0 * np.mean(_visit_ok(y[:, 7])))
        cs_xsec_60m = float(100.0 * np.mean(_visit_ok(y[:, 10])))

        # Longitudinal cumulative WGA complete success (must pass ALL visits M3..T without persistent hypotony)
        ok_m3 = _visit_ok(y[:, 4])
        ok_m6 = _visit_ok(y[:, 5])
        ok_m12 = _visit_ok(y[:, 6])
        ok_m24 = _visit_ok(y[:, 7])
        ok_m36 = _visit_ok(y[:, 8])
        ok_m48 = _visit_ok(y[:, 9])
        ok_m60 = _visit_ok(y[:, 10])
        no_clin_hyp = ~persist_hyp

        cs_cum_12m = float(100.0 * np.mean(no_clin_hyp & ok_m3 & ok_m6 & ok_m12))
        cs_cum_24m = float(100.0 * np.mean(no_clin_hyp & ok_m3 & ok_m6 & ok_m12 & ok_m24))
        cs_cum_60m = float(100.0 * np.mean(no_clin_hyp & ok_m3 & ok_m6 & ok_m12 & ok_m24 & ok_m36 & ok_m48 & ok_m60))

        # Qualified success (medicated IOP control at M12, M24)
        def _visit_ok_q(arr_col: np.ndarray) -> np.ndarray:
            return (arr_col >= 5.5) & (arr_col <= suc_cut) & (arr_col <= 0.80 * iop_b)

        qs_cum_12m = float(100.0 * np.mean(no_clin_hyp & _visit_ok_q(yq[:, 4]) & _visit_ok_q(yq[:, 5]) & _visit_ok_q(yq[:, 6])))
        qs_cum_24m = float(100.0 * np.mean(no_clin_hyp & _visit_ok_q(yq[:, 4]) & _visit_ok_q(yq[:, 5]) & _visit_ok_q(yq[:, 6]) & _visit_ok_q(yq[:, 7])))

        rows_out.append({
            "cohort_role": str(row["cohort_role"]),
            "study_id": sid,
            "arm_id": aid,
            "procedure": proc,
            "hypotony_layer": hyp_layer,
            "hyp_cutoff": hyp_cut,
            "pred_hyp_aligned_pct": round(pred_hyp_aligned, 2),
            "pred_hyp_layerA_pct": round(pred_hyp_layerA, 2),
            "pred_hyp_layerB_pct": round(pred_hyp_layerB, 2),
            "obs_early_hypotony_pct": row["early_hypotony_rate_pct"],
            "suc_cutoff": suc_cut,
            "pred_xsec_cs_12m_pct": round(cs_xsec_12m, 2),
            "pred_cum_cs_12m_pct": round(cs_cum_12m, 2),
            "obs_cs_12m_pct": row["complete_success_12m_pct"],
            "pred_xsec_cs_24m_pct": round(cs_xsec_24m, 2),
            "pred_cum_cs_24m_pct": round(cs_cum_24m, 2),
            "obs_cs_24m_pct": row["complete_success_24m_pct"],
            "pred_cum_qs_12m_pct": round(qs_cum_12m, 2),
            "obs_qs_12m_pct": row["qualified_success_12m_pct"],
            "pred_cum_qs_24m_pct": round(qs_cum_24m, 2),
            "obs_qs_24m_pct": row["qualified_success_24m_pct"],
            "pred_xsec_cs_60m_pct": round(cs_xsec_60m, 2),
            "pred_cum_cs_60m_pct": round(cs_cum_60m, 2),
        })

    df_out = pd.DataFrame(rows_out)
    df_out.to_csv(OUTP / "tail_validation_v2_arms.csv", index=False)

    def _metrics(sub_df: pd.DataFrame, xcol: str, ycol: str) -> Dict[str, Any]:
        s = sub_df[[xcol, ycol]].dropna()
        if len(s) < 3:
            return {"n": int(len(s)), "spearman_rho": None, "p_value": None, "mae_pct": None}
        x, yv = s[xcol].to_numpy(dtype=float), s[ycol].to_numpy(dtype=float)
        rho, pval = spearmanr(x, yv)
        return {
            "n": int(len(s)),
            "spearman_rho": round(float(rho), 3),
            "p_value": round(float(pval), 4),
            "mae_pct": round(float(np.mean(np.abs(x - yv))), 2),
        }

    layerA_df = df_out[df_out["hypotony_layer"] == "LayerA_Numerical_Transient"]
    layerB_df = df_out[df_out["hypotony_layer"] == "LayerB_Persistent_Clinical"]

    # Panarelli 2026 M60 spotlight (with explicit censoring/medication-restart note)
    p26_rows = df_out[df_out["study_id"] == "PANARELLI_2026_40912402"].to_dict(orient="records")
    brk_rows = df_out[df_out["study_id"] == "BERKACHE_2026_42521085"].to_dict(orient="records")

    summary = {
        "variance_model_used": win_name,
        "hypotony_validation": {
            "all_18_arms_aligned": _metrics(df_out, "pred_hyp_aligned_pct", "obs_early_hypotony_pct"),
            "layerA_numerical_transient": _metrics(layerA_df, "pred_hyp_layerA_pct", "obs_early_hypotony_pct"),
            "layerB_persistent_clinical": _metrics(layerB_df, "pred_hyp_layerB_pct", "obs_early_hypotony_pct"),
        },
        "survival_validation": {
            "complete_12m_cross_sectional": _metrics(df_out, "pred_xsec_cs_12m_pct", "obs_cs_12m_pct"),
            "complete_12m_longitudinal_cum": _metrics(df_out, "pred_cum_cs_12m_pct", "obs_cs_12m_pct"),
            "complete_24m_cross_sectional": _metrics(df_out, "pred_xsec_cs_24m_pct", "obs_cs_24m_pct"),
            "complete_24m_longitudinal_cum": _metrics(df_out, "pred_cum_cs_24m_pct", "obs_cs_24m_pct"),
            "qualified_12m_longitudinal_cum": _metrics(df_out, "pred_cum_qs_12m_pct", "obs_qs_12m_pct"),
            "qualified_24m_longitudinal_cum": _metrics(df_out, "pred_cum_qs_24m_pct", "obs_qs_24m_pct"),
        },
        "berkache_2026_independent_3arm": brk_rows,
        "panarelli_2026_m60_spotlight": {
            "arms": p26_rows,
            "obs_complete_60m_pct": {"INN005_EXT_PreserFlo_M60": 24.0, "INN005_EXT_Trab_M60": 38.0},
            "obs_cumulative_60m_pct": {"INN005_EXT_PreserFlo_M60": 35.0, "INN005_EXT_Trab_M60": 53.0},
            "censoring_note": (
                "Panarelli 2026 M60 complete success (24% MicroShunt vs 38% Trab) reflects 5-year cumulative "
                "censoring for ANY glaucoma medication restart (53% vs 29% on meds by Y5) and surgical reoperation "
                "(36% vs 26% reoperated through Y5), whereas pure unmedicated IOP trajectories without discrete "
                "reoperation/med-restart decision rules predict higher IOP-only survival."
            ),
        },
    }
    (OUTP / "tail_validation_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
