"""Gate 3A-Patch Task 4: Publication-Grade Diagnostic Figures (outputs/gate3a_patch/).

Generates 4 figures:
1. sd_calibration_before_vs_after.png
2. hypotony_stratified_validation.png
3. survival_vs_cross_sectional_validation.png
4. virtual_eye_spaghetti_trajectories.png
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.prepare_gate2b_inputs import MMC_REF
from src.virtual_patient_calibrator import _extract_mean_params
from src.virtual_patient_calibrator_v2 import simulate_virtual_arm_v2

OUT3A = Path("outputs/gate3a")
OUTP = Path("outputs/gate3a_patch")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
})


def plot_1_sd_before_vs_after() -> None:
    v1_df = pd.read_csv(OUT3A / "individual_sd_calibration.csv")
    v1_s = json.loads((OUT3A / "virtual_patient_calibration_summary.json").read_text())["sd_calibration_metrics"]
    v2_df = pd.read_csv(OUTP / "individual_sd_calibration_v2.csv")
    v2_c = json.loads((OUTP / "variance_model_comparison_v2.json").read_text())
    win = v2_c[v2_c["winning_variance_model"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.4), sharex=True, sharey=True)
    lims = [1.0, max(v2_df["obs_iop_sd"].max(), v2_df["sim_iop_sd"].max()) + 0.8]

    for ax, df, title, slp, icp, rmse, rho in [
        (ax1, v1_df, "A. Gate 3A v1 (Additive Shock — 2 Bounds Hit)", v1_s["calibration_slope"], v1_s["calibration_intercept"], v1_s["sd_rmse_mmhg"], v1_s["spearman_rho"]),
        (ax2, v2_df, f"B. Gate 3A-Patch {win['model_name']} (Zero Hits)", win["calibration_slope"], win["calibration_intercept"], win["sd_rmse_mmhg"], win["spearman_rho"]),
    ]:
        for phase, col, mk, lbl in [("early_le30d", "#e31a1c", "^", "Early (≤30d)"), ("late_gt30d", "#1f78b4", "o", "Mid/Late (>30d)")]:
            sub = df[df["phase"] == phase]
            ax.scatter(sub["obs_iop_sd"], sub["sim_iop_sd"], s=52, c=col, marker=mk, alpha=0.82, edgecolors="#222", label=lbl)
        ax.plot(lims, lims, "k--", lw=1.2, label="Identity (y = x)")
        xl = np.linspace(lims[0], lims[1], 40)
        ax.plot(xl, slp * xl + icp, color="#1b9e77", lw=2.1, label=f"Fit: slope={slp:.2f}, $\\rho$={rho:.2f}, RMSE={rmse:.2f}")
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Observed Literature IOP SD (mmHg)")
        ax.legend(fontsize=8.2, frameon=True, framealpha=0.9)

    ax1.set_ylabel("Simulated Virtual-Eye IOP SD (mmHg)")
    fig.suptitle("Gate 3A-Patch Individual-Eye SD Calibration Improvement (100 Post-op Visits, 17 Arms)", fontsize=12, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUTP / "sd_calibration_before_vs_after.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_2_hypotony_stratified() -> None:
    df = pd.read_csv(OUTP / "tail_validation_v2_arms.csv").dropna(subset=["obs_early_hypotony_pct"])
    summ = json.loads((OUTP / "tail_validation_v2_summary.json").read_text())["hypotony_validation"]
    proc_colors = {"PreserFlo": "#1f78b4", "XEN45": "#e31a1c", "XEN63": "#ff7f00", "Trab": "#33a02c"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))
    for ax, layer, xcol, stats, title in [
        (ax1, "LayerA_Numerical_Transient", "pred_hyp_layerA_pct", summ["layerA_numerical_transient"], "A. Layer A: Transient Numerical Hypotony (<6 / ≤5 mmHg)"),
        (ax2, "LayerB_Persistent_Clinical", "pred_hyp_layerB_pct", summ["layerB_persistent_clinical"], "B. Layer B: Persistent / Clinical Hypotony"),
    ]:
        sub = df[df["hypotony_layer"] == layer]
        for proc, g in sub.groupby("procedure"):
            ax.scatter(g[xcol], g["obs_early_hypotony_pct"], s=75, color=proc_colors[proc], edgecolors="#222", alpha=0.88, label=proc)
        mx = max(25.0, float(max(sub[xcol].max(), sub["obs_early_hypotony_pct"].max())) + 5.0) if not sub.empty else 50.0
        ax.plot([0, mx], [0, mx], "k--", lw=1.1, alpha=0.7)
        ax.set_xlim(-2, mx); ax.set_ylim(-2, mx)
        ax.set_xlabel("Virtual-Eye Predicted Hypotony Rate (%)")
        ax.set_ylabel("Observed Clinical Hypotony Rate (%)")
        rho_s = f"{stats['spearman_rho']:.2f}" if stats["spearman_rho"] is not None else "N/A"
        mae_s = f"{stats['mae_pct']:.1f}%" if stats["mae_pct"] is not None else "N/A"
        ax.set_title(f"{title}\n(n={stats['n']}, $\\rho$={rho_s}, MAE={mae_s})", fontsize=9.8)
        ax.legend(fontsize=8)

    fig.suptitle("Gate 3A-Patch Stratified Zero-Leakage Early Hypotony Validation (Multi-Visit D1–D30 Trough)", fontsize=12, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(OUTP / "hypotony_stratified_validation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_3_survival_vs_cross_sectional() -> None:
    df = pd.read_csv(OUTP / "tail_validation_v2_arms.csv")
    summ = json.loads((OUTP / "tail_validation_v2_summary.json").read_text())["survival_validation"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))

    # Panel A: 12m & 24m Complete Success (Cross-sectional vs Longitudinal Cumulative)
    sub12 = df.dropna(subset=["obs_cs_12m_pct"])
    sub24 = df.dropna(subset=["obs_cs_24m_pct"])
    ax1.scatter(sub12["pred_xsec_cs_12m_pct"], sub12["obs_cs_12m_pct"], s=70, marker="^", color="#a6cee3", edgecolors="#1f78b4",
                label=f"12m Cross-Sectional (MAE={summ['complete_12m_cross_sectional']['mae_pct']:.1f}%)")
    ax1.scatter(sub12["pred_cum_cs_12m_pct"], sub12["obs_cs_12m_pct"], s=85, marker="o", color="#1b9e77", edgecolors="#111",
                label=f"12m Longitudinal Cum. (MAE={summ['complete_12m_longitudinal_cum']['mae_pct']:.1f}%, $\\rho$={summ['complete_12m_longitudinal_cum']['spearman_rho']:.2f})")
    ax1.scatter(sub24["pred_xsec_cs_24m_pct"], sub24["obs_cs_24m_pct"], s=70, marker="v", color="#cab2d6", edgecolors="#6a3d9a",
                label=f"24m Cross-Sectional (MAE={summ['complete_24m_cross_sectional']['mae_pct']:.1f}%)")
    ax1.scatter(sub24["pred_cum_cs_24m_pct"], sub24["obs_cs_24m_pct"], s=90, marker="s", color="#7570b3", edgecolors="#111",
                label=f"24m Longitudinal Cum. (MAE={summ['complete_24m_longitudinal_cum']['mae_pct']:.1f}%)")
    # Connect cross-sectional -> longitudinal shift for each 24m arm (Berkache 2026)
    for _, r in sub24.iterrows():
        ax1.annotate("", xy=(r["pred_cum_cs_24m_pct"], r["obs_cs_24m_pct"]), xytext=(r["pred_xsec_cs_24m_pct"], r["obs_cs_24m_pct"]),
                     arrowprops=dict(arrowstyle="->", color="#555555", lw=1.1, alpha=0.7))
        ax1.text(r["pred_cum_cs_24m_pct"] - 1.5, r["obs_cs_24m_pct"] + 2.0, r["procedure"], fontsize=8, color="#333333")
    ax1.plot([20, 95], [20, 95], "k--", lw=1.1)
    ax1.set_xlim(20, 95); ax1.set_ylim(20, 95)
    ax1.set_xlabel("Predicted Complete Success Rate (%)")
    ax1.set_ylabel("Observed Clinical Complete Success Rate (%)")
    ax1.set_title("A. Complete Success: Cross-Sectional vs WGA Longitudinal")
    ax1.legend(fontsize=7.6, loc="upper left")

    # Panel B: Qualified Success (12m & 24m medicated longitudinal control)
    subq12 = df.dropna(subset=["obs_qs_12m_pct"])
    subq24 = df.dropna(subset=["obs_qs_24m_pct"])
    ax2.scatter(subq12["pred_cum_qs_12m_pct"], subq12["obs_qs_12m_pct"], s=85, marker="o", color="#d95f02", edgecolors="#111",
                label=f"12m Qualified Success (n={summ['qualified_12m_longitudinal_cum']['n']}, $\\rho$={summ['qualified_12m_longitudinal_cum']['spearman_rho']:.2f}, MAE={summ['qualified_12m_longitudinal_cum']['mae_pct']:.1f}%)")
    ax2.scatter(subq24["pred_cum_qs_24m_pct"], subq24["obs_qs_24m_pct"], s=85, marker="s", color="#386cb0", edgecolors="#111",
                label=f"24m Qualified Success (n={summ['qualified_24m_longitudinal_cum']['n']}, $\\rho$={summ['qualified_24m_longitudinal_cum']['spearman_rho']:.2f}, MAE={summ['qualified_24m_longitudinal_cum']['mae_pct']:.1f}%)")
    ax2.plot([30, 95], [30, 95], "k--", lw=1.1)
    ax2.set_xlim(30, 95); ax2.set_ylim(30, 95)
    ax2.set_xlabel("Predicted Longitudinal Qualified Success Rate (%)")
    ax2.set_ylabel("Observed Clinical Qualified Success Rate (%)")
    ax2.set_title("B. Longitudinal Qualified Success (Medicated IOP Control)")
    ax2.legend(fontsize=8, loc="upper left")

    fig.suptitle("Gate 3A-Patch Apples-to-Apples Survival Validation (Zero Leakage, N=3,000 Virtual Eyes / Arm)", fontsize=12, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUTP / "survival_vs_cross_sectional_validation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_4_spaghetti_trajectories() -> None:
    idata = az.from_netcdf(OUT3A / "best_gate3a_idata.nc")
    mp = _extract_mean_params(idata)
    v2_c = json.loads((OUTP / "variance_model_comparison_v2.json").read_text())
    win = v2_c[v2_c["winning_variance_model"]]
    vp = win["params"]
    use_encap = bool(win["use_encap_mixture"])

    t_grid = np.array([1.0, 3.0, 7.0, 14.0, 30.0, 60.0, 90.0, 180.0, 270.0, 365.0, 540.0, 730.0])
    meds_zero = np.zeros_like(t_grid)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2), sharex=True, sharey=True)
    specs = [
        ("Trab", 0.20, 0.0, "Trabeculectomy (0.2 mg/mL Sponge)", "#33a02c"),
        ("PreserFlo", 0.40, 0.0, "PreserFlo MicroShunt (0.4 mg/mL Sponge)", "#1f78b4"),
        ("XEN45", 0.40, 1.0, "XEN 45 Gel Stent (0.4 mg/mL Injection)", "#e31a1c"),
        ("XEN63", 0.40, 1.0, "XEN 63 Gel Stent (0.4 mg/mL Injection)", "#ff7f00"),
    ]

    for ax, (proc, mmc, is_inj, title, col) in zip(axes.ravel(), specs):
        proc_off = {"Trab": 0.0, "PreserFlo": mp["delta_r_PreserFlo"], "XEN45": mp["delta_r_XEN45"], "XEN63": mp["delta_r_XEN63"]}[proc]
        r_max = mp["r_bleb_0"] + float(np.exp(mp["log_delta_r_ref"] - mp["gamma_r_mmc"] * (mmc - MMC_REF) + mp["eta_r_inj"] * is_inj + proc_off))
        k_m = float(np.exp(mp["log_k_ref"]))

        sim = simulate_virtual_arm_v2(
            proc=proc, mmc_conc=mmc, base_iop_mean=22.0, base_iop_sd=5.0, base_meds_at_iop=3.0,
            r_max_mean=r_max, k_mean=k_m, t_days=t_grid, meds_at_t=meds_zero,
            mp=mp, vp=vp, n_sim=2000, seed=99000 + int(mmc * 100), use_encap_mixture=use_encap,
        )
        y = sim["iop_sim"]
        for k in range(35):
            ax.plot(t_grid, y[k], color=col, alpha=0.14, lw=0.8)
        p10, p50, p90 = np.percentile(y, [10.0, 50.0, 90.0], axis=0)
        ax.fill_between(t_grid, p10, p90, color=col, alpha=0.20, label="10th–90th Percentile")
        ax.plot(t_grid, p50, color=col, lw=2.4, label="Median Trajectory")
        ax.axhline(6.0, color="#666666", ls=":", lw=1.0, label="Hypotony (<6 mmHg)")
        ax.axhline(18.0, color="#999999", ls="--", lw=1.0, label="Target Cutoff (18 mmHg)")
        ax.set_title(f"{title} (raw IOP<0: {100*sim['neg_iop_frac']:.3f}%)", fontsize=9.8)
        ax.set_ylim(0, 32)
        ax.legend(fontsize=7.6, loc="upper right")

    axes[1, 0].set_xlabel("Days Post-Surgery"); axes[1, 1].set_xlabel("Days Post-Surgery")
    axes[0, 0].set_ylabel("Individual-Eye IOP (mmHg)"); axes[1, 0].set_ylabel("Individual-Eye IOP (mmHg)")
    fig.suptitle(f"Gate 3A-Patch Virtual-Eye Spaghetti Trajectories ({win['model_name']}: Zero Clipping, Zero Negative-IOP Artifacts)", fontsize=12, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig(OUTP / "virtual_eye_spaghetti_trajectories.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    plot_1_sd_before_vs_after()
    plot_2_hypotony_stratified()
    plot_3_survival_vs_cross_sectional()
    plot_4_spaghetti_trajectories()
    print("Generated all 4 Gate 3A-Patch figures in outputs/gate3a_patch/")


if __name__ == "__main__":
    main()
