"""Publication-grade diagnostic figures for Gate 3A (Task 4).

Generates 4 high-resolution PNG figures in outputs/gate3a/:
1. transient_vs_rigid_early_fit.png
2. panarelli_m60_comparison.png
3. individual_sd_calibration.png
4. tail_endpoints_external_validation.png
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

from src.physics import DEFAULT_BETA_MED, DEFAULT_P_EV, DEFAULT_P_SUB, DEFAULT_Q_IN_0, DEFAULT_Q_U, get_device_resistance
from src.prepare_gate2b_inputs import prepare_gate2b_data
from src.virtual_patient_calibrator import _extract_mean_params, effective_r_dev_scalar

OUT2B = Path("outputs/gate2b")
OUT3A = Path("outputs/gate3a")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
})


def _qss(r_tm, r_dev, r_bleb, meds):
    q_net = DEFAULT_Q_IN_0 * np.exp(-DEFAULT_BETA_MED * meds) - DEFAULT_Q_U
    r_s = r_dev + r_bleb
    return (q_net * r_tm * r_s + DEFAULT_P_EV * r_s + DEFAULT_P_SUB * r_tm) / (r_tm + r_s)


def plot_1_transient_vs_rigid_early_fit() -> None:
    idata_rigid = az.from_netcdf(OUT2B / "best_model_idata.nc")
    idata_trn = az.from_netcdf(OUT3A / "best_gate3a_idata.nc")
    data = prepare_gate2b_data(meds_mode="postop_zero_anchor")
    mp_r = _extract_mean_params(idata_rigid)
    mp_t = _extract_mean_params(idata_trn)

    arm_meta = data["arm_meta"]
    post_df = data["post_df"]
    arm_to_idx = {aid: i for i, aid in enumerate(data["arm_ids"])}

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))
    # Top-left: INN-005 Trab (Suture lysis Day 1-30)
    # Top-right: Maheshwari Trab Sponge & Injection (Day 1-90)
    # Bottom-left: Ghanbarnia XEN 63 vs XEN 45 (Month 1-12)
    # Bottom-right: Effective Device/Flap Resistance R_dev_eff(t) trajectories converging to exact Hagen-Poiseuille
    panels = [
        (axes[0, 0], ["INN005_Trab_MMC02_Sponge", "INN005_PreserFlo_MMC02_Sponge"], 180.0, "A. INN-005 Early Phase (Trab Suture Lysis vs PreserFlo)"),
        (axes[0, 1], ["MAHESHWARI_Trab_MMC02_Injection", "MAHESHWARI_Trab_MMC02_Sponge"], 180.0, "B. Maheshwari 2024 Trab RCT (Day 1–180 Suture Release)"),
        (axes[1, 0], ["GHANBARNIA_XEN45_MixedMMC", "GHANBARNIA_XEN63_MixedMMC"], 365.0, "C. Ghanbarnia 2026 Head-to-Head (XEN 45 vs XEN 63)"),
    ]
    colors = ["#33a02c", "#1f78b4", "#e31a1c", "#ff7f00"]

    for ax, aids, tmax, title in panels:
        for k_i, aid in enumerate(aids):
            idx = arm_to_idx[aid]
            row = arm_meta.loc[idx]
            proc = str(row["procedure"])
            sub = post_df[(post_df["arm_id"] == aid) & (post_df["time_day"] <= tmax)].sort_values("time_day")
            t_obs = sub["time_day"].to_numpy(dtype=float)
            y_obs = sub["iop_mean"].to_numpy(dtype=float)
            se_obs = sub["iop_se"].to_numpy(dtype=float)
            meds_obs = sub["meds_imputed"].to_numpy(dtype=float)

            t_grid = np.linspace(1.0, tmax, 80)
            meds_grid = np.interp(t_grid, t_obs, meds_obs)
            r_tm = float(row["r_tm_est"])

            # Rigid M1c curve
            r_dev_r = mp_r["r_flap_inf"] if proc == "Trab" else float(get_device_resistance(proc))
            r_b_r = mp_r["r_max_arm"][idx] - (mp_r["r_max_arm"][idx] - mp_r["r_bleb_0"]) * np.exp(-mp_r["k_arm"][idx] * t_grid)
            y_r = _qss(r_tm, r_dev_r, r_b_r, meds_grid)

            # Transient Mech curve
            r_dev_t = effective_r_dev_scalar(proc, t_grid, mp_t)
            r_b_t = mp_t["r_max_arm"][idx] - (mp_t["r_max_arm"][idx] - mp_t["r_bleb_0"]) * np.exp(-mp_t["k_arm"][idx] * t_grid)
            y_t = _qss(r_tm, r_dev_t, r_b_t, meds_grid)

            col = colors[k_i]
            short = aid.replace("INN005_", "").replace("MAHESHWARI_", "").replace("GHANBARNIA_", "")
            ax.errorbar(t_obs, y_obs, yerr=se_obs, fmt="o", color=col, ms=5, capsize=3, zorder=5)
            ax.plot(t_grid, y_r, "--", color=col, lw=1.4, alpha=0.65, label=f"{short} (Rigid M1c)")
            ax.plot(t_grid, y_t, "-", color=col, lw=2.2, label=f"{short} (TransientMech)")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Days Post-Surgery")
        ax.set_ylabel("Mean IOP (mmHg)")
        ax.legend(fontsize=7.6, frameon=True, framealpha=0.88)

    # Panel D: Effective R_dev_eff(t) biophysical evolution
    ax = axes[1, 1]
    t_g = np.linspace(0.5, 90.0, 120)
    for proc, col in [("Trab", "#33a02c"), ("XEN45", "#e31a1c"), ("XEN63", "#ff7f00"), ("PreserFlo", "#1f78b4")]:
        r_eff = effective_r_dev_scalar(proc, t_g, mp_t)
        ax.plot(t_g, r_eff, lw=2.3, color=col, label=f"{proc} $R_{{\\mathrm{{dev,eff}}}}(t)$")
        if proc != "Trab":
            r_hp = float(get_device_resistance(proc))
            ax.axhline(r_hp, color=col, ls=":", lw=1.1, alpha=0.7)
        else:
            ax.axhline(mp_t["r_flap_inf"], color=col, ls=":", lw=1.1, alpha=0.7)
    ax.set_title("D. Dynamic $R_{\\mathrm{dev,eff}}(t)$ Converging to Exact Hagen–Poiseuille", fontsize=10)
    ax.set_xlabel("Days Post-Surgery")
    ax.set_ylabel("Effective Resistance (mmHg / [uL/min])")
    ax.legend(fontsize=8, frameon=True, framealpha=0.9)

    fig.suptitle("Gate 3A Biophysical Early-Phase Refinement: Rigid Static vs Transient Mechanics (Suture Lysis + Peri-Stent Leak)", fontsize=12, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(OUT3A / "transient_vs_rigid_early_fit.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_2_panarelli_m60_comparison() -> None:
    m60 = json.loads((OUT3A / "panarelli_m60_transient_comparison.json").read_text(encoding="utf-8"))
    models = ["M1c_CeilingOnly", "M1c_SutureLysis", "M1c_TransientMech"]
    labels = ["Gate 2B\nM1c (Static)", "Gate 3A\nM1c_SutureLysis", "Gate 3A\nM1c_TransientMech"]
    colors = ["#888888", "#1f78b4", "#1b9e77"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for p_idx, (proc_title, arm_idx) in enumerate([("PreserFlo MicroShunt (M60 Obs = 14.2 mmHg)", 0), ("Trabeculectomy (M60 Obs = 10.4 mmHg)", 1)]):
        ax = axes[p_idx]
        obs_val = m60["M1c_CeilingOnly"]["arms"][arm_idx]["obs_m60_iop"]
        ax.axhline(obs_val, color="#d62728", ls="--", lw=2.0, label=f"Observed M60 = {obs_val:.1f} mmHg")
        for i, m in enumerate(models):
            rec = m60[m]["arms"][arm_idx]
            mean_v = rec["pred_m60_mean"]
            lo, hi = rec["pi90"]
            ax.errorbar(
                [i], [mean_v], yerr=[[mean_v - lo], [hi - mean_v]],
                fmt="o", color=colors[i], ms=9, elinewidth=2.2, capsize=5, zorder=4,
            )
            ax.text(i + 0.08, mean_v + 0.2, f"{mean_v:.2f}\n(|err|={rec['abs_err_mmhg']:.2f})", fontsize=8.5, color=colors[i])
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(labels)
        ax.set_title(proc_title, fontsize=10.5)
        ax.set_xlim(-0.5, 2.7)
        ax.set_ylim(7.5, 17.5)
        ax.legend(fontsize=8.5, loc="upper right")

    axes[0].set_ylabel("Predicted & Observed Month-60 IOP (mmHg)")
    fig.suptitle("Zero-Leakage 5-Year (Month 60) Panarelli 2026 Extrapolation: Static M1c vs Dynamic Suture-Lysis / Transient Mechanics", fontsize=11.5, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT3A / "panarelli_m60_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_3_individual_sd_calibration() -> None:
    cal_df = pd.read_csv(OUT3A / "individual_sd_calibration.csv")
    summ = json.loads((OUT3A / "virtual_patient_calibration_summary.json").read_text(encoding="utf-8"))
    m = summ["sd_calibration_metrics"]

    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    for phase, col, mk, lbl in [
        ("early_le30d", "#e31a1c", "^", "Early Post-op (≤30 days)"),
        ("late_gt30d", "#1f78b4", "o", "Mid/Late Post-op (>30 days)"),
    ]:
        sub = cal_df[cal_df["phase"] == phase]
        ax.scatter(sub["obs_iop_sd"], sub["sim_iop_sd"], s=58, c=col, marker=mk, alpha=0.8, edgecolors="#222", label=lbl)

    lims = [1.5, max(cal_df["obs_iop_sd"].max(), cal_df["sim_iop_sd"].max()) + 0.8]
    ax.plot(lims, lims, "k--", lw=1.3, label="Perfect Calibration (y = x)")
    x_line = np.linspace(lims[0], lims[1], 50)
    ax.plot(x_line, m["calibration_slope"] * x_line + m["calibration_intercept"], color="#1b9e77", lw=2.0,
            label=f"Fit: slope={m['calibration_slope']:.2f}, RMSE={m['sd_rmse_mmhg']:.2f} mmHg, $\\rho$={m['spearman_rho']:.2f}")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Observed Literature Cohort IOP SD (mmHg)")
    ax.set_ylabel("Simulated Virtual-Eye Cohort IOP SD (mmHg, N=2,000/arm)")
    ax.set_title("Gate 3A Individual-Eye Variance Calibration (100 Post-op Visits across 17 Arms)")
    ax.legend(fontsize=8.5, frameon=True, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(OUT3A / "individual_sd_calibration.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_4_tail_endpoints_external_validation() -> None:
    df = pd.read_csv(OUT3A / "virtual_eye_tail_predictions.csv")
    summ = json.loads((OUT3A / "virtual_patient_calibration_summary.json").read_text(encoding="utf-8"))["tail_endpoints_validation"]

    proc_colors = {"PreserFlo": "#1f78b4", "XEN45": "#e31a1c", "XEN63": "#ff7f00", "Trab": "#33a02c"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.4))

    # Panel A: Early Hypotony Rate (Predicted vs Observed)
    sub_h = df.dropna(subset=["obs_early_hypotony_pct"])
    for proc, g in sub_h.groupby("procedure"):
        ax1.scatter(g["pred_early_hypotony_pct"], g["obs_early_hypotony_pct"], s=70, color=proc_colors[proc], label=proc, alpha=0.85, edgecolors="#222")
    # Highlight Berkache 2026
    brk_h = sub_h[sub_h["study_id"] == "BERKACHE_2026_42521085"]
    if not brk_h.empty:
        ax1.scatter(brk_h["pred_early_hypotony_pct"], brk_h["obs_early_hypotony_pct"], s=150, facecolors="none", edgecolors="gold", lw=2.2, label="Berkache 2026 (External)")
    ax1.plot([0, 60], [0, 60], "k--", lw=1.1, alpha=0.7)
    hv = summ["early_hypotony_validation"]
    ax1.set_xlabel("Virtual-Eye Predicted Early Hypotony Rate (%)")
    ax1.set_ylabel("Observed Clinical Early Hypotony Rate (%)")
    ax1.set_title(f"A. Early Hypotony Calibration (n={hv['n']}, $\\rho$={hv['spearman_rho']:.2f}, p={hv['p_value']:.3f}, MAE={hv['mae_pct']:.1f}%)")
    ax1.legend(fontsize=8)

    # Panel B: 12m & 24m Complete Success (Predicted vs Observed)
    sub_12 = df.dropna(subset=["obs_complete_success_12m_pct"])
    sub_24 = df.dropna(subset=["obs_complete_success_24m_pct"])
    s12 = summ["complete_success_12m_validation"]
    s24 = summ["complete_success_24m_validation"]
    ax2.scatter(sub_12["pred_complete_success_12m_pct"], sub_12["obs_complete_success_12m_pct"], s=80, marker="o", color="#1b9e77", edgecolors="#111",
                label=f"12m Complete Success (n={s12['n']}, $\\rho$={s12['spearman_rho']:.2f}, MAE={s12['mae_pct']:.1f}%)")
    ax2.scatter(sub_24["pred_complete_success_24m_pct"], sub_24["obs_complete_success_24m_pct"], s=85, marker="s", color="#7570b3", edgecolors="#111",
                label=f"24m Complete Success (n={s24['n']}, $\\rho$={s24['spearman_rho']:.2f}, MAE={s24['mae_pct']:.1f}%)")
    brk_24 = sub_24[sub_24["study_id"] == "BERKACHE_2026_42521085"]
    if not brk_24.empty:
        ax2.scatter(brk_24["pred_complete_success_24m_pct"], brk_24["obs_complete_success_24m_pct"], s=170, facecolors="none", edgecolors="gold", lw=2.4, label="Berkache 2026 (Independent 3-Arm)")
        for _, r in brk_24.iterrows():
            ax2.annotate(r["procedure"], (r["pred_complete_success_24m_pct"] + 1.2, r["obs_complete_success_24m_pct"] + 1.2), fontsize=8)
    ax2.plot([20, 90], [20, 90], "k--", lw=1.1, alpha=0.7)
    ax2.set_xlabel("Virtual-Eye Predicted Complete Success Rate (%)")
    ax2.set_ylabel("Observed Clinical Complete Success Rate (%)")
    ax2.set_title("B. Zero-Leakage 12m & 24m Complete Success Validation")
    ax2.legend(fontsize=8)

    fig.suptitle("Gate 3A Zero-Leakage Individual-Eye Tail-Event Validation (N=2,000 Virtual Eyes / Arm)", fontsize=12, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT3A / "tail_endpoints_external_validation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    plot_1_transient_vs_rigid_early_fit()
    plot_2_panarelli_m60_comparison()
    plot_3_individual_sd_calibration()
    plot_4_tail_endpoints_external_validation()
    print("Generated all 4 Gate 3A diagnostic figures in outputs/gate3a/")


if __name__ == "__main__":
    main()
