"""Publication-grade figure generator for Gate 2B (Task 6).

Generates 6 high-resolution PNG figures in outputs/gate2b/:
1. model_comparison_loo.png
2. ppc_17arms_grid.png
3. posterior_mechanistic_params.png
4. extrapolation_m60_panarelli.png
5. external_endpoints_correlation.png
6. sensitivity_forest.png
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

from src.external_validation import _extract_flat_posterior, _np_qss_iop, _r_dev_draws
from src.physics import compute_baseline_rtm
from src.prepare_gate2b_inputs import prepare_gate2b_data

OUT_DIR = Path("outputs/gate2b")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
})


def plot_1_model_comparison_loo() -> None:
    comp = json.loads((OUT_DIR / "model_comparison_loo.json").read_text()) if (OUT_DIR / "model_comparison_loo.json").exists() else json.loads((OUT_DIR / "model_comparison_summary.json").read_text())
    models = comp["models"]
    names = ["M1c_CeilingOnly", "M2_FlowFeedback", "M1b_DualModulation", "M1a_RateOnly"]
    labels = ["M1c: Ceiling-Only\n(Primary Selected)", "M2: Flow-Feedback\nODE (on M1c)", "M1b: Dual Rate +\nCeiling", "M1a: Rate-Only\n(Global R_max)"]
    elpd = [models[k]["elpd_loo"] for k in names]
    se = [models[k]["elpd_loo_se"] for k in names]
    rmse = [models[k]["in_sample_rmse_mmhg"] for k in names]
    pk = [models[k]["pareto_k_gt_07"] for k in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    y_pos = np.arange(len(names))
    colors = ["#1b9e77", "#7570b3", "#d95f02", "#666666"]

    ax1.errorbar(elpd, y_pos, xerr=se, fmt="o", color="#222222", ecolor="#555555", elinewidth=1.8, capsize=4, zorder=3)
    for i, (e, c) in enumerate(zip(elpd, colors)):
        ax1.scatter([e], [i], color=c, s=90, zorder=4)
        ax1.text(e + 0.6, i - 0.25, f"{e:.2f} ± {se[i]:.1f}", fontsize=8.5, color="#222222")
    ax1.axvline(max(elpd), ls="--", color="#1b9e77", lw=1.2, alpha=0.7)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("PSIS-LOO ELPD (higher is better)")
    ax1.set_title("A. Nested Mechanistic Model Comparison (PSIS-LOO)")

    bars = ax2.barh(y_pos, rmse, color=colors, alpha=0.85, height=0.55)
    for i, (b, r, k) in enumerate(zip(bars, rmse, pk)):
        ax2.text(r + 0.03, i, f"{r:.3f} mmHg  (k>0.7: {k})", va="center", fontsize=8.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(names))
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(rmse) + 0.75)
    ax2.set_xlabel("In-Sample Post-op IOP RMSE (mmHg)")
    ax2.set_title("B. In-Sample Fit & Pareto-k Diagnostics")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "model_comparison_loo.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_2_ppc_17arms_grid() -> None:
    idata = az.from_netcdf(OUT_DIR / "best_model_idata.nc")
    data = prepare_gate2b_data(meds_mode="postop_zero_anchor")
    p = _extract_flat_posterior(idata)
    arm_meta = data["arm_meta"]
    post_df = data["post_df"]

    fig, axes = plt.subplots(4, 5, figsize=(17, 11.5), sharex=False, sharey=True)
    axes_flat = axes.ravel()
    proc_colors = {"PreserFlo": "#1f78b4", "XEN45": "#e31a1c", "XEN63": "#ff7f00", "Trab": "#33a02c"}

    rng = np.random.default_rng(77)
    for idx, row in arm_meta.iterrows():
        ax = axes_flat[idx]
        aid = row["arm_id"]
        proc = row["procedure"]
        col = proc_colors[proc]
        sub = post_df[post_df["arm_id"] == aid].sort_values("time_day")
        t_obs = sub["time_day"].to_numpy(dtype=float)
        y_obs = sub["iop_mean"].to_numpy(dtype=float)
        se_obs = sub["iop_se"].to_numpy(dtype=float)
        meds_obs = sub["meds_imputed"].to_numpy(dtype=float)

        t_max = max(365.0, float(t_obs.max()))
        t_grid = np.linspace(1.0, t_max, 80)
        meds_grid = np.interp(t_grid, t_obs, meds_obs)

        r_tm = float(row["r_tm_est"])
        r_dev = _r_dev_draws(proc, p)[:, None]
        r_max = p["r_max_arm"][:, idx][:, None]
        k_a = p["k_arm"][:, idx][:, None]
        r_b0 = p["r_bleb_0"][:, None]
        r_b = r_max - (r_max - r_b0) * np.exp(-k_a * t_grid[None, :])
        mu_grid = _np_qss_iop(r_tm, r_dev, r_b, meds_grid[None, :])

        mean_curve = mu_grid.mean(axis=0)
        lo_cri, hi_cri = np.percentile(mu_grid, [5.0, 95.0], axis=0)
        y_rep_grid = mu_grid + rng.normal(0.0, p["sigma_res"][:, None], size=mu_grid.shape)
        lo_pi, hi_pi = np.percentile(y_rep_grid, [5.0, 95.0], axis=0)

        ax.fill_between(t_grid, lo_pi, hi_pi, color=col, alpha=0.14, label="90% PI")
        ax.fill_between(t_grid, lo_cri, hi_cri, color=col, alpha=0.30, label="90% CrI")
        ax.plot(t_grid, mean_curve, color=col, lw=1.8)
        ax.errorbar(t_obs, y_obs, yerr=se_obs, fmt="o", color="#111111", ms=4, elinewidth=1.2, capsize=2, zorder=5)

        short_title = f"{row['first_author']} {row['year']} | {proc}\n{row['mmc_conc_mg_ml']} {row['mmc_route']} (n={int(row['sample_size_baseline'])})"
        ax.set_title(short_title, fontsize=8.2)
        ax.set_ylim(5, 25)
        if idx % 5 == 0:
            ax.set_ylabel("IOP (mmHg)")
        if idx >= 12:
            ax.set_xlabel("Days post-op")

    for j in range(len(arm_meta), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Gate 2B Posterior Predictive Check (Primary Model M1c_CeilingOnly across All 17 Real Clinical Arms)", fontsize=12.5, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    plt.savefig(OUT_DIR / "ppc_17arms_grid.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def plot_3_posterior_mechanistic_params() -> None:
    idata = az.from_netcdf(OUT_DIR / "best_model_idata.nc")
    p = _extract_flat_posterior(idata)
    # Also load M1b gamma_k_mmc summary for side-by-side comparison
    mech = json.loads((OUT_DIR / "mechanistic_audit.json").read_text())

    specs = [
        ("gamma_r_mmc", "MMC Ceiling Slope $\\gamma_{R,\\mathrm{MMC}}$\n(per mg/mL; >0 lowers $R_{\\max}$)", "#1b9e77", 0.0),
        ("eta_r_inj", "MMC Route Offset $\\eta_{R,\\mathrm{inj}}$\n(Injection vs Sponge)", "#7570b3", 0.0),
        ("r_flap_trab", "Trabeculectomy $R_{\\mathrm{flap}}$\n(mmHg / [uL/min])", "#33a02c", None),
        ("r_bleb_0", "Initial Bleb Resistance $R_{\\mathrm{bleb},0}$\n(mmHg / [uL/min])", "#1f78b4", None),
        ("delta_r_PreserFlo", "PreserFlo Ceiling Offset\n$\\delta_{R,\\mathrm{PreserFlo}}$ (vs Trab)", "#d95f02", 0.0),
        ("delta_r_XEN45", "XEN 45 Ceiling Offset\n$\\delta_{R,\\mathrm{XEN45}}$ (vs Trab)", "#e31a1c", 0.0),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8))
    for ax, (var, title, col, ref_zero) in zip(axes.ravel(), specs):
        draws = p[var] if var in p else idata.posterior[var].values.ravel()
        lo, hi = np.percentile(draws, [5.0, 95.0])
        m = float(np.mean(draws))
        ax.hist(draws, bins=42, density=True, color=col, alpha=0.45, edgecolor="none")
        ax.axvline(m, color=col, lw=2.2, label=f"Mean = {m:.2f}")
        ax.axvspan(lo, hi, color=col, alpha=0.14, label=f"90% HDI [{lo:.2f}, {hi:.2f}]")
        if ref_zero is not None:
            ax.axvline(ref_zero, color="#333333", ls="--", lw=1.1)
        ax.set_title(title, fontsize=9.5)
        ax.legend(fontsize=8, frameon=True, framealpha=0.85)
        ax.set_ylabel("Density")

    p_gt0 = mech["mmc_mechanism"]["Primary_P_gamma_r_gt_0"]
    fig.suptitle(f"Posterior Distributions of Core Biophysical & Mechanistic Parameters (M1c; $P(\\gamma_{{R,\\mathrm{{MMC}}}} > 0)$ = {p_gt0:.1%})", fontsize=12, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(OUT_DIR / "posterior_mechanistic_params.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_4_extrapolation_m60_panarelli() -> None:
    idata = az.from_netcdf(OUT_DIR / "best_model_idata.nc")
    data = prepare_gate2b_data(meds_mode="postop_zero_anchor")
    ext = json.loads((OUT_DIR / "external_validation_results.json").read_text())["tier1_panarelli_2026_m60"]
    p = _extract_flat_posterior(idata)
    post_df = data["post_df"]
    arm_meta = data["arm_meta"]
    arm_to_idx = {aid: i for i, aid in enumerate(data["arm_ids"])}
    rng = np.random.default_rng(123)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    pairs = [
        ("INN005_PreserFlo_MMC02_Sponge", ext["arms"][0], "PreserFlo MicroShunt (0.2 mg/mL Sponge)", "#1f78b4"),
        ("INN005_Trab_MMC02_Sponge", ext["arms"][1], "Trabeculectomy (0.2 mg/mL Sponge)", "#33a02c"),
    ]

    for ax, (train_aid, ext_rec, title, col) in zip(axes, pairs):
        idx = arm_to_idx[train_aid]
        sub = post_df[post_df["arm_id"] == train_aid].sort_values("time_day")
        t_obs = sub["time_day"].to_numpy(dtype=float)
        y_obs = sub["iop_mean"].to_numpy(dtype=float)
        se_obs = sub["iop_se"].to_numpy(dtype=float)
        meds_obs = sub["meds_imputed"].to_numpy(dtype=float)

        # Extrapolate from t=1 to t=1825 days (5 years)
        t_grid = np.concatenate([np.linspace(1, 730, 80), np.linspace(750, 1825, 50)])
        meds_knots_t = np.append(t_obs, 1825.0)
        meds_knots_v = np.append(meds_obs, float(ext_rec["obs_m60_meds_mean"]))
        meds_grid = np.interp(t_grid, meds_knots_t, meds_knots_v)

        proc = ext_rec["procedure"]
        r_tm = float(arm_meta.loc[idx, "r_tm_est"])
        r_dev = _r_dev_draws(proc, p)[:, None]
        r_max = p["r_max_arm"][:, idx][:, None]
        k_a = p["k_arm"][:, idx][:, None]
        r_b = r_max - (r_max - p["r_bleb_0"][:, None]) * np.exp(-k_a * t_grid[None, :])
        mu_grid = _np_qss_iop(r_tm, r_dev, r_b, meds_grid[None, :])
        y_pi = mu_grid + rng.normal(0.0, p["sigma_res"][:, None], size=mu_grid.shape)

        ax.axvspan(730, 1880, color="#f0f0f0", alpha=0.8, label="Zero-Leakage Extrapolation Zone (Y2–Y5)")
        ax.fill_between(t_grid, *np.percentile(y_pi, [5, 95], axis=0), color=col, alpha=0.18, label="90% Predictive Interval")
        ax.fill_between(t_grid, *np.percentile(mu_grid, [5, 95], axis=0), color=col, alpha=0.35, label="90% Credible Interval")
        ax.plot(t_grid, mu_grid.mean(axis=0), color=col, lw=2.2, label="Posterior Mean Trajectory")
        ax.errorbar(t_obs, y_obs, yerr=se_obs, fmt="o", color="#222222", ms=5, capsize=3, label="Training: INN-005 (0–24m)", zorder=5)

        m60_se = ext_rec["obs_m60_iop_sd"] / np.sqrt(ext_rec["n_at_m60"])
        ax.errorbar(
            [1825], [ext_rec["obs_m60_iop_mean"]], yerr=[m60_se],
            fmt="*", color="#d62728", ms=14, elinewidth=2.0, capsize=4, zorder=6,
            label=f"Held-Out M60 Obs: {ext_rec['obs_m60_iop_mean']:.1f} mmHg\n(Pred: {ext_rec['arm_cond_pred_mean']:.2f}, |err|={ext_rec['arm_cond_abs_err']:.2f})",
        )
        ax.axvline(730, color="#666666", ls=":", lw=1.2)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Days Post-Surgery (Month 60 = 1825d)")
        ax.set_xlim(-30, 1900)
        ax.set_ylim(7, 21)
        ax.legend(fontsize=8, loc="upper right", frameon=True, framealpha=0.9)

    axes[0].set_ylabel("Mean IOP (mmHg)")
    fig.suptitle(
        f"Tier 1 Zero-Leakage 5-Year Extrapolation Validation: INN-005 (0–24m) → Panarelli 2026 (Month 60) | MAE = {ext['arm_cond_mae_mmhg']:.2f} mmHg",
        fontsize=11.5, y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUT_DIR / "extrapolation_m60_panarelli.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_5_external_endpoints_correlation() -> None:
    ext = json.loads((OUT_DIR / "external_validation_results.json").read_text())
    pred_df = pd.read_csv(OUT_DIR / "external_validation_arm_predictions.csv")
    t3 = ext["tier3_arm_endpoints"]
    t2 = ext["tier2_tan_2024_registry"]

    proc_colors = {"PreserFlo": "#1f78b4", "XEN45": "#e31a1c", "XEN63": "#ff7f00", "Trab": "#33a02c"}
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2))

    # A. Early Trough vs Hypotony Rate
    ax = axes[0, 0]
    sub = pred_df.dropna(subset=["early_hypotony_rate_pct"])
    for proc, g in sub.groupby("procedure"):
        ax.scatter(g["pred_early_trough_iop"], g["early_hypotony_rate_pct"], s=65, color=proc_colors[proc], label=proc, alpha=0.85, edgecolors="#222")
    ax.set_xlabel("Model-Predicted Early Trough IOP (Day 1, mmHg)")
    ax.set_ylabel("Observed Early Hypotony Rate (%)")
    ax.set_title(f"A. Early Trough vs Hypotony (n={t3['early_trough_vs_hypotony_all']['n']}, $\\rho$={t3['early_trough_vs_hypotony_all']['spearman_rho']:.2f})")
    ax.legend(fontsize=8)

    # B. Predicted 12m Unmedicated IOP vs Needling Rate
    ax = axes[0, 1]
    sub = pred_df.dropna(subset=["needling_rate_pct"])
    for proc, g in sub.groupby("procedure"):
        ax.scatter(g["pred_iop_12m_nomed"], g["needling_rate_pct"], s=65, color=proc_colors[proc], label=proc, alpha=0.85, edgecolors="#222")
    ax.set_xlabel("Model-Predicted 12m Unmedicated IOP (mmHg)")
    ax.set_ylabel("Observed Needling Rate (%)")
    ax.set_title(f"B. Predicted 12m IOP vs Needling (n={t3['iop_12m_nomed_vs_needling']['n']}, $\\rho$={t3['iop_12m_nomed_vs_needling']['spearman_rho']:.2f})")

    # C. Predicted 12m Unmedicated IOP vs 12m Complete & Qualified Success
    ax = axes[1, 0]
    sub_c = pred_df.dropna(subset=["complete_success_12m_pct"])
    sub_q = pred_df.dropna(subset=["qualified_success_12m_pct"])
    ax.scatter(sub_c["pred_iop_12m_nomed"], sub_c["complete_success_12m_pct"], s=75, marker="o", color="#1b9e77", edgecolors="#111",
               label=f"Complete Success 12m (n={t3['iop_12m_nomed_vs_complete_success_12m']['n']}, $\\rho$={t3['iop_12m_nomed_vs_complete_success_12m']['spearman_rho']:.2f})")
    ax.scatter(sub_q["pred_iop_12m_nomed"], sub_q["qualified_success_12m_pct"], s=75, marker="s", color="#7570b3", edgecolors="#111",
               label=f"Qualified Success 12m (n={t3['iop_12m_nomed_vs_qualified_success_12m']['n']}, $\\rho$={t3['iop_12m_nomed_vs_qualified_success_12m']['spearman_rho']:.2f}, p={t3['iop_12m_nomed_vs_qualified_success_12m']['p_value']:.3f})")
    ax.set_xlabel("Model-Predicted 12m Unmedicated IOP (mmHg)")
    ax.set_ylabel("Observed 12-Month Success Rate (%)")
    ax.set_title("C. Predicted 12m IOP vs 12-Month Surgical Success")
    ax.legend(fontsize=8)

    # D. Tan 2024 Unobserved-MMC Registry Extrapolation (12m/24m/36m)
    ax = axes[1, 1]
    pts = pd.DataFrame(t2["points"])
    for proc, col in [("XEN45", "#e31a1c"), ("Trab", "#33a02c")]:
        g = pts[pts["procedure"] == proc].sort_values("time_day")
        t_mo = g["time_day"] / 30.4375
        lo = [x[0] for x in g["pi90"]]
        hi = [x[1] for x in g["pi90"]]
        ax.fill_between(t_mo, lo, hi, color=col, alpha=0.15)
        ax.plot(t_mo, g["pred_iop_mean"], "--", color=col, lw=2.0, label=f"{proc} Predicted (MMC 0.2–0.4)")
        ax.plot(t_mo, g["obs_iop_mean"], "o-", color=col, lw=2.0, ms=6.5, label=f"{proc} Observed (Tan 2024)")
    ax.set_xlabel("Follow-up Time (Months)")
    ax.set_ylabel("Mean IOP (mmHg)")
    ax.set_title(f"D. Tier 2 External Registry: Tan 2024 (RMSE={t2['rmse_mmhg']:.2f} mmHg, PI90={t2['pi90_coverage']:.0%})")
    ax.set_xticks([12, 24, 36])
    ax.legend(fontsize=7.8, loc="upper left")

    fig.suptitle("Gate 2B Multi-Tier Independent External Validation (Zero Data Leakage)", fontsize=12.5, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    plt.savefig(OUT_DIR / "external_endpoints_correlation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_6_sensitivity_forest() -> None:
    sens = json.loads((OUT_DIR / "sensitivity_suite_results.json").read_text())["scenarios"]
    labels = [s["label"] for s in sens]
    y_pos = np.arange(len(sens))

    params_plot = [
        ("gamma_r_mmc", "MMC Ceiling Slope $\\gamma_{R,\\mathrm{MMC}}$", 0.0, "#1b9e77"),
        ("eta_r_inj", "Route Offset $\\eta_{R,\\mathrm{inj}}$", 0.0, "#7570b3"),
        ("delta_r_ref", "Ref. Ceiling $\\Delta R_{\\mathrm{ref}}$", None, "#d95f02"),
        ("r_flap_trab", "Trab $R_{\\mathrm{flap}}$", None, "#33a02c"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 6.2), sharey=True)
    for ax, (p_key, title, zero_line, col) in zip(axes, params_plot):
        means = [s["params"][p_key]["mean"] for s in sens]
        los = [s["params"][p_key]["hdi_5%"] for s in sens]
        his = [s["params"][p_key]["hdi_95%"] for s in sens]
        xerr_lo = [m - l for m, l in zip(means, los)]
        xerr_hi = [h - m for m, h in zip(means, his)]

        ax.errorbar(means, y_pos, xerr=[xerr_lo, xerr_hi], fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3, ms=5.5)
        ax.axvline(means[0], color=col, ls=":", lw=1.2, alpha=0.8)
        if zero_line is not None:
            ax.axvline(zero_line, color="#333333", ls="--", lw=1.0, alpha=0.7)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Posterior Mean & 90% HDI")
        ax.invert_yaxis()

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=8.8)
    fig.suptitle("Gate 2B Pre-Registered 5-Axis Sensitivity Suite: Core Parameter Stability (M1c_CeilingOnly)", fontsize=12.5, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig(OUT_DIR / "sensitivity_forest.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    plot_1_model_comparison_loo()
    plot_2_ppc_17arms_grid()
    plot_3_posterior_mechanistic_params()
    plot_4_extrapolation_m60_panarelli()
    plot_5_external_endpoints_correlation()
    plot_6_sensitivity_forest()
    print("Generated all 6 Gate 2B publication-grade figures in outputs/gate2b/")


if __name__ == "__main__":
    main()
