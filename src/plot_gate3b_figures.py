"""Gate 3B Task 4: Publication-Grade Figures (300 DPI PNG + Vector PDF) in outputs/gate3b/.

Generates:
1. fig1_pareto_lumen_mmc_atlas.png/.pdf
2. fig2_lumen_paradox_tradeoff.png/.pdf
3. fig3_smart_shunt_virtual_rct.png/.pdf
4. fig4_phenotype_decision_heatmap.png/.pdf
5. fig5_variance_structural_sensitivity.png/.pdf
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT3B = Path("outputs/gate3b")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
    "pdf.fonttype": 42,
})


def _save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT3B / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT3B / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig1_pareto_lumen_mmc_atlas() -> None:
    t1 = json.loads((OUT3B / "trial1_pareto_atlas.json").read_text(encoding="utf-8"))
    ds = np.array(t1["diameters_um"])
    mmcs = np.array(t1["mmc_concs"])
    D, M = np.meshgrid(ds, mmcs)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), sharex=True, sharey=True)
    panels = [
        (axes[0, 0], "regime_A_ideal_seal", "wga18_2y_pct", "A. Ideal Seal ($G_{\\mathrm{leak}}=0$): 2-Yr WGA Success (≤18 mmHg, %)", "viridis", [20, 85]),
        (axes[0, 1], "regime_B_real_leak_xen", "wga18_2y_pct", "B. Real-World Peri-Stent Leak: 2-Yr WGA Success (≤18 mmHg, %)", "viridis", [20, 85]),
        (axes[1, 0], "regime_A_ideal_seal", "hyp_layerA_pct", "C. Ideal Seal ($G_{\\mathrm{leak}}=0$): Early Hypotony Layer A (<6 mmHg, %)", "magma_r", [0, 55]),
        (axes[1, 1], "regime_B_real_leak_xen", "hyp_layerA_pct", "D. Real-World Peri-Stent Leak: Early Hypotony Layer A (<6 mmHg, %)", "magma_r", [0, 55]),
    ]

    for ax, reg, metric, title, cmap, clim in panels:
        grid = t1["grid"][reg]
        Z = np.zeros_like(D)
        for r in grid:
            i = int(np.where(mmcs == r["mmc_conc"])[0][0])
            j = int(np.where(ds == r["diameter_um"])[0][0])
            Z[i, j] = r[metric]["mean"]
        cf = ax.contourf(D, M, Z, levels=14, cmap=cmap, vmin=clim[0], vmax=clim[1])
        cs = ax.contour(D, M, Z, levels=7, colors="white", linewidths=0.8, alpha=0.8)
        ax.clabel(cs, inline=True, fontsize=7.5, fmt="%.0f%%")
        cbar = fig.colorbar(cf, ax=ax, shrink=0.92)
        cbar.set_label("%")

        # Mark commercial devices at MMC 0.2 and 0.4 mg/mL
        for d_m, m_m, lbl, mk, col in [
            (45.0, 0.4, "XEN 45\n(0.4)", "o", "#ff2a2a"),
            (63.0, 0.4, "XEN 63\n(0.4)", "s", "#ffae00"),
            (70.0, 0.2, "PreserFlo*\n(0.2)", "^", "#00e5ff"),
            (70.0, 0.4, "PreserFlo*\n(0.4)", "^", "#00e5ff"),
        ]:
            ax.scatter([d_m], [m_m], s=85, marker=mk, color=col, edgecolors="black", lw=1.2, zorder=6)
            ax.annotate(lbl, (d_m + 1.5, m_m + 0.015), fontsize=7.5, color="white", weight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.55, lw=0))

        ax.set_title(title, fontsize=9.8)

    axes[1, 0].set_xlabel("Lumen Inner Diameter $d$ ($\\mu$m, $L=6.0$ mm; *PreserFlo $L=8.5$ mm)")
    axes[1, 1].set_xlabel("Lumen Inner Diameter $d$ ($\\mu$m, $L=6.0$ mm; *PreserFlo $L=8.5$ mm)")
    axes[0, 0].set_ylabel("MMC Concentration (mg/mL)")
    axes[1, 0].set_ylabel("MMC Concentration (mg/mL)")
    fig.suptitle("In Silico Trial 1: 2D Lumen Diameter × MMC Dose Safety–Efficacy Atlas (100,000 Virtual Trajectories / Cell)", fontsize=12, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    _save_both(fig, "fig1_pareto_lumen_mmc_atlas")


def plot_fig2_lumen_paradox() -> None:
    t1 = json.loads((OUT3B / "trial1_pareto_atlas.json").read_text(encoding="utf-8"))
    ds = np.array(t1["diameters_um"])

    def _slice(reg, mmc):
        rows = sorted([r for r in t1["grid"][reg] if r["mmc_conc"] == mmc], key=lambda x: x["diameter_um"])
        return rows

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    r_id = _slice("regime_A_ideal_seal", 0.4)
    r_lk = _slice("regime_B_real_leak_xen", 0.4)

    # Panel A: Continuous sweep at MMC = 0.4 mg/mL (Efficacy vs Early Hypotony)
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)

    w18_lk = [r["wga18_2y_pct"]["mean"] for r in r_lk]
    w14_lk = [r["wga14_2y_pct"]["mean"] for r in r_lk]
    hA_id = [r["hyp_layerA_pct"]["mean"] for r in r_id]
    hA_lk = [r["hyp_layerA_pct"]["mean"] for r in r_lk]

    l1, = ax1.plot(ds, w18_lk, "o-", color="#1b9e77", lw=2.3, label="2-Yr WGA Complete Success ≤18 mmHg (%)")
    l2, = ax1.plot(ds, w14_lk, "s--", color="#1f78b4", lw=2.0, label="2-Yr Strict Success ≤14 mmHg (%)")
    l3, = ax1_r.plot(ds, hA_id, "^:", color="#d95f02", lw=2.0, label="Early Hypotony Layer A — Ideal Seal (%)")
    l4, = ax1_r.plot(ds, hA_lk, "D-", color="#e31a1c", lw=2.3, label="Early Hypotony Layer A — Real Peri-Stent Leak (%)")

    ax1.axvline(45.0, color="#555555", ls="--", lw=1.1, alpha=0.7)
    ax1.text(46.0, 22, "45 µm\n(XEN 45)", fontsize=8.5, color="#333333")
    ax1.axvline(63.0, color="#555555", ls=":", lw=1.1, alpha=0.7)
    ax1.text(64.0, 22, "63 µm\n(XEN 63)", fontsize=8.5, color="#333333")

    ax1.set_xlabel("Lumen Inner Diameter $d$ ($\\mu$m, MMC = 0.4 mg/mL)")
    ax1.set_ylabel("2-Year WGA Complete Success (%)", color="#1b9e77")
    ax1_r.set_ylabel("Early Hypotony Layer A (<6 mmHg, %)", color="#e31a1c")
    ax1.set_ylim(10, 80); ax1_r.set_ylim(0, 65)
    ax1.set_title("A. The 45 µm Lumen Paradox: Leak Erodes Early Safety While Resistance Penalizes 2-Yr Efficacy", fontsize=9.5)
    ax1.legend(handles=[l1, l2, l3, l4], fontsize=7.8, loc="upper left", frameon=True, framealpha=0.9)

    # Panel B: Pareto Frontier (Early Persistent Hypotony Layer B vs 2-Yr WGA Success)
    for reg, col, mk, lbl in [
        ("regime_A_ideal_seal", "#1f78b4", "o", "Ideal Seal ($G_{\\mathrm{leak}}=0$)"),
        ("regime_B_real_leak_xen", "#e31a1c", "s", "Real-World Peri-Stent Leak"),
    ]:
        xs = [r["hyp_layerB_pct"]["mean"] for r in t1["grid"][reg]]
        ys = [r["wga18_2y_pct"]["mean"] for r in t1["grid"][reg]]
        ax2.scatter(xs, ys, s=30, color=col, marker=mk, alpha=0.35)
        pf = t1["pareto_front_ideal_seal"] if reg == "regime_A_ideal_seal" else t1["pareto_front_real_leak"]
        ax2.plot([p["risk_mean"] for p in pf], [p["eff_mean"] for p in pf], "-o", color=col, lw=2.3, ms=5.5, label=f"Pareto Front: {lbl}")

    # Annotate commercial benchmarks (Real Leak)
    for b in t1["commercial_benchmarks"]:
        if b["mmc_conc"] == 0.4:
            rx = b["real_leak"]["hyp_layerB_pct"]["mean"]
            ry = b["real_leak"]["wga18_2y_pct"]["mean"]
            ax2.scatter([rx], [ry], s=110, marker="*", color="gold", edgecolors="black", lw=1.1, zorder=6)
            ax2.annotate(b["label"], (rx + 0.4, ry - 2.0), fontsize=8, weight="bold")

    ax2.set_xlabel("Early Persistent Hypotony Risk — Layer B (%) [Mechanistic Relative Risk]")
    ax2.set_ylabel("2-Year WGA Complete Success ≤18 mmHg (%)")
    ax2.set_title("B. Safety–Efficacy Pareto Frontier Across All (Diameter × MMC) Designs", fontsize=9.5)
    ax2.legend(fontsize=8.2, loc="lower right")

    fig.suptitle("In Silico Trial 1: Quantitative Dissection of the 45 µm Lumen Paradox & Pareto Frontier", fontsize=12, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _save_both(fig, "fig2_lumen_paradox_tradeoff")


def plot_fig3_smart_shunt_rct() -> None:
    t2 = json.loads((OUT3B / "trial2_smart_shunt_rct.json").read_text(encoding="utf-8"))
    s04 = t2["strata"]["MMC_04"]
    arms = s04["arms"]
    order = ["Arm1_XEN45", "Arm2_XEN63", "Arm3_PreserFlo70", "Arm4_Trab", "Arm5_SmartShunt_D21_Ideal"]
    colors = ["#e31a1c", "#ff7f00", "#1f78b4", "#33a02c", "#6a3d9a"]

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0))

    # Panel A: 0-36m IOP Trajectories (MMC 0.4 mg/mL)
    ax = axes[0]
    for aid, col in zip(order, colors):
        r = arms[aid]
        t_mo = np.array(r["traj_days"]) / 30.4375
        lw = 2.6 if "Smart" in aid else 1.8
        ax.plot(t_mo, r["traj_iop_mean"], lw=lw, color=col, label=r["label"])
        if "Smart" in aid:
            ax.fill_between(t_mo, r["traj_iop_p10"], r["traj_iop_p90"], color=col, alpha=0.14)
    ax.axvline(21.0 / 30.4375, color="#6a3d9a", ls=":", lw=1.2)
    ax.set_xlabel("Follow-up Time (Months)")
    ax.set_ylabel("Unmedicated Mean IOP (mmHg)")
    ax.set_title("A. 0–36 Month IOP Trajectories (MMC 0.4 mg/mL)")
    ax.set_ylim(5, 22)
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel B: Kaplan-Meier Cumulative WGA Complete Success (<=18 mmHg)
    ax = axes[1]
    for aid, col in zip(order, colors):
        r = arms[aid]
        km_mo = np.array(r["km_days"]) / 30.4375
        lw = 2.6 if "Smart" in aid else 1.8
        ax.step(km_mo, r["km_wga18_mean"], where="post", lw=lw, color=col, label=f"{r['label']} ({r['wga18_2y_pct']['mean']:.1f}% @2y)")
    ax.set_xlabel("Follow-up Time (Months)")
    ax.set_ylabel("Cumulative WGA Complete Success ≤18 mmHg (%)")
    ax.set_title("B. Longitudinal WGA Survival Curves (MMC 0.4)")
    ax.set_ylim(20, 102)
    ax.legend(fontsize=7.3, loc="lower left")

    # Panel C: Paired Risk Difference Forest Plot (Smart Shunt D21 vs Fixed Arms)
    ax = axes[2]
    cmp = s04["paired_comparisons"]["Arm5_SmartShunt_D21_Ideal"]
    refs = ["Arm1_XEN45", "Arm2_XEN63", "Arm3_PreserFlo70", "Arm4_Trab"]
    ref_lbls = ["vs Fixed XEN 45", "vs Fixed XEN 63", "vs Fixed PreserFlo 70", "vs Trabeculectomy"]
    y_pos = np.arange(len(refs))

    for i, ref in enumerate(refs):
        eff = cmp[f"vs_{ref}"]["wga18_2y_rd"]
        hyp = cmp[f"vs_{ref}"]["hyp_layerA_rd"]
        ax.errorbar([eff["rd_mean_pct"]], [i - 0.14], xerr=[[eff["rd_mean_pct"] - eff["cri5_pct"]], [eff["cri95_pct"] - eff["rd_mean_pct"]]],
                    fmt="o", color="#1b9e77", capsize=3.5, lw=2.0, label="2-Yr WGA18 Gain (RD %)" if i == 0 else None)
        ax.errorbar([hyp["rd_mean_pct"]], [i + 0.14], xerr=[[hyp["rd_mean_pct"] - hyp["cri5_pct"]], [hyp["cri95_pct"] - hyp["rd_mean_pct"]]],
                    fmt="s", color="#e31a1c", capsize=3.5, lw=2.0, label="Early Hypotony Layer A Diff (RD %)" if i == 0 else None)

    ax.axvline(0.0, color="#222222", ls="--", lw=1.1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ref_lbls)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Risk Difference: Smart Shunt − Comparator (%, 90% CrI)")
    ax.set_title("C. Paired Head-to-Head Net Clinical Benefit")
    ax.legend(fontsize=7.6, loc="lower right")

    fig.suptitle("In Silico Trial 2: Paired 5-Arm Virtual RCT of Delayed-Opening (Day-21 Ripcord) Shunt (100,000 Virtual Eyes / Arm)", fontsize=12, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _save_both(fig, "fig3_smart_shunt_virtual_rct")


def plot_fig4_phenotype_heatmap() -> None:
    t3 = json.loads((OUT3B / "trial3_phenotype_sensitivity.json").read_text(encoding="utf-8"))
    mat = t3["phenotype_matrix"]
    pids = ["Mod_Std", "Mod_HighScar", "High_Std", "High_HighScar"]
    plbls = ["Mod IOP (21)\nStd Scar (1.0x)", "Mod IOP (21)\nHigh Scar (1.5x)", "High IOP (30)\nStd Scar (1.0x)", "High IOP (30)\nHigh Scar (1.5x)"]
    sids = ["XEN45_04", "XEN63_04", "PreserFlo_02", "PreserFlo_04", "Trab_02", "Trab_04", "SmartShunt_04"]
    slbls = ["XEN 45\n0.4 MMC", "XEN 63\n0.4 MMC", "PreserFlo\n0.2 MMC", "PreserFlo\n0.4 MMC", "Trab\n0.2 MMC", "Trab\n0.4 MMC", "Smart Shunt\n0.4 MMC"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2), sharey=True)
    for ax, metric, title, cmap in [
        (ax1, "wga18_2y_pct", "A. 2-Year WGA Complete Success ≤18 mmHg (%)", "YlGnBu"),
        (ax2, "wga14_2y_pct", "B. 2-Year Strict Target Success ≤14 mmHg (%)", "YlOrRd"),
    ]:
        Z = np.array([[mat[p]["strategies"][s][metric]["mean"] for s in sids] for p in pids])
        im = ax.imshow(Z, cmap=cmap, aspect="auto", vmin=5, vmax=80)
        for i in range(len(pids)):
            for j in range(len(sids)):
                val = Z[i, j]
                txt_col = "white" if val > 50 else "black"
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_col, fontsize=8.8, weight="bold")
        ax.set_xticks(range(len(sids)))
        ax.set_xticklabels(slbls, fontsize=8.3)
        ax.set_title(title, fontsize=10.2)
        fig.colorbar(im, ax=ax, shrink=0.88, label="Success (%)")

    ax1.set_yticks(range(len(pids)))
    ax1.set_yticklabels(plbls, fontsize=8.8)
    fig.suptitle("In Silico Trial 3: Precision Surgery Decision Heatmap Across 2×2 Clinical Patient Phenotypes", fontsize=12, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _save_both(fig, "fig4_phenotype_decision_heatmap")


def plot_fig5_variance_structural_sensitivity() -> None:
    ve = json.loads((OUT3B / "variance_engine_locked.json").read_text(encoding="utf-8"))
    t3 = json.loads((OUT3B / "trial3_phenotype_sensitivity.json").read_text(encoding="utf-8"))
    ss = t3["variance_structural_sensitivity"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # Panel A: V2a vs V2b CRN Calibration Metrics
    metrics = ["SD RMSE\n(mmHg)", "SD Slope\n(×10)", "SD Spearman\nρ (×10)"]
    v2a_vals = [ve["V2a_UnimodalLogNormal"]["sd_rmse_mmhg"], 10 * ve["V2a_UnimodalLogNormal"]["calibration_slope"], 10 * ve["V2a_UnimodalLogNormal"]["spearman_rho"]]
    v2b_vals = [ve["V2b_EncapsulationMixture"]["sd_rmse_mmhg"], 10 * ve["V2b_EncapsulationMixture"]["calibration_slope"], 10 * ve["V2b_EncapsulationMixture"]["spearman_rho"]]
    x = np.arange(len(metrics))
    w = 0.35
    ax1.bar(x - w / 2, v2a_vals, width=w, color="#8da0cb", label=f"V2a Unimodal (AIC={ve['V2a_UnimodalLogNormal']['aic']:.0f})")
    ax1.bar(x + w / 2, v2b_vals, width=w, color="#1b9e77", label=f"V2b Encapsulation (AIC={ve['V2b_EncapsulationMixture']['aic']:.0f})")
    ax1.set_xticks(x); ax1.set_xticklabels(metrics)
    ax1.set_ylabel("Metric Value")
    ax1.set_title(f"A. CRN Nested Fit: V2b vs V2a ($\\Delta\\log L = {ve['nested_delta_loglik_v2b_minus_v2a']:+.1f}$, Zero Hits)")
    ax1.legend(fontsize=8.2)

    # Panel B: Trial 2 5-Arm 2-Year WGA Success Concordance (V2a vs V2b)
    arm_lbls = ["XEN 45", "XEN 63", "PreserFlo 70", "Trab", "Smart Shunt"]
    xa = np.arange(len(arm_lbls))
    ax2.plot(xa, ss["v2a_wga18_2y_mmc04"], "o--", color="#8da0cb", lw=2.0, ms=7, label="V2a Engine (WGA ≤18 mmHg)")
    ax2.plot(xa, ss["v2b_wga18_2y_mmc04"], "s-", color="#1b9e77", lw=2.3, ms=7, label="V2b Engine (WGA ≤18 mmHg)")
    ax2.plot(xa, ss["v2a_wga14_2y_mmc04"], "^:", color="#fc8d62", lw=1.8, ms=6, label="V2a Engine (WGA ≤14 mmHg)")
    ax2.plot(xa, ss["v2b_wga14_2y_mmc04"], "D-", color="#d95f02", lw=2.1, ms=6, label="V2b Engine (WGA ≤14 mmHg)")
    ax2.set_xticks(xa); ax2.set_xticklabels(arm_lbls)
    ax2.set_ylabel("2-Year WGA Complete Success (%)")
    ax2.set_title(f"B. Trial 2 Structural Sensitivity: Rank Concordance $\\rho_{{18}}={ss['rank_spearman_wga18']:.2f}$, $\\rho_{{14}}={ss['rank_spearman_wga14']:.2f}$")
    ax2.legend(fontsize=7.8, loc="lower right")

    fig.suptitle("Gate 3B Task 0 & Trial 3: CRN Variance Engine Selection & Structural Sensitivity Verification", fontsize=12, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _save_both(fig, "fig5_variance_structural_sensitivity")


def main() -> None:
    plot_fig1_pareto_lumen_mmc_atlas()
    plot_fig2_lumen_paradox()
    plot_fig3_smart_shunt_rct()
    plot_fig4_phenotype_heatmap()
    plot_fig5_variance_structural_sensitivity()
    print("Generated all 5 Gate 3B publication figures (PNG + PDF) in outputs/gate3b/")


if __name__ == "__main__":
    main()
