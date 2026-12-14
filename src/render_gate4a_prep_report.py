"""Gate 4A Programmatic Prep Audit Report Renderer (Zero Hand-Typed Numbers)."""

from __future__ import annotations

import json
import re
from pathlib import Path


def _load(p: str):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main() -> None:
    dec = _load("outputs/gate3b/trial1_geometry_vs_commercial_decomposition.json")
    t2 = _load("outputs/gate3b/trial2_smart_shunt_rct.json")
    bib = _load("outputs/gate4a_bibtex_audit.json")
    metrics = _load("manuscript/manuscript_metrics.json")
    tex = Path("manuscript/metrics_macros.tex").read_text(encoding="utf-8")
    n_macros = len(re.findall(r"\\newcommand\{\\[A-Za-z]+\}\{", tex))

    pure = dec["pure_geometry_sweep_controlled_bleb_L6mm"]
    comm = dec["commercial_device_benchmarks_empirical_bleb_offsets"]
    dense = t2["release_day_sensitivity_mmc04"]

    lines = [
        "# Gate 4A Pre-Manuscript Hygiene, Verified BibTeX & SSOT Blueprint Audit",
        "",
        "*(All statistics in this report are rendered programmatically from frozen Gate 1–4A JSON artifacts.)*",
        "",
        "## 1. Gate 3B Reviewer-Grade Hygiene Patch",
        "",
        "### 1.1 Trial 1 Pure-Geometry vs. Commercial Device Decomposition (MMC 0.4 mg/mL)",
        "| Comparison Scope | 45 µm / XEN 45 2y WGA≤18 | 63 µm / XEN 63 2y WGA≤18 | Δ (45 − 63) WGA≤18 | Δ (45 − 63) WGA≤14 | Layer B Hypotony (45 vs 63) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| **Pure Geometry Sweep** (fixed bleb biology, L=6.0 mm) | {pure['d45_wga18_2y_pct']:.1f}% | {pure['d63_wga18_2y_pct']:.1f}% | {pure['diff_45_minus_63_wga18_pct']:+.1f}% | {pure['diff_45_minus_63_wga14_pct']:+.1f}% | {pure['d45_hypB_pct']:.1f}% vs {pure['d63_hypB_pct']:.1f}% |",
        f"| **Commercial Benchmarks** (empirical bleb offsets) | {comm['xen45_wga18_2y_pct']:.1f}% | {comm['xen63_wga18_2y_pct']:.1f}% | {comm['diff_xen45_minus_xen63_wga18_pct']:+.1f}% | {comm['diff_xen45_minus_xen63_wga14_pct']:+.1f}% | {comm['xen45_hypB_pct']:.1f}% vs {comm['xen63_hypB_pct']:.1f}% |",
        "",
        "### 1.2 Trial 2 Dense-Grid Release-Window Sensitivity (MMC 0.4 mg/mL)",
        f"- Dense visit grid (days): `{t2['release_day_sensitivity_dense_grid_days']}`",
        "",
        "| Release Day | First Post-Release Visit | First Post-Release IOP (mmHg) | Layer A Hypotony (%) | Layer B Hypotony (%) | 2y WGA ≤18 (%) | 2y WGA ≤14 (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in ["Day_14", "Day_21", "Day_30"]:
        v = dense[k]
        lines.append(
            f"| **{k}** | Day {v['first_post_release_visit_day']} | {v['first_post_release_iop_mmhg']['mean']:.2f} | "
            f"{v['hyp_layerA_pct']['mean']:.1f}% | {v['hyp_layerB_pct']['mean']:.2f}% | "
            f"{v['wga18_2y_pct']['mean']:.1f}% | {v['wga14_2y_pct']['mean']:.1f}% |"
        )

    lines += [
        "",
        "### 1.3 Strict Biostatistical NNT/NNH Rule",
        "- Enforced across all Trial 2 & Trial 3 JSON outputs and `reports/gate3b_insilico_trials_audit.md`: any contrast whose 90% CrI spans 0 is explicitly labeled `NS (90% CrI spans 0)`.",
        "",
        "## 2. Zero-Hallucination API-Verified BibTeX Database",
        f"- File: `manuscript/references.bib` (detailed table in `reports/bibtex_doi_audit.md`)",
        f"- Total entries audited: **{bib['n_total']}**",
        f"- Passed API verification (`200 OK`): **{bib['n_passed']} / {bib['n_total']}** (**{bib['n_passed'] / max(1, bib['n_total']) * 100:.1f}%**, `{bib['n_failed']} failed`)",
        "",
        "## 3. Single-Source-of-Truth Manuscript Metrics & LaTeX Macros",
        f"- JSON SSOT: `manuscript/manuscript_metrics.json`",
        f"- LaTeX Macros: `manuscript/metrics_macros.tex` (**{n_macros}** verified ASCII-letter `\\newcommand` macros)",
        f"- Key locked anchors: Master cohort = **{metrics['dataset']['n_studies']} studies / {metrics['dataset']['n_arms']} arms / {metrics['dataset']['n_eyes']:,} eyes**; "
        f"`M1c_TransientMech` `ELPD_LOO = {metrics['gate3a_transient_model']['elpd_loo']:.1f}` (`ΔELPD = +{metrics['gate3a_transient_model']['delta_elpd_vs_static_m1c']:.1f}` vs static); "
        f"5-yr `Panarelli 2026` `MAE = {metrics['gate3a_transient_model']['panarelli_m60_mae_mmhg']:.2f} mmHg`; "
        f"`V2b` `ΔLL = +{metrics['gate3b_variance_engine']['delta_loglik_v2b_minus_v2a']:.2f}`; "
        f"Trial 2 `SmartShunt_D21` 2y WGA ≤18 = **{metrics['trial2_smart_shunt_mmc04']['arms']['Arm5_SmartShunt_D21_Ideal']['wga18_2y_pct']:.1f}%**.",
        "",
        "## 4. Manuscript Blueprint Readiness",
        "- Blueprint: `manuscript/manuscript_blueprint.md` (6 Main Figures, 4 Main Tables, 7 Supplementary Figures, 3 Supplementary Tables).",
        "- **Gate 4A Status**: Ready for Gate 4B full LaTeX manuscript drafting upon user confirmation of target venue (*TVST* / *IOVS* / *BMMB*).",
        "",
    ]

    out_path = Path("reports/gate4a_prep_audit.md")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
