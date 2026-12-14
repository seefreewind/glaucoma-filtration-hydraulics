"""Programmatic builder for Gate 2A-Final datasets (zero-hallucination, provenance-locked).

Consumes:
- outputs/gate2a_vector_plot_extractions.json (exact vector coordinates for Panarelli 2024, Beckers 2022, Sheybani 2023)
- data/raw_papers/ncbi_metadata_cache.json (canonical PMID/DOI metadata)
- data/real/rct_longitudinal_extracted.csv (existing OA seed arms; AHMED_2025_39915236 superseded by SHEYBANI_2023_36972738)
- Verified MinerU Markdown tables for Maheshwari 2024, Ghanbarnia 2026, Tan 2024, Berkache 2026, Panarelli 2026

Outputs:
1. data/manual_uploads/top10_primary_arms.csv
2. data/real/external_validation_longterm_m60.csv
3. data/real/rct_longitudinal_extended_no_mmc.csv
4. data/real/external_validation_arm_endpoints.csv
5. data/real/excluded_manual_studies.csv
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

NCBI_CACHE = json.loads(Path("data/raw_papers/ncbi_metadata_cache.json").read_text(encoding="utf-8"))
VEC = json.loads(Path("outputs/gate2a_vector_plot_extractions.json").read_text(encoding="utf-8"))


def _meta(pmid: str) -> Dict[str, Any]:
    rec = NCBI_CACHE[pmid]
    return {
        "first_author": rec["first_author"],
        "year": int(rec["year"]),
        "pmid": str(pmid),
        "doi": rec["doi"].strip(),
    }


def _row(
    study_id: str,
    pmid: str,
    design: str,
    arm_id: str,
    procedure: str,
    n_base: int,
    washout: str,
    base_iop: float,
    base_iop_sd: float,
    pre_washout_meds: float,
    mmc_conc: float | None,
    mmc_dose_ug: float | None,
    mmc_route: str,
    mmc_dur: float | None,
    time_day: int,
    n_t: int,
    iop_mean: float,
    iop_sd: float,
    disp_type: str,
    meds_mean: float | None,
    meds_sd: float | None,
    data_source: str,
    anchor: str,
    needling_pct: float | None = None,
    hypotony_pct: float | None = None,
    hypotony_def: str = "",
    cs_12m: float | None = None,
    qs_12m: float | None = None,
    success_def: str = "",
    sensitivity_flag: str = "clean_standalone_oag",
    notes: str = "",
) -> Dict[str, Any]:
    m = _meta(pmid)
    is_wo = "Yes" if washout == "Yes" else "No"
    meds_at_iop = 0.0 if is_wo == "Yes" else pre_washout_meds
    return {
        "study_id": study_id,
        "first_author": m["first_author"],
        "year": m["year"],
        "pmid": m["pmid"],
        "doi": m["doi"],
        "design": design,
        "arm_id": arm_id,
        "procedure": procedure,
        "sample_size_baseline": n_base,
        "baseline_washout": washout,
        "baseline_iop_is_washed_out": is_wo,
        "baseline_iop_mean": base_iop,
        "baseline_iop_sd": base_iop_sd,
        "baseline_meds_mean": pre_washout_meds,
        "baseline_meds_at_iop_measurement": meds_at_iop,
        "pre_washout_meds_mean": pre_washout_meds,
        "mmc_conc_mg_ml": mmc_conc if mmc_conc is not None else "",
        "mmc_dose_ug": mmc_dose_ug if mmc_dose_ug is not None else "",
        "mmc_route": mmc_route,
        "mmc_duration_min": mmc_dur if mmc_dur is not None else "",
        "time_day": time_day,
        "n_at_timepoint": n_t,
        "iop_mean": iop_mean,
        "iop_sd": iop_sd,
        "dispersion_original_type": disp_type,
        "meds_mean": meds_mean if meds_mean is not None else "",
        "meds_sd": meds_sd if meds_sd is not None else "",
        "data_source": data_source,
        "source_evidence_anchor": anchor,
        "needling_rate_pct": needling_pct if needling_pct is not None else "",
        "early_hypotony_rate_pct": hypotony_pct if hypotony_pct is not None else "",
        "hypotony_definition": hypotony_def,
        "complete_success_12m_pct": cs_12m if cs_12m is not None else "",
        "qualified_success_12m_pct": qs_12m if qs_12m is not None else "",
        "success_definition": success_def,
        "sensitivity_flag": sensitivity_flag,
        "notes": notes,
    }


def build_primary_manual_arms() -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. INN005 (Merged Baker 2021 PMID 34051211 + Panarelli 2024 PMID 37769852)
    # PreserFlo N=395 vs Trab N=132, 0.2 mg/mL MMC Sponge 2 min, no washout.
    # Exact text SDs at Baseline (4.9/5.0), Year 1 (4.3/4.3 from Baker), Year 2 (3.9/3.7 from Panarelli);
    # vector CI95->SD from Panarelli Fig 4 for intermediate visits.
    # Meds from Panarelli Fig 5A (Baseline/Y1/M18/Y2) & Baker text (Baseline/Y1 SD).
    # ------------------------------------------------------------------
    inn = VEC["INN005_BAKER2021_PANARELLI2024"]
    ms_meds_map = {m["time_day"]: (m["meds_mean_printed"], m["meds_sd_vector"]) for m in inn["microshunt_meds"]}
    tr_meds_map = {m["time_day"]: (m["meds_mean_printed"], m["meds_sd_vector"]) for m in inn["trab_meds"]}
    # Override exact text-reported Meds SD at Baseline & Year 1 from Baker 2021 p.1 (Abstract) & Panarelli 2024
    ms_meds_map[0] = (3.1, 1.0)
    ms_meds_map[365] = (0.6, 1.1)
    tr_meds_map[0] = (2.9, 0.9)  # Panarelli Fig 5A / Table 1 (3.0 in Baker ITT)
    tr_meds_map[365] = (0.3, 0.9)

    ms_text_sd = {0: 4.9, 365: 4.3, 730: 3.9}
    tr_text_sd = {0: 5.0, 365: 4.3, 730: 3.7}

    for p in inn["microshunt_iop"]:
        td = int(p["time_day"])
        is_text_sd = td in ms_text_sd
        sd_val = ms_text_sd[td] if is_text_sd else p["sd_from_ci95"]
        dtype = "SD" if is_text_sd else "CI95"
        dsrc = "Table" if td in (0, 365, 730) else "Vector_PDF_Plot"
        anchor = (
            f"PANARELLI_2024_37769852.pdf | Fig 4 & Text ({p['visit']}) | p.6"
            if td != 365
            else "BAKER_2021_34051211.pdf & PANARELLI_2024_37769852.pdf | Abstract & Fig 4 (Year 1) | p.1,6"
        )
        mm, msd = ms_meds_map.get(td, (None, None))
        rows.append(_row(
            study_id="INN005_BAKER2021_PANARELLI2024",
            pmid="37769852",
            design="RCT",
            arm_id="INN005_PreserFlo_MMC02_Sponge",
            procedure="PreserFlo",
            n_base=395, washout="No",
            base_iop=21.1, base_iop_sd=4.9, pre_washout_meds=3.1,
            mmc_conc=0.2, mmc_dose_ug=None, mmc_route="Sponge", mmc_dur=2.0,
            time_day=td, n_t=int(p["n"]), iop_mean=float(p["mean_printed"]), iop_sd=float(sd_val),
            disp_type=dtype, meds_mean=mm, meds_sd=msd,
            data_source=dsrc, anchor=anchor,
            needling_pct=24.8, hypotony_pct=30.9, hypotony_def="IOP < 6 mmHg at any time",
            cs_12m=None, qs_12m=53.9,
            success_def=">=20% IOP reduction from baseline without increasing meds (overall 53.9% at 1y, 50.6% at 2y)",
            sensitivity_flag="clean_standalone_oag",
            notes="Merged INN-005 NCT01881425 (Baker 2021 PMID 34051211 + Panarelli 2024 PMID 37769852); single cohort to prevent double counting.",
        ))

    for p in inn["trab_iop"]:
        td = int(p["time_day"])
        is_text_sd = td in tr_text_sd
        sd_val = tr_text_sd[td] if is_text_sd else p["sd_from_ci95"]
        dtype = "SD" if is_text_sd else "CI95"
        dsrc = "Table" if td in (0, 365, 730) else "Vector_PDF_Plot"
        anchor = (
            f"PANARELLI_2024_37769852.pdf | Fig 4 & Text ({p['visit']}) | p.6"
            if td != 365
            else "BAKER_2021_34051211.pdf & PANARELLI_2024_37769852.pdf | Abstract & Fig 4 (Year 1) | p.1,6"
        )
        mm, msd = tr_meds_map.get(td, (None, None))
        rows.append(_row(
            study_id="INN005_BAKER2021_PANARELLI2024",
            pmid="37769852",
            design="RCT",
            arm_id="INN005_Trab_MMC02_Sponge",
            procedure="Trab",
            n_base=132, washout="No",
            base_iop=21.1, base_iop_sd=5.0, pre_washout_meds=2.9,
            mmc_conc=0.2, mmc_dose_ug=None, mmc_route="Sponge", mmc_dur=2.0,
            time_day=td, n_t=int(p["n"]), iop_mean=float(p["mean_printed"]), iop_sd=float(sd_val),
            disp_type=dtype, meds_mean=mm, meds_sd=msd,
            data_source=dsrc, anchor=anchor,
            needling_pct=9.1, hypotony_pct=51.1, hypotony_def="IOP < 6 mmHg at any time",
            cs_12m=None, qs_12m=72.7,
            success_def=">=20% IOP reduction from baseline without increasing meds (overall 72.7% at 1y, 64.4% at 2y)",
            sensitivity_flag="clean_standalone_oag",
            notes="Merged INN-005 NCT01881425 (Baker 2021 PMID 34051211 + Panarelli 2024 PMID 37769852); single cohort to prevent double counting.",
        ))

    # ------------------------------------------------------------------
    # 2. BECKERS 2022 (PMID 34329772) - PreserFlo 0.2 vs 0.4 mg/mL MMC Sponge (2y)
    # Exact text Mean +/- SD at Baseline, Year 1, Year 2; vector Fig 7 mean & IQR->SD for intermediate visits;
    # exact printed Meds at all 9 visits from Fig 10 (p.12), text SD at Baseline & Year 2.
    # ------------------------------------------------------------------
    bck = VEC["BECKERS_2022_34329772"]
    bck_meds_02 = {0: (2.2, 1.3), 1: (0.0, None), 7: (0.0, None), 28: (0.0, None), 90: (0.1, None), 180: (0.6, None), 270: (0.7, None), 365: (0.8, None), 730: (0.9, 1.1)}
    bck_meds_04 = {0: (2.0, 1.3), 1: (0.1, None), 7: (0.1, None), 28: (0.0, None), 90: (0.1, None), 180: (0.1, None), 270: (0.1, None), 365: (0.3, None), 730: (0.1, 0.4)}

    for p in bck["mmc02_iop"]:
        td = int(p["time_day"])
        is_text = p["anchor_mean"] is not None
        iop_m = float(p["anchor_mean"]) if is_text else float(p["mean_vector"])
        iop_s = float(p["anchor_sd"]) if is_text else float(p["sd_from_iqr"])
        dtype = "SD" if is_text else "IQR"
        dsrc = "Table" if is_text else "Vector_PDF_Plot"
        anchor = f"BECKERS_2022_34329772.pdf | {'Text & Table 6' if is_text else 'Fig 7'} & Fig 10 ({p['visit']}) | p.7,9,12"
        mm, msd = bck_meds_02[td]
        rows.append(_row(
            study_id="BECKERS_2022_34329772",
            pmid="34329772",
            design="Prospective",
            arm_id="BECKERS_PreserFlo_MMC02_Sponge",
            procedure="PreserFlo",
            n_base=32, washout="No",
            base_iop=20.9, base_iop_sd=2.5, pre_washout_meds=2.2,
            mmc_conc=0.2, mmc_dose_ug=None, mmc_route="Sponge", mmc_dur=2.5,
            time_day=td, n_t=int(p["n"]), iop_mean=iop_m, iop_sd=iop_s,
            disp_type=dtype, meds_mean=mm, meds_sd=msd,
            data_source=dsrc, anchor=anchor,
            needling_pct=None, hypotony_pct=0.0, hypotony_def="Transient hypotony (<6 mmHg), Table 8",
            cs_12m=None, qs_12m=None,
            success_def="2-yr overall success 78.1% (6 to <21 mmHg and >=20% IOP reduction); 51.9% med-free at Y2",
            sensitivity_flag="clean_standalone_oag",
            notes="NCT02177123 multicenter prospective standalone POAG; 0.2 mg/mL MMC sponge 2-3 min.",
        ))

    for p in bck["mmc04_iop"]:
        td = int(p["time_day"])
        is_text = p["anchor_mean"] is not None
        iop_m = float(p["anchor_mean"]) if is_text else float(p["mean_vector"])
        iop_s = float(p["anchor_sd"]) if is_text else float(p["sd_from_iqr"])
        dtype = "SD" if is_text else "IQR"
        dsrc = "Table" if is_text else "Vector_PDF_Plot"
        anchor = f"BECKERS_2022_34329772.pdf | {'Text & Table 6' if is_text else 'Fig 7'} & Fig 10 ({p['visit']}) | p.7,9,12"
        mm, msd = bck_meds_04[td]
        rows.append(_row(
            study_id="BECKERS_2022_34329772",
            pmid="34329772",
            design="Prospective",
            arm_id="BECKERS_PreserFlo_MMC04_Sponge",
            procedure="PreserFlo",
            n_base=43, washout="No",
            base_iop=21.9, base_iop_sd=3.7, pre_washout_meds=2.0,
            mmc_conc=0.4, mmc_dose_ug=None, mmc_route="Sponge", mmc_dur=2.5,
            time_day=td, n_t=int(p["n"]), iop_mean=iop_m, iop_sd=iop_s,
            disp_type=dtype, meds_mean=mm, meds_sd=msd,
            data_source=dsrc, anchor=anchor,
            needling_pct=None, hypotony_pct=16.3, hypotony_def="Transient hypotony (<6 mmHg), Table 8",
            cs_12m=None, qs_12m=None,
            success_def="2-yr overall success 74.4% (6 to <21 mmHg and >=20% IOP reduction); 90.3% med-free at Y2",
            sensitivity_flag="clean_standalone_oag",
            notes="NCT02177123 multicenter prospective standalone POAG; 0.4 mg/mL MMC sponge 2-3 min.",
        ))

    # ------------------------------------------------------------------
    # 3. MAHESHWARI 2024 (PMID 37968512) - Trab MMC 0.2 mg/mL Injection vs Sponge RCT (Table 3, 3y, 9 visits)
    # ------------------------------------------------------------------
    mah_inj = [
        ("Baseline", 0, 73, 34.21, 13.3, 2.32, 0.7),
        ("Day 1", 1, 73, 16.23, 7.0, 0.0, 0.0),
        ("Week 2", 14, 73, 17.48, 9.0, 0.04, 0.2),
        ("Month 1", 30, 73, 16.01, 8.0, 0.14, 0.4),
        ("Month 3", 90, 73, 12.10, 5.2, 0.21, 0.4),
        ("Month 6", 180, 73, 11.34, 3.7, 0.32, 0.5),
        ("Year 1", 365, 73, 11.97, 4.2, 0.40, 0.6),
        ("Year 2", 730, 73, 12.42, 4.4, 0.67, 0.9),
        ("Year 3", 1095, 73, 11.25, 3.2, 0.78, 0.9),
    ]
    mah_spg = [
        ("Baseline", 0, 75, 34.17, 10.6, 2.32, 0.8),
        ("Day 1", 1, 75, 14.19, 6.0, 0.0, 0.0),
        ("Week 2", 14, 75, 14.49, 7.8, 0.01, 0.1),
        ("Month 1", 30, 75, 15.07, 8.0, 0.11, 0.4),
        ("Month 3", 90, 75, 12.81, 5.6, 0.24, 0.6),
        ("Month 6", 180, 75, 12.57, 4.7, 0.56, 0.9),
        ("Year 1", 365, 75, 13.60, 5.3, 0.75, 1.0),
        ("Year 2", 730, 75, 11.77, 2.8, 0.97, 1.0),
        ("Year 3", 1095, 75, 11.81, 3.2, 1.13, 1.1),
    ]
    for vn, td, n_t, im, isd, mm, msd in mah_inj:
        rows.append(_row(
            study_id="MAHESHWARI_2024_37968512",
            pmid="37968512",
            design="RCT",
            arm_id="MAHESHWARI_Trab_MMC02_Injection",
            procedure="Trab",
            n_base=73, washout="No",
            base_iop=34.21, base_iop_sd=13.3, pre_washout_meds=2.32,
            mmc_conc=0.2, mmc_dose_ug=20.0, mmc_route="Injection", mmc_dur=None,
            time_day=td, n_t=n_t, iop_mean=im, iop_sd=isd,
            disp_type="SD", meds_mean=mm, meds_sd=msd,
            data_source="Table", anchor=f"MAHESHWARI_2024_37968512.pdf | Table 3 ({vn}) | p.3",
            needling_pct=6.8, hypotony_pct=2.7, hypotony_def="Clinical hypotony, Table 4",
            cs_12m=None, qs_12m=None,
            success_def="3-yr complete 59.1%, overall 75.3% (IOP 6-21 or >=20% reduction)",
            sensitivity_flag="includes_pacg",
            notes="0.1 mL of 0.2 mg/mL (20 ug) subconjunctival MMC injection; 73 eyes (66 subjects); includes 45.2% PACG (flag for OAG-only sensitivity).",
        ))
    for vn, td, n_t, im, isd, mm, msd in mah_spg:
        rows.append(_row(
            study_id="MAHESHWARI_2024_37968512",
            pmid="37968512",
            design="RCT",
            arm_id="MAHESHWARI_Trab_MMC02_Sponge",
            procedure="Trab",
            n_base=75, washout="No",
            base_iop=34.17, base_iop_sd=10.6, pre_washout_meds=2.32,
            mmc_conc=0.2, mmc_dose_ug=None, mmc_route="Sponge", mmc_dur=2.0,
            time_day=td, n_t=n_t, iop_mean=im, iop_sd=isd,
            disp_type="SD", meds_mean=mm, meds_sd=msd,
            data_source="Table", anchor=f"MAHESHWARI_2024_37968512.pdf | Table 3 ({vn}) | p.3",
            needling_pct=9.3, hypotony_pct=1.3, hypotony_def="Clinical hypotony, Table 4",
            cs_12m=None, qs_12m=None,
            success_def="3-yr complete 47.6%, overall 70.7% (IOP 6-21 or >=20% reduction)",
            sensitivity_flag="includes_pacg",
            notes="0.2 mg/mL MMC sponge; 75 eyes (71 subjects); includes 58.6% PACG (flag for OAG-only sensitivity).",
        ))

    # ------------------------------------------------------------------
    # 4. SHEYBANI 2023 (PMID 36972738) - GPS 12-Month RCT (XEN45 N=95 vs Trab N=44, 40 ug Injection)
    # Supersedes AHMED_2025_39915236 POAG subgroup!
    # ------------------------------------------------------------------
    shy = VEC["SHEYBANI_2023_36972738"]
    shy_xen_meds = {0: (2.8, 1.2), 30: (0.4, 1.0), 90: (0.6, 1.1), 180: (0.7, 1.2), 270: (0.7, 1.3), 365: (0.6, 1.1)}
    shy_trb_meds = {0: (2.5, 1.3), 30: (0.2, 0.6), 90: (0.1, 0.4), 180: (0.3, 0.8), 270: (0.3, 0.6), 365: (0.3, 0.6)}
    shy_xen_text_sd = {0: 5.8, 365: 4.1}
    shy_trb_text_sd = {0: 5.7, 365: 3.5}

    for p in shy["xen45_iop"]:
        td = int(p["time_day"])
        is_text = td in shy_xen_text_sd
        sd_val = shy_xen_text_sd[td] if is_text else p["sd_vector"]
        dsrc = "Table" if is_text else "Vector_PDF_Plot"
        mm, msd = shy_xen_meds[td]
        rows.append(_row(
            study_id="SHEYBANI_2023_36972738",
            pmid="36972738",
            design="RCT",
            arm_id="SHEYBANI_XEN45_MMC40ug_Injection",
            procedure="XEN45",
            n_base=95, washout="No",
            base_iop=23.1, base_iop_sd=5.8, pre_washout_meds=2.8,
            mmc_conc=0.4, mmc_dose_ug=40.0, mmc_route="Injection", mmc_dur=None,
            time_day=td, n_t=int(p["n"]), iop_mean=float(p["mean_printed"]), iop_sd=float(sd_val),
            disp_type="SD", meds_mean=mm, meds_sd=msd,
            data_source=dsrc, anchor=f"SHEYBANI_2023_36972738.pdf | Fig 3 ({p['visit']}) | p.7",
            needling_pct=23.2, hypotony_pct=23.2, hypotony_def="IOP < 6 mmHg at any time (Table 4; clinical hypotony 1.1%)",
            cs_12m=44.2, qs_12m=62.1,
            success_def="IOP <=18 mmHg and >=20% IOP reduction without/with meds (Fig 4)",
            sensitivity_flag="clean_standalone_oag",
            notes="GPS NCT03654885 full ITT OAG RCT (98.9% 40 ug subconjunctival MMC injection); supersedes OA POAG subgroup AHMED_2025_39915236.",
        ))

    for p in shy["trab_iop"]:
        td = int(p["time_day"])
        is_text = td in shy_trb_text_sd
        sd_val = shy_trb_text_sd[td] if is_text else p["sd_vector"]
        dsrc = "Table" if is_text else "Vector_PDF_Plot"
        mm, msd = shy_trb_meds[td]
        rows.append(_row(
            study_id="SHEYBANI_2023_36972738",
            pmid="36972738",
            design="RCT",
            arm_id="SHEYBANI_Trab_MMC40ug_Injection",
            procedure="Trab",
            n_base=44, washout="No",
            base_iop=22.6, base_iop_sd=5.7, pre_washout_meds=2.5,
            mmc_conc=0.4, mmc_dose_ug=40.0, mmc_route="Injection", mmc_dur=None,
            time_day=td, n_t=int(p["n"]), iop_mean=float(p["mean_printed"]), iop_sd=float(sd_val),
            disp_type="SD", meds_mean=mm, meds_sd=msd,
            data_source=dsrc, anchor=f"SHEYBANI_2023_36972738.pdf | Fig 3 ({p['visit']}) | p.7",
            needling_pct=18.2, hypotony_pct=50.0, hypotony_def="IOP < 6 mmHg at any time (Table 4; clinical hypotony 22.7%)",
            cs_12m=59.1, qs_12m=72.7,
            success_def="IOP <=18 mmHg and >=20% IOP reduction without/with meds (Fig 4)",
            sensitivity_flag="clean_standalone_oag",
            notes="GPS NCT03654885 full ITT OAG RCT (86.0% 40 ug subconjunctival MMC injection, 14.0% sponge); supersedes OA POAG subgroup AHMED_2025_39915236.",
        ))

    # ------------------------------------------------------------------
    # 5. GHANBARNIA 2026 (PMID 41638527) - XEN 45 vs XEN 63 (Fig 4 printed summary table, p.9)
    # Weighted mean MMC conc from Table 1 (Continued):
    # XEN45: 36*0.1 + 21*0.2 + 1*0.3 + 42*0.4 = 24.9 / 100 = 0.249 mg/mL (77% closed injection, 23% open)
    # XEN63: 34*0.1 + 13*0.2 + 10*0.3 + 41*0.4 + 2*0.5 = 26.4 / 100 = 0.264 mg/mL (76% closed injection, 24% open)
    # ------------------------------------------------------------------
    gh_x45 = [
        ("PreOp", 0, 100, 24.5, 7.4, 3.2, 0.9),
        ("Month 1", 30, 100, 14.0, 7.8, 0.4, 1.0),
        ("Month 3", 90, 100, 15.0, 7.8, 0.7, 1.2),
        ("Month 6", 180, 97, 15.4, 6.6, 0.9, 1.3),
        ("Month 9", 270, 89, 15.5, 5.5, 1.0, 1.3),
        ("Month 12+", 365, 76, 15.8, 6.1, 1.1, 1.5),
    ]
    gh_x63 = [
        ("PreOp", 0, 100, 25.3, 7.6, 3.3, 1.1),
        ("Month 1", 30, 100, 10.4, 7.5, 0.2, 0.7),
        ("Month 3", 90, 98, 11.8, 6.8, 0.3, 0.8),
        ("Month 6", 180, 98, 12.8, 6.2, 0.4, 1.0),
        ("Month 9", 270, 91, 13.8, 7.6, 0.4, 1.0),
        ("Month 12+", 365, 83, 14.6, 7.6, 0.6, 1.1),
    ]
    for vn, td, n_t, im, isd, mm, msd in gh_x45:
        rows.append(_row(
            study_id="GHANBARNIA_2026_41638527",
            pmid="41638527",
            design="Retrospective",
            arm_id="GHANBARNIA_XEN45_MixedMMC",
            procedure="XEN45",
            n_base=100, washout="No",
            base_iop=24.5, base_iop_sd=7.4, pre_washout_meds=3.2,
            mmc_conc=0.25, mmc_dose_ug=None, mmc_route="Injection", mmc_dur=None,
            time_day=td, n_t=n_t, iop_mean=im, iop_sd=isd,
            disp_type="SD", meds_mean=mm, meds_sd=msd,
            data_source="Table", anchor=f"GHANBARNIA_2026_41638527.pdf | Fig 4 Summary Table ({vn}) | p.9",
            needling_pct=18.0, hypotony_pct=22.0, hypotony_def="Numerical hypotony IOP < 6 mmHg at >=1 visit (p.7)",
            cs_12m=43.9, qs_12m=None,
            success_def="12m complete success IOP <=14 mmHg & >=20% reduction without meds (43.9% vs 56.9%)",
            sensitivity_flag="partial_phaco_and_mixed_mmc",
            notes="26.0% combined phaco; 77.0% closed ab-interno injection / 23.0% open; MMC conc weighted mean 0.249 mg/mL (36% 0.1, 21% 0.2, 1% 0.3, 42% 0.4).",
        ))
    for vn, td, n_t, im, isd, mm, msd in gh_x63:
        rows.append(_row(
            study_id="GHANBARNIA_2026_41638527",
            pmid="41638527",
            design="Retrospective",
            arm_id="GHANBARNIA_XEN63_MixedMMC",
            procedure="XEN63",
            n_base=100, washout="No",
            base_iop=25.3, base_iop_sd=7.6, pre_washout_meds=3.3,
            mmc_conc=0.26, mmc_dose_ug=None, mmc_route="Injection", mmc_dur=None,
            time_day=td, n_t=n_t, iop_mean=im, iop_sd=isd,
            disp_type="SD", meds_mean=mm, meds_sd=msd,
            data_source="Table", anchor=f"GHANBARNIA_2026_41638527.pdf | Fig 4 Summary Table ({vn}) | p.9",
            needling_pct=16.0, hypotony_pct=50.0, hypotony_def="Numerical hypotony IOP < 6 mmHg at >=1 visit (p.7)",
            cs_12m=56.9, qs_12m=None,
            success_def="12m complete success IOP <=14 mmHg & >=20% reduction without meds (56.9% vs 43.9%)",
            sensitivity_flag="partial_phaco_and_mixed_mmc",
            notes="25.0% combined phaco; 76.0% closed ab-interno injection / 24.0% open; MMC conc weighted mean 0.264 mg/mL (34% 0.1, 13% 0.2, 10% 0.3, 41% 0.4, 2% 0.5).",
        ))

    return pd.DataFrame(rows)


def build_external_longterm_m60() -> pd.DataFrame:
    m = _meta("40912402")
    recs = [
        {
            "study_id": "PANARELLI_2026_40912402",
            "linked_training_study_id": "INN005_BAKER2021_PANARELLI2024",
            "linked_training_arm_id": "INN005_PreserFlo_MMC02_Sponge",
            **m,
            "design": "Prospective_RCT_Extension",
            "arm_id": "INN005_EXT_PreserFlo_M60",
            "procedure": "PreserFlo",
            "mmc_conc_mg_ml": 0.2,
            "mmc_route": "Sponge",
            "mmc_duration_min": 2.0,
            "n_enrolled_ext": 217,
            "n_at_m60": 198,
            "baseline_iop_mean": 20.8,
            "baseline_iop_sd": 4.9,
            "baseline_meds_mean": 3.0,
            "baseline_meds_sd": 1.0,
            "baseline_iop_is_washed_out": "No",
            "time_day": 1825,
            "iop_m60_mean": 14.2,
            "iop_m60_sd": 4.1,
            "meds_m60_mean": 1.1,
            "meds_m60_sd": 1.3,
            "complete_success_60m_pct": 24.0,
            "cumulative_success_60m_pct": 35.0,
            "data_source": "Table",
            "source_evidence_anchor": "PANARELLI_2026_40912402.pdf | Table 1, Table 5 & Effectiveness Outcomes | p.3,6-7",
            "notes": "55% observational extension of INN-005 (NCT04333433); held out strictly for 5-year steady-state extrapolation validation.",
        },
        {
            "study_id": "PANARELLI_2026_40912402",
            "linked_training_study_id": "INN005_BAKER2021_PANARELLI2024",
            "linked_training_arm_id": "INN005_Trab_MMC02_Sponge",
            **m,
            "design": "Prospective_RCT_Extension",
            "arm_id": "INN005_EXT_Trab_M60",
            "procedure": "Trab",
            "mmc_conc_mg_ml": 0.2,
            "mmc_route": "Sponge",
            "mmc_duration_min": 2.0,
            "n_enrolled_ext": 62,
            "n_at_m60": 58,
            "baseline_iop_mean": 20.1,
            "baseline_iop_sd": 3.9,
            "baseline_meds_mean": 3.0,
            "baseline_meds_sd": 0.8,
            "baseline_iop_is_washed_out": "No",
            "time_day": 1825,
            "iop_m60_mean": 10.4,
            "iop_m60_sd": 3.7,
            "meds_m60_mean": 0.7,
            "meds_m60_sd": 1.3,
            "complete_success_60m_pct": 38.0,
            "cumulative_success_60m_pct": 53.0,
            "data_source": "Table",
            "source_evidence_anchor": "PANARELLI_2026_40912402.pdf | Table 1, Table 5 & Effectiveness Outcomes | p.3,6-7",
            "notes": "55% observational extension of INN-005 (NCT04333433); held out strictly for 5-year steady-state extrapolation validation.",
        },
    ]
    return pd.DataFrame(recs)


def build_tan_2024_extended() -> pd.DataFrame:
    rows = []
    # Table 2 (p.4): 12m (308 vs 393), 24m (241 vs 245), 36m (152 vs 149)
    tan_xen = [
        ("Baseline", 0, 308, 22.4, 7.9, 2.9, 1.4),
        ("Month 12", 365, 308, 16.3, 8.5, 1.1, 1.4),
        ("Month 24", 730, 241, 17.0, 8.3, 1.1, 1.5),
        ("Month 36", 1095, 152, 18.0, 8.9, 1.2, 1.5),
    ]
    tan_trb = [
        ("Baseline", 0, 393, 19.9, 8.1, 3.4, 1.1),
        ("Month 12", 365, 393, 11.1, 6.4, 0.54, 1.1),
        ("Month 24", 730, 245, 11.8, 7.5, 0.69, 1.2),
        ("Month 36", 1095, 149, 12.6, 6.8, 0.83, 1.2),
    ]
    for vn, td, n_t, im, isd, mm, msd in tan_xen:
        rows.append(_row(
            study_id="TAN_2024_39004222",
            pmid="39004222",
            design="Retrospective",
            arm_id="TAN_XEN45_Registry_NR",
            procedure="XEN45",
            n_base=308, washout="No",
            base_iop=22.4, base_iop_sd=7.9, pre_washout_meds=2.9,
            mmc_conc=None, mmc_dose_ug=None, mmc_route="NR", mmc_dur=None,
            time_day=td, n_t=n_t, iop_mean=im, iop_sd=isd,
            disp_type="SD", meds_mean=mm, meds_sd=msd,
            data_source="Table", anchor=f"TAN_2024_39004222.pdf | Table 2 ({vn}) | p.4",
            needling_pct=27.8, hypotony_pct=None, hypotony_def="Symptomatic hypotony lower in Xen vs Trab",
            cs_12m=None, qs_12m=64.0,
            success_def=">=20% IOP reduction: 64% at 12m, 57% at 24m, 51% at 36m; 0-12m needling 21%+6.8%",
            sensitivity_flag="extended_no_mmc_registry",
            notes="Fight Glaucoma Blindness standalone registry; MMC conc/route NR (held out from M1b MMC fit, used for M1a sensitivity & external validation).",
        ))
    for vn, td, n_t, im, isd, mm, msd in tan_trb:
        rows.append(_row(
            study_id="TAN_2024_39004222",
            pmid="39004222",
            design="Retrospective",
            arm_id="TAN_Trab_Registry_NR",
            procedure="Trab",
            n_base=393, washout="No",
            base_iop=19.9, base_iop_sd=8.1, pre_washout_meds=3.4,
            mmc_conc=None, mmc_dose_ug=None, mmc_route="NR", mmc_dur=None,
            time_day=td, n_t=n_t, iop_mean=im, iop_sd=isd,
            disp_type="SD", meds_mean=mm, meds_sd=msd,
            data_source="Table", anchor=f"TAN_2024_39004222.pdf | Table 2 ({vn}) | p.4",
            needling_pct=19.8, hypotony_pct=None, hypotony_def="Symptomatic hypotony higher in Trab vs Xen",
            cs_12m=None, qs_12m=79.0,
            success_def=">=20% IOP reduction: 79% at 12m, 77% at 24m, 70% at 36m; 0-12m needling 17%+2.8%",
            sensitivity_flag="extended_no_mmc_registry",
            notes="Fight Glaucoma Blindness standalone registry; MMC conc/route NR (held out from M1b MMC fit, used for M1a sensitivity & external validation).",
        ))
    return pd.DataFrame(rows)


def build_excluded_manual() -> pd.DataFrame:
    m = _meta("36137526")
    return pd.DataFrame([
        {
            "study_id": "RISS_2023_36137526",
            **m,
            "procedure": "PreserFlo",
            "sample_size_total": 61,
            "exclusion_reason": (
                "Confounded MMC dose x placement (0.4 mg/mL posterior vs 0.2 mg/mL wide near-limbus in non-randomized adaptive feasibility study; "
                "24.6% combined phaco) AND accepted-manuscript PDF contains blank placeholders for Figures 3-5 (no intermediate longitudinal data)."
            ),
            "replacement_study": "BECKERS_2022_34329772 (clean standalone POAG within-study PreserFlo 0.2 vs 0.4 mg/mL MMC contrast)",
            "source_evidence_anchor": "RISS_2023_36137526.pdf | Methods & Figs 3-5 placeholders | p.6-8,14-19",
        }
    ])


def build_arm_endpoints(master_df: pd.DataFrame) -> pd.DataFrame:
    """Build unified arm-level external validation endpoints covering all master arms + Tan 2024 + Berkache 2026 + Panarelli 2026."""
    ep_rows: List[Dict[str, Any]] = []

    # 24m success overrides for master arms where 24m is reported
    m24_map = {
        "INN005_PreserFlo_MMC02_Sponge": (None, 50.6),
        "INN005_Trab_MMC02_Sponge": (None, 64.4),
        "BECKERS_PreserFlo_MMC02_Sponge": (None, 78.1),
        "BECKERS_PreserFlo_MMC04_Sponge": (None, 74.4),
        "GUBSER_Trab_MMC02_Sponge": (66.3, 82.7),
        "GUBSER_PreserFlo_MMC02_Sponge": (51.8, 72.3),
    }

    for (sid, aid), grp in master_df.groupby(["study_id", "arm_id"], sort=True):
        f = grp.sort_values("time_day").iloc[0]
        cs24, qs24 = m24_map.get(aid, (None, None))
        ep_rows.append({
            "cohort_role": "primary_training_master",
            "study_id": sid,
            "arm_id": aid,
            "pmid": str(f["pmid"]),
            "doi": str(f["doi"]),
            "procedure": str(f["procedure"]),
            "sample_size_baseline": int(f["sample_size_baseline"]),
            "mmc_conc_mg_ml": f["mmc_conc_mg_ml"],
            "mmc_route": str(f["mmc_route"]),
            "early_hypotony_rate_pct": f["early_hypotony_rate_pct"],
            "hypotony_definition": str(f["hypotony_definition"]) if pd.notna(f["hypotony_definition"]) else "",
            "needling_rate_pct": f["needling_rate_pct"],
            "complete_success_12m_pct": f["complete_success_12m_pct"],
            "qualified_success_12m_pct": f["qualified_success_12m_pct"],
            "complete_success_24m_pct": cs24 if cs24 is not None else "",
            "qualified_success_24m_pct": qs24 if qs24 is not None else "",
            "success_definition": str(f["success_definition"]) if pd.notna(f["success_definition"]) else "",
            "source_evidence_anchor": str(f["source_evidence_anchor"]),
        })

    # Add Tan 2024 (2 arms)
    m_tan = _meta("39004222")
    ep_rows.extend([
        {
            "cohort_role": "extended_no_mmc_external",
            "study_id": "TAN_2024_39004222",
            "arm_id": "TAN_XEN45_Registry_NR",
            "pmid": m_tan["pmid"], "doi": m_tan["doi"],
            "procedure": "XEN45", "sample_size_baseline": 308,
            "mmc_conc_mg_ml": "", "mmc_route": "NR",
            "early_hypotony_rate_pct": "", "hypotony_definition": "Symptomatic hypotony lower in Xen vs Trab",
            "needling_rate_pct": 27.8,
            "complete_success_12m_pct": "", "qualified_success_12m_pct": 64.0,
            "complete_success_24m_pct": "", "qualified_success_24m_pct": 57.0,
            "success_definition": ">=20% IOP reduction (Table 2; 51% at 36m)",
            "source_evidence_anchor": "TAN_2024_39004222.pdf | Table 2 & Table 3 | p.4",
        },
        {
            "cohort_role": "extended_no_mmc_external",
            "study_id": "TAN_2024_39004222",
            "arm_id": "TAN_Trab_Registry_NR",
            "pmid": m_tan["pmid"], "doi": m_tan["doi"],
            "procedure": "Trab", "sample_size_baseline": 393,
            "mmc_conc_mg_ml": "", "mmc_route": "NR",
            "early_hypotony_rate_pct": "", "hypotony_definition": "Symptomatic hypotony higher in Trab vs Xen",
            "needling_rate_pct": 19.8,
            "complete_success_12m_pct": "", "qualified_success_12m_pct": 79.0,
            "complete_success_24m_pct": "", "qualified_success_24m_pct": 77.0,
            "success_definition": ">=20% IOP reduction (Table 2; 70% at 36m)",
            "source_evidence_anchor": "TAN_2024_39004222.pdf | Table 2 & Table 3 | p.4",
        },
    ])

    # Add Berkache 2026 (3 arms: PreserFlo n=43, XEN45 n=63, Trab n=36, 0.4 mg/mL MMC)
    m_brk = _meta("42521085")
    ep_rows.extend([
        {
            "cohort_role": "external_endpoints_only",
            "study_id": "BERKACHE_2026_42521085",
            "arm_id": "BERKACHE_PreserFlo_MMC04",
            "pmid": m_brk["pmid"], "doi": m_brk["doi"],
            "procedure": "PreserFlo", "sample_size_baseline": 43,
            "mmc_conc_mg_ml": 0.4, "mmc_route": "Sponge",
            "early_hypotony_rate_pct": 20.9, "hypotony_definition": "Choroidal detachment early (Table 2); 41.9% prior GFS",
            "needling_rate_pct": 2.3,
            "complete_success_12m_pct": "", "qualified_success_12m_pct": "",
            "complete_success_24m_pct": 72.1, "qualified_success_24m_pct": 83.7,
            "success_definition": "24m IOP 6-17 mmHg without/with meds, no reop/clinical hypotony (Abstract & Fig 1)",
            "source_evidence_anchor": "BERKACHE_2026_42521085.pdf | Abstract, Table 1-3 | p.1,4,10-11",
        },
        {
            "cohort_role": "external_endpoints_only",
            "study_id": "BERKACHE_2026_42521085",
            "arm_id": "BERKACHE_XEN45_MMC04",
            "pmid": m_brk["pmid"], "doi": m_brk["doi"],
            "procedure": "XEN45", "sample_size_baseline": 63,
            "mmc_conc_mg_ml": 0.4, "mmc_route": "Injection",
            "early_hypotony_rate_pct": 12.7, "hypotony_definition": "Choroidal detachment early (Table 2)",
            "needling_rate_pct": 30.2,
            "complete_success_12m_pct": "", "qualified_success_12m_pct": "",
            "complete_success_24m_pct": 38.1, "qualified_success_24m_pct": 55.6,
            "success_definition": "24m IOP 6-17 mmHg without/with meds, no reop/clinical hypotony (Abstract & Fig 1)",
            "source_evidence_anchor": "BERKACHE_2026_42521085.pdf | Abstract, Table 1-3 | p.1,4,10-11",
        },
        {
            "cohort_role": "external_endpoints_only",
            "study_id": "BERKACHE_2026_42521085",
            "arm_id": "BERKACHE_Trab_MMC04",
            "pmid": m_brk["pmid"], "doi": m_brk["doi"],
            "procedure": "Trab", "sample_size_baseline": 36,
            "mmc_conc_mg_ml": 0.4, "mmc_route": "Sponge",
            "early_hypotony_rate_pct": 8.3, "hypotony_definition": "Choroidal detachment early (Table 2)",
            "needling_rate_pct": 30.6,
            "complete_success_12m_pct": "", "qualified_success_12m_pct": "",
            "complete_success_24m_pct": 50.0, "qualified_success_24m_pct": 66.7,
            "success_definition": "24m IOP 6-17 mmHg without/with meds, no reop/clinical hypotony (Abstract & Fig 1)",
            "source_evidence_anchor": "BERKACHE_2026_42521085.pdf | Abstract, Table 1-3 | p.1,4,10-11",
        },
    ])

    # Add Panarelli 2026 (5-year extension endpoints)
    m_p26 = _meta("40912402")
    ep_rows.extend([
        {
            "cohort_role": "external_longterm_m60",
            "study_id": "PANARELLI_2026_40912402",
            "arm_id": "INN005_EXT_PreserFlo_M60",
            "pmid": m_p26["pmid"], "doi": m_p26["doi"],
            "procedure": "PreserFlo", "sample_size_baseline": 217,
            "mmc_conc_mg_ml": 0.2, "mmc_route": "Sponge",
            "early_hypotony_rate_pct": 3.0, "hypotony_definition": "Extension-phase IOP < 6 mmHg at any time (Table 3)",
            "needling_rate_pct": 1.0,
            "complete_success_12m_pct": "", "qualified_success_12m_pct": "",
            "complete_success_24m_pct": "", "qualified_success_24m_pct": "",
            "success_definition": "60m complete 24% (48/198), cumulative 35% (70/198) (>=20% IOP reduction without med increase, Table 5)",
            "source_evidence_anchor": "PANARELLI_2026_40912402.pdf | Table 3 & Table 5 | p.4,7",
        },
        {
            "cohort_role": "external_longterm_m60",
            "study_id": "PANARELLI_2026_40912402",
            "arm_id": "INN005_EXT_Trab_M60",
            "pmid": m_p26["pmid"], "doi": m_p26["doi"],
            "procedure": "Trab", "sample_size_baseline": 62,
            "mmc_conc_mg_ml": 0.2, "mmc_route": "Sponge",
            "early_hypotony_rate_pct": 13.0, "hypotony_definition": "Extension-phase IOP < 6 mmHg at any time (Table 3)",
            "needling_rate_pct": 0.0,
            "complete_success_12m_pct": "", "qualified_success_12m_pct": "",
            "complete_success_24m_pct": "", "qualified_success_24m_pct": "",
            "success_definition": "60m complete 38% (22/58), cumulative 53% (31/58) (>=20% IOP reduction without med increase, Table 5)",
            "source_evidence_anchor": "PANARELLI_2026_40912402.pdf | Table 3 & Table 5 | p.4,7",
        },
    ])

    return pd.DataFrame(ep_rows)


def main() -> None:
    df_primary = build_primary_manual_arms()
    out_manual = Path("data/manual_uploads/top10_primary_arms.csv")
    df_primary.to_csv(out_manual, index=False)
    print(f"Wrote {len(df_primary)} rows ({df_primary['arm_id'].nunique()} arms) -> {out_manual}")

    df_m60 = build_external_longterm_m60()
    df_m60.to_csv("data/real/external_validation_longterm_m60.csv", index=False)
    print(f"Wrote {len(df_m60)} rows -> data/real/external_validation_longterm_m60.csv")

    df_tan = build_tan_2024_extended()
    df_tan.to_csv("data/real/rct_longitudinal_extended_no_mmc.csv", index=False)
    print(f"Wrote {len(df_tan)} rows -> data/real/rct_longitudinal_extended_no_mmc.csv")

    df_excl = build_excluded_manual()
    df_excl.to_csv("data/real/excluded_manual_studies.csv", index=False)
    print(f"Wrote {len(df_excl)} rows -> data/real/excluded_manual_studies.csv")


if __name__ == "__main__":
    main()
