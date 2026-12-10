# Gate 2 Literature Data Extraction Protocol (`rct_longitudinal_schema.csv`)

## 1. Purpose & Scope
This protocol standardizes longitudinal clinical trial and cohort data extraction for the *Glaucoma Filtration Surgery & MIGS "Fluid Resistance–Fibrosis" Dynamics Model*. All real-world clinical data extracted in Gate 2 must adhere strictly to this schema, with zero fabrication, zero undocumented imputation, and full provenance traceability back to primary published tables or digitized figures.

## 2. Inclusion & Eligibility Criteria (Gate 2 Target Cohorts)
- **Procedures**:
  - `XEN45` (45 µm lumen, 6 mm length, ab interno or ab externo — record route in `notes`)
  - `XEN63` (63 µm lumen, 6 mm length)
  - `PreserFlo` (70 µm lumen, 8.5 mm length, MicroShunt)
  - `Trab` (Trabeculectomy with or without MMC)
- **Study Designs**:
  - `RCT` (Randomized Controlled Trial — primary modeling tier)
  - `Prospective` (Prospective comparative or single-arm cohort)
  - `Retrospective` (Retrospective cohort — sensitivity tier only)
- **Minimum Longitudinal Density**:
  - Baseline (`time_day = 0`) plus at least 3 postoperative time points spanning early ($\le 30$ days) and intermediate/late ($\ge 180$ days) follow-up.
  - Both mean IOP and dispersion (SD, SE, 95% CI, or IQR — converted per Section 4 and logged in `notes`) plus concurrent mean medication count (`meds_mean`) at baseline and follow-up.

## 3. Field Dictionary (Long-Format Table)
Each row represents **one study arm at one follow-up time point** (`study_id` + `arm_id` + `time_day` forms the unique primary key).

### A. Study & Arm Metadata
| Field | Type | Allowed Values / Format | Description |
|---|---|---|---|
| `study_id` | string | e.g., `AUTHOR_YEAR_TRIAL` | Unique study identifier (e.g., `BAKER_2021_PRESERFLO_RCT`). |
| `first_author` | string | Surname | First author surname as published. |
| `year` | integer | `YYYY` | Publication year. |
| `doi` | string | `10.xxxx/...` | Digital Object Identifier (mandatory for traceability). |
| `design` | enum | `RCT`, `Prospective`, `Retrospective` | Clinical study design classification. |
| `arm_id` | string | e.g., `ARM1_PF_02MMC` | Unique identifier for each treatment arm within a study. |
| `procedure` | enum | `XEN45`, `XEN63`, `PreserFlo`, `Trab` | Standardized surgical procedure label. |
| `sample_size_baseline` | integer | $> 0$ | Number of eyes enrolled/randomized at baseline in this arm. |

### B. Preoperative & Intraoperative Covariates
| Field | Type | Allowed Values / Format | Description |
|---|---|---|---|
| `baseline_washout` | enum | `Yes`, `No` | Whether preoperative IOP was measured after medication washout. |
| `baseline_iop_mean` | float | mmHg | Preoperative baseline mean IOP (repeated across rows of the same arm for join convenience). |
| `baseline_iop_sd` | float | mmHg | Preoperative baseline IOP standard deviation. |
| `baseline_meds_mean` | float | count $\ge 0$ | Preoperative mean number of topical/oral IOP-lowering medication classes (`0.0` if washed out). |
| `mmc_conc_mg_ml` | float | mg/mL ($\ge 0$) | Mitomycin C concentration in mg/mL (e.g., `0.2`, `0.4`; `0.0` if no MMC). |
| `mmc_dose_ug` | float | µg ($\ge 0$, or blank) | Total injected MMC dose in µg (primarily for subconjunctival injection, e.g., `20`, `40`); leave blank if sponge-applied and total dose unstated. |
| `mmc_route` | enum | `Sponge`, `Injection`, `None` | Intraoperative MMC delivery method. |
| `mmc_duration_min` | float | minutes ($\ge 0$, or blank) | Sponge exposure duration in minutes (e.g., `2.0`, `3.0`); `0` or blank for injection/`None`. |

### C. Longitudinal Follow-Up Measurements
| Field | Type | Allowed Values / Format | Description |
|---|---|---|---|
| `time_day` | float | days ($\ge 0$) | Follow-up time in days. Standard mapping: Baseline=`0`, Day 1=`1`, Week 1=`7`, Week 2=`14`, Month 1=`30`, Month 3=`90`, Month 6=`180`, Month 12=`365`, Month 18=`547.5`, Month 24=`730`, Month 36=`1095`. |
| `n_at_timepoint` | integer | $> 0$ | Number of eyes evaluated at this specific time point (used to compute $\text{SE} = \text{SD} / \sqrt{n}$). If not explicitly reported at an intermediate visit, record last-known $n$ and flag in `notes`. |
| `iop_mean` | float | mmHg | Mean IOP at `time_day`. |
| `iop_sd` | float | mmHg | Standard deviation of IOP at `time_day`. |
| `meds_mean` | float | count $\ge 0$ | Mean number of IOP-lowering medications at `time_day`. |
| `meds_sd` | float | count $\ge 0$ (or blank) | Standard deviation of medication count at `time_day`. |
| `data_source` | enum | `Table`, `Digitized_Plot` | Exact provenance: extracted directly from a published table/text (`Table`) or digitized from a vector/raster figure (`Digitized_Plot`). |

### D. Confounders & External Validation Endpoints
| Field | Type | Allowed Values / Format | Description |
|---|---|---|---|
| `needling_rate_pct` | float | 0–100 (or blank) | Cumulative percentage of eyes undergoing bleb needling (arm-level; record time horizon in `notes` if not 12 months). |
| `early_hypotony_rate_pct` | float | 0–100 (or blank) | Percentage of eyes experiencing early postoperative hypotony. |
| `hypotony_definition` | string | free text | Exact author definition (e.g., `IOP < 6 mmHg at any visit <= 30d`). |
| `complete_success_12m_pct` | float | 0–100 (or blank) | 12-month complete surgical success rate (%). |
| `qualified_success_12m_pct` | float | 0–100 (or blank) | 12-month qualified surgical success rate (%). |
| `success_definition` | string | free text | Exact success criteria (e.g., `IOP 6-21 mmHg and >=20% reduction without meds`). |
| `notes` | string | free text | Surgical nuances (e.g., ab interno vs ab externo XEN, combined phaco %, SE-to-SD conversion notes, digitization tool & error check). |

## 4. Dispersion Conversion & Digitization Quality Rules
1. **Standard Error (SE) to SD**: $\text{SD} = \text{SE} \times \sqrt{n}$. Always log `"Converted from SE"` in `notes`.
2. **95% Confidence Interval to SD**: $\text{SD} = \sqrt{n} \times \frac{\text{CI}_{\text{upper}} - \text{CI}_{\text{lower}}}{2 t_{0.975, n-1}}$ (or $3.92$ for $n \ge 60$). Log in `notes`.
3. **Median & IQR**: If only median and IQR are reported, flag in `notes` and do **not** silently mix with mean/SD without Wan et al. (2014) conversion + sensitivity flag.
4. **Plot Digitization (`Digitized_Plot`)**:
   - Use WebPlotDigitizer / automated axis-calibrated extraction at $\ge 300\text{ DPI}$.
   - Cross-check at least 2 anchor points against text-reported numbers (e.g., baseline and Month 12); digitization error must be $< 0.25\text{ mmHg}$.
5. **Dual-Pass Verification**: Every extracted arm must pass an automated schema & physical-sanity validator (`time_day >= 0`, `iop_mean > 0`, `iop_sd > 0`, `n_at_timepoint <= sample_size_baseline`, `mmc_conc_mg_ml >= 0`) before entering Gate 2 MCMC fitting.
