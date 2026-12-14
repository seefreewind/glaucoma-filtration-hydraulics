# Glaucoma filtration hydraulics — M2/M3 v2.0.0

Research code, source-qualified aggregate clinical data and frozen results for *Time-dependent hydraulic resistance and geometric sensitivity in glaucoma filtration surgery*.

## Current analysis and historical version

This version supersedes the historical MMC exposure-regression analysis. M2 uses nine studies, 17 study-level analysis arms, 1,648 baseline eyes, 17 anchors and 100 postoperative aggregate observations. M3 separately excludes GPS: eight studies, 15 arms, 1,509 eyes, 15 anchors and 90 observations. Neither branch samples MMC concentration or administration-route regression coefficients. The release contains 114 accepted fit records, 159 original attempt records (45 failures), 102 final numerically qualified scores, eight comparisons and 36 intermediate-temperature fit records.

The unchanged historical metadata version1.0.0 is [GitHub tag1](https://github.com/seefreewind/glaucoma-filtration-hydraulics/tree/1), [Zenodo DOI10.5281/zenodo.25050523](https://doi.org/10.5281/zenodo.25050523). That version DOI does **not** identify this M2/M3 release. The [all-versions Zenodo record](https://doi.org/10.5281/zenodo.25050522) provides the archive version history. The version-specific DOI for this M2/M3 v2.0.0 release is [10.5281/zenodo.25184609](https://doi.org/10.5281/zenodo.25184609). Old tags and commits remain available; old exposure, individual-risk, Month-60 and design-scan outputs are not current M2/M3 findings.

## Lightweight verification and figure regeneration

Use Python3.11+ with numpy, pandas, scipy and matplotlib:

```bash
python -m pip install -r requirements-light.txt
python reproduce.py
```

Run from a writable extracted checkout. The entry point verifies CANDIDATE_SHA256.json (the filename is retained for compatibility), checks eight differences/study SEs/numerical totals from the saved102 scores, checks frozen pooled RMSE/MAE/coverage and1536 posterior components, and redraws four main/two supplementary figures into reproduced/. No model fitting, new LOSO scoring, bridge integration or scientific simulation is performed.

Tables/INDEX.json maps complete machine-readable TablesS1–S15 (S6 includes a separate qualification CSV). Tables/Table_S1_MMC_provenance.csv retains original provenance fields and appends explicitly named reconciliation fields. See source_reconciliation/SOURCE_RECONCILIATION.md for protocol-derived Ghanbarnia route margins, GPS six sponge cases, Maheshwari source discrepancies and Beckers patient/eye distinctions. No patient-level concentration-by-route joint distribution was invented. Model input tables omit disputed exposure columns; original extraction values are retained only for provenance.

## Scope and limits

The code/ and src/ implementations, contracts/, numerical_records/, historical_index/ and ENVIRONMENT_RECORDED.json preserve production methods, seeds/configurations, accepted/rejected attempts and numerical qualification. Automatic historical sampling entry points must not be run for lightweight verification. Their original execution paths can require adaptation for a new machine.

posterior_summaries/ contains lossless non-observation components from all12 full-data posterior fits, plus original NetCDF hashes; Tables/Table_S12_full_posteriors.csv contains1536 scalar/vector summaries. Raw full/held/failed/intermediate NetCDF chains are **not included**. Historical indexes locate original archive assets, rather than making those assets downloadable. This release supports frozen-result verification and figure regeneration; it does not claim that all raw chains are publicly archived or that the historical full MCMC pipeline was rerun on an independent machine.

Nominal90% interval coverage remains incomplete, especially early after surgery. Predictions condition on aggregate baseline and reported/imputed medication; individual-risk prediction and independent population validation have not been established.

## Files and licensing

- Original code: MIT, licenses/LICENSE-CODE-MIT.txt (also LICENSE).
- Author-created aggregate derived data/results/documentation: CC BY4.0, licenses/LICENSE-DATA-CC-BY-4.0.txt (also LICENSE-DATA), with source attribution and to the extent of the authors' rights.
- Third-party source records retain original rights; full third-party papers and manuscript files are not redistributed.
- CITATION.cff and .zenodo.json supply five-author version metadata. The record-level software license is MIT; aggregate-data/documentation licensing is separately stated.
- VERSION_CHANGELOG.md, PUBLIC_CORRECTION_NOTICE.md and PUBLIC_RELEASE_DIFF.csv document the relationship to the historical analysis and the sealed submission attachment.

Public repository: https://github.com/seefreewind/glaucoma-filtration-hydraulics
