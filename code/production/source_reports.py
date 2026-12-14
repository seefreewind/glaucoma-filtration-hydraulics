from pathlib import Path
O=Path(__file__).resolve().parents[1];R=O/'Reports'
docs={
'GPS_OFFICIAL_SOURCE_RECOVERY.md':'''# GPS official source recovery

Official registry API was successfully downloaded on11December2026: https://clinicaltrials.gov/api/v2/studies/NCT03654885 . Raw201016-byteJSON retained in work/GPS_OFFICIAL.json. This is an official source, independently recovered rather than copied from mirror candidates. The human-facing results page returned a browser/reCAPTCHA challenge, not usable results; the API supplies the actual resultsSection. Official results first submitted10May2022, QC-qualified27June2022, posted21July2022; last update posted21July2022. Study enrollment158 is not the139-eye surgical analysis denominator.

The documentSection identifies Study Protocol21March2019 (Prot_000.pdf,1119901bytes) and SAP13May2021 (SAP_001.pdf,1591659bytes). Both downloaded successfully from official CDN: https://cdn.clinicaltrials.gov/large-docs/85/NCT03654885/Prot_000.pdf and https://cdn.clinicaltrials.gov/large-docs/85/NCT03654885/SAP_001.pdf . Source PDFs are retained, not generated manuscript outputs.

MinerU was attempted first on short smoke ranges and then full files, through the installed managed tool. Parse IDs871–875 failed with Operation not permitted or remained queued at60seconds; repeated absolute-path attempts did not fix it. Local pdftotext fallback therefore used, saved as protocol_fallback.txt and sap_fallback.txt. Relevant operative/endpoint paragraphs are readable despite some unrelated embedded-font glyph corruption. No claim of successful MinerU parsing. Protocol8.4.1.2 describes local standard-of-care trabeculectomy; perioperative antifibrotic therapy follows physician training/practice. Protocol efficacy variables and SAP list compound, route, dose/concentration and timing; SAP notes presentation only if collected in CRF. Neither retrieved document provides a fixed0.1mL rule or participant concentration×route table.

Actual1-based JSON outcome numbers:22use,23timing,24route,25volume,26concentration,27absolute-dose field. They are one higher than the route/volume/concentration/dose numbering in the request; extraction uses actual titles, never assumed indices. GPS_MMC_REGISTRY_EXTRACTION.csv contains26category×arm rows with definitions, population, denominator, raw percentage and integer reconstruction. All26rows have a unique integer compatible with rounding to0.1percentage point. No investigator-level or participant-level record was fabricated.
''',
'GPS_DENOMINATOR_AND_UNIT_AUDIT.md':'''# GPS denominator and units

All recovered intraoperative outcomes22–27 explicitly use the surgical Safety Population:95XEN45 and44trabeculectomy. Units are percentage of participants. These are the139eyes in the original2023trial;2025POAG subgroup88/42 is not used as a replacement or extra cohort.

| Field | XEN45 n/95 | Trab n/44 |
|---|---:|---:|
| MMC use |94|43|
| Injection |94|37|
| Other route |0|6|
|0.1mL |48|15|
|0.2mL |45|25|
|Other volume |1|1|
|0.2mg/mL |33|16|
|0.4mg/mL |61|25|
|Other concentration |0|0|
|Absolute-dose category40 |93|41|
|Other absolute-dose category |1|0|

Integer counts are reconstructed from published percentages with unique rounding-compatible counts, not independently released raw counts. XEN has94known concentrations,1noMMC. Trab has41known concentrations,43MMCusers:2users lack a classified concentration, plus1noMMC. Route categories total exactly the MMCuser counts. Trabvolume categories likewise classify41; the same two individuals cannot be assumed missing from both variables. Other volume is a known category without its numeric value, distinct from missing volume.

Registry outcome27 is titled absolute dose, yet its description says microgram per milliliter(µg/mL) and calls Other other concentrations. This is an internal label/unit inconsistency, retained verbatim in raw source and CSV. Paper intraoperative paragraph explicitly reports40µg total dose (XEN93;20µg1;Trab injection37), and distinguishes6sponge recipients. Registry41Trab category40 does not identify the additional4subjects or their route/concentration. Do not silently repair the registry unit or assign dose to each sponge user.

Dimensional rule D[µg]=1000C[mg/mL]V[mL].40µg could correspond to0.4mg/mL×0.1mL or0.2mg/mL×0.2mL, among others. Marginal counts do not recover the full joint map. No uniform40µg→0.4mg/mL conversion is permitted. Sponge bath concentration cannot be equated to retained tissue dose or injected final concentration.
''',
'GPS_CONCENTRATION_ROUTE_MAPPING.md':'''# GPS concentration and route mapping

Uniform0.40mg/mL is contradicted by the official0.2/0.4categories. Known-concentration conditional means: XEN(33×0.2+61×0.4)/94=0.3297872340mg/mL;Trab(16×0.2+25×0.4)/41=0.3219512195mg/mL. These are recoverable aggregate solution-concentration proxies among classified recipients, not full-arm or patient-level effective exposures.

Paper and registry agree on94XENinjections/95, and37Trabinjections+6other/44. Registry defines Other as every non-injection route; the paper, separately, identifies those6as sponges. Injection shares94/95and37/44use full-arm denominators; conditional on MMCusers shares are94/94and37/43. These definitions cannot be interchanged silently. No-MMC participants are not missing-concentration users and are never jointly zero-imputed.

Only separate marginal distributions were recovered in official public results and relevant protocol/SAP text; no concentration×route×volume or subject table was found. This is a bounded public-source finding, not a claim such data never existed. No independence coupling or pseudo-participants are generated. With unknownvolume/routejointmaps, lower/higher marginal concentrations cannot identify biologically comparable absorbed dose. Substituting mean covariates into nonlinear pressure predictions differs from integrating over the true joint exposure distribution.

Chosen remedy M2 removes both MMC terms from the conditional hydraulic model. Sources retain no-MMC and missing labels separately; missing values are not used as numericzero. M1 not qualified under a defensible common exposure definition; M3 also removes both terms. These choices were frozen before fitting, see contract.
''',
'MMC_CONCENTRATION_COMPARABILITY_AUDIT.md':'''# Concentration comparability across17arms

ALL_17_ARMS_MMC_PROVENANCE.csv freezes all9studies/17arms with source location, actual value/unit, dose,volume,preparation/final/sponge fields,contact time,proportions,range,historical value and rationale. UNKNOWN remains explicit. Source solution concentration is not tissue exposure. Protocol compliance proportions cannot be recovered merely because a surgery paragraph describes standard technique.

Gubser0.2sponge2min;PapazoglouXEN0.2in0.1mL(20µg),PF0.3–0.4sponge2min;Katakami0.04%w/v=0.4mg/mL topical3min;AlHabash0.5sponge5min;INN0050.2sponge2min;Beckers0.2/0.4subgroups with site-dependent2–3min;Maheshwari0.02%=0.2solution by injection0.1mLor2minsponge. These descriptions support recorded solution labels, not interchangeable effective dose.

Papazoglou0.35 is a pure range midpoint: no subgroup counts or actual cohort mean recovered. Pharmacy changed preparations; do not describe equal numbers or patient-tailored dosing. GhanbarniaTable1 counts give unrounded0.249/0.264mg/mL, historically rounded0.25/0.26. These weighted solution summaries pool injection and sponge routes. GPS known-recipient averages are additionally conditional on classification and exclude no-MMC and missing-concentration users. Thus a common calibrated dose-effect definition cannot be defended by changing only two cells.

No core IOP discrepancy was identified by this targeted MMC audit. It does not repeat the full underlying longitudinal extraction audit. M2/M3_NO_MMC retain all other frozen inputs; no causal MMC coefficient remains.
''',
'MMC_ROUTE_COMPARABILITY_AUDIT.md':'''# MMC route comparability

Source evidence for uniform routes is strongest for Gubser, Papazoglou,AlHabash,INN005,Beckers andMaheshwari operative protocols. Katakami retrieved operative paragraphs explicitly give topical application/irrigation; they do not explicitly name a sponge carrier, so that specificity is qualified. Route descriptions alone do not establish tissue dose, exposure area or retention.

GPS Trab37injection/6sponge/1none disproves uniform Injection. XEN94injection/1none is also not universal exposure. Ghanbarnia closed-conjunctiva procedure uses sub-Tenon injection; open-conjunctiva procedure usesMerocel sponges2min. Table1open counts23/100XEN45and24/100XEN63 imply mixed operative routes under these descriptions, contradicting frozen uniform Injection. These are surgical-protocol-derived route counts, not a published cross-tabulation with concentration. No arbitrary independence map is imposed.

Concentration differences covary with study,procedure,calendar period,center,application time and route. Nested random effects do not prove causal separation. An aggregate injection proportion would be a different ecological covariate from the original binary label; it would not make pooled injection/sponge concentrations biologically equivalent. Source truth and scientific interpretation therefore select the MMC-independent model before fitting.
'''}
for name,text in docs.items():(R/name).write_text(text)
