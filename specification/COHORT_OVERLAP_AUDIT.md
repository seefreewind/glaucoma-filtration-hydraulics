# Cohort and visit denominator audit

Known overlaps are explicitly handled. Baker2021 and Panarelli2024 are NCT01881425 and represented by one study/two arms; Panarelli2026 Month60 stays outside calibration as same-parent conditional temporal extrapolation. The GPS full ITT cohort (Sheybani2023) supersedes Ahmed2025 POAG subgroup; it is not counted twice. Riss2023 was excluded for confounded dose/placement and absent usable intermediate figures. Berkache’s171-eye archive label conflicts with source142 eyes/124 patients and is excluded from effective validation; Billen has unresolved overlap and insufficient accessible covariates; Tan registry pertains to a historical static model. None supplies a current transient independent-population validation claim.

117 study–arm–day keys are unique. The17 analysis-cohort anchor counts sum to1,648; there is no detected duplicate row or known repeated parent cohort in this sum. This does not prove participant-level non-overlap between all independent publications. Maheshwari includes bilateral eyes:73/75 eyes in66/71 analysed subjects, rather than144 independent study participants. The model works with aggregate eye-level summaries; it does not reconstruct bilateral dependence.

Postoperative denominator classifications (100 rows):

- reported visit/analysis count: 52
- baseline group count reused: 8
- source-reported ITT/analysis count: 16
- matched group count used for EMM: 8
- analysed cohort eye count reused: 16

Gubser uses group n because no visit n is tabulated; Katakami n102 is the matched group for EMM/CI and not verified observed visit n; Maheshwari repeats analysed cohort eye counts because no visit denominator is provided in the extracted Table3. The corresponding weights are approximations. For SE/CI conversion followed by SD/sqrt(n), the chosen n algebraically cancels for the mean-model SE (up to rounding); n still influences the heterogeneity SD working likelihood. No unrecorded n was invented or substituted during closure.

INN-005 Figure4 explicitly reports multiple-imputation ITT analysis and prints391 for PF Year2, following318 at Month18. The same391 is present in the pre-existing MinerU Markdown and source extraction code; it is retained as printed and labelled source-reported analysis n, not certified complete-case follow-up. Source-study imputation can affect interpretation of CI-derived dispersion. No important new numerical transcription discrepancy has been established that justifies changing the locked fits. Approximate denominators and EMM/median inputs are substantive reporting limitations and are added to Methods/Discussion.
