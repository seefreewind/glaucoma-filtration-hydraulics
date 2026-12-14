# Final source reconciliation — 2026-12-14

This addendum changes reporting and appends provenance fields, not clinical model inputs or scientific results.

Ghanbarnia 2026 (10.1016/j.ogla.2026.01.016), Surgical Technique and baseline approach counts: closed conjunctiva uses sub-Tenon injection; open conjunctiva uses Merocel sponges. XEN45 23/100 open implies injection77/sponge23; XEN63 24/100 open implies injection76/sponge24. SOURCE_DERIVED_ROUTE_MARGINAL: these are protocol-derived arm margins, not independently observed patient-level records. No concentration-by-route joint distribution was recovered. Original provenance fields and all historical encodings are retained. Weighted concentration proxies remain .249 and .264 mg/mL (display .25/.26), not full tissue exposures.

GPS 2023 (10.1016/j.ajo.2023.03.026), Results, Intraoperative Use of Adjunctive Antifibrotic Therapy (PDF page10): 94/95 XEN injections and1/95 no MMC; trabeculectomy37/44 injections,6/44 MMC-soaked sponges,1/44 no MMC. Registry result outcome index23 names categories Injection and Other; Other explicitly includes all non-injection routes. The original article resolves the six as sponges. Registry safety denominators95/44 match; article percentages86.0%/14.0% use43 MMC recipients. The later POAG subgroup is not substituted. The original article is sufficient for this statement; a separately hosted supplement was not independently recovered during this round.

Maheshwari (10.1038/s41433-023-02816-1): abstract137 randomized; Results144 randomized/137 analyzed; Table2 gives66/71 patients,73/75 eyes,7/4 bilateral, despite one-eye eligibility prose. Keep148 analyzed eyes; do not infer patient covariance. The source used subject-ID random effects; aggregate M2/M3 does not inherit them.

Beckers (10.1016/j.ogla.2021.07.008), Patients, Statistical Methods, Study Patients, Post Hoc Analyses, Fig1 and Table1:107 enrolled;101 attended procedure visit (ITT);81 PP patients with one study eye each. Fig1 notes two did not receive MicroShunt, so101 must not be described as101 confirmed implantations. PP concentration groups32/.2,43/.4,6/.28 mg/mL. Only75 study eyes from the first two longitudinal groups enter M2/M3. A separate hosted original supplement was not newly retrieved; the original full paper contains the controlling eligibility and patient-disposition evidence.

Unknown MMC exposure remains unknown; neither M2 nor M3 samples concentration or route regression coefficients. No MCMC, scoring, bridge integration, posterior propagation or design simulation was run for this addendum.
