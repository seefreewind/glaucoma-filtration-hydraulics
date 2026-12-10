# Clinical dataset construction

The dataset was assembled by targeted construction of an aggregate clinical calibration dataset, not a systematic review. Saved API responses/search statistics establish PubMed E-utilities retrieval and partial Europe PMC retrieval. Four archived search blocks addressed PreserFlo/MicroShunt/InnFocus with trabeculectomy/MMC, XEN45 comparators, XEN63 longitudinal studies and trabeculectomy MMC dose/route. Exact original expressions are reproduced below. Search code capability is distinguished from successful responses: Europe PMC had TLS failures; Block B recorded599 hits, other blocks lack successful Europe PMC counts. PubMed fetched254 deduplicated PMIDs and retained96 candidate records. These are retrieval-stage bookkeeping, not a PRISMA flow or a complete exclusion ledger for the final nine studies.

The precise original search/extraction dates and a complete human screening log cannot be recovered from retained records. File modification dates are not used as search dates. The documented2026-12-09 mechanistic literature update is a separate activity and cannot substitute for the original calibration search date. Closure provenance reconstruction occurred2026-12-10. No dual-independent screening, formal risk-of-bias assessment, prospectively frozen inclusion criteria or systematic exhaustiveness is claimed.

The retrospective eligibility description is adult glaucoma series with XEN45/XEN63/PreserFlo or trabeculectomy, baseline pressure/medication, longitudinal postoperative pressure and usable uncertainty, MMC and sample-size information sufficient for the existing network. The earlier target protocol restricted retrospective studies to sensitivity and requested early/late density; the actual calibration pool broadened this (including Gubser whose first retained postoperative time is90 days). That protocol is not described as strictly applied prospective criteria. Mixed glaucoma, combined phaco, nonrandomized cohorts and approximate covariates are retained with source flags, not hidden exclusions.

The final9 studies,17 arms and1,648 analysed baseline eyes yield117 unique study–arm–day records:17 baseline anchors and100 postoperative likelihood observations. One cohort count is summed per arm; repeated visits are not new eyes. All recorded baseline tonometry was non-washout. Thirty postoperative medication counts were imputed by the original documented rule. Al Habash medians were retained as location approximations, with SD=IQR/1.3489795; the implementation did not apply a three-quantile mean estimator. Katakami used EMMs with CI-derived working dispersion; it is not raw individual SD. These approximations constrain distributional interpretation and study weighting.

Actual source values, DOI/design, all visit n, extraction locators and flags appear in the accompanying CSVs. Saved vector-coordinate records and43-row transcription backcheck are retained; no independent second human reviewer is claimed. The closure audit reconciles existing extraction records rather than newly re-extracting every original article. No new cohort was added.

## Archived search expressions

### Block_A_PreserFlo

PubMed: `("PreserFlo"[Title/Abstract] OR "MicroShunt"[Title/Abstract] OR "InnFocus"[Title/Abstract]) AND ("trabeculectomy"[Title/Abstract] OR "mitomycin"[Title/Abstract] OR "0.2 mg/mL"[Title/Abstract] OR "0.4 mg/mL"[Title/Abstract]) AND ("intraocular pressure"[Title/Abstract])`

Europe PMC planned query: `("PreserFlo" OR "MicroShunt" OR "InnFocus") AND ("trabeculectomy" OR "mitomycin" OR "0.2 mg/mL" OR "0.4 mg/mL") AND ("intraocular pressure")`

### Block_B_XEN45

PubMed: `("XEN 45"[Title/Abstract] OR "XEN45"[Title/Abstract] OR "XEN gel stent"[Title/Abstract]) AND ("trabeculectomy"[Title/Abstract] OR "PreserFlo"[Title/Abstract] OR "randomized"[Title/Abstract] OR "prospective"[Title/Abstract]) AND ("intraocular pressure"[Title/Abstract])`

Europe PMC planned query: `("XEN 45" OR "XEN45" OR "XEN gel stent") AND ("trabeculectomy" OR "PreserFlo" OR "randomized" OR "prospective") AND ("intraocular pressure")`

### Block_C_XEN63

PubMed: `("XEN 63"[Title/Abstract] OR "XEN63"[Title/Abstract]) AND ("intraocular pressure"[Title/Abstract]) AND ("12 months"[Title/Abstract] OR "24 months"[Title/Abstract] OR "1-year"[Title/Abstract] OR "2-year"[Title/Abstract] OR "12-month"[Title/Abstract])`

Europe PMC planned query: `("XEN 63" OR "XEN63") AND ("intraocular pressure") AND ("12 months" OR "24 months" OR "1-year" OR "2-year" OR "12-month")`

### Block_D_Trab_MMC

PubMed: `("trabeculectomy"[Title/Abstract]) AND ("mitomycin"[Title/Abstract]) AND (("0.2"[Title/Abstract] AND "0.4"[Title/Abstract]) OR ("sponge"[Title/Abstract] AND "injection"[Title/Abstract])) AND ("randomized"[Title/Abstract] OR "randomised"[Title/Abstract])`

Europe PMC planned query: `("trabeculectomy") AND ("mitomycin") AND (("0.2" AND "0.4") OR ("sponge" AND "injection")) AND ("randomized" OR "randomised")`
