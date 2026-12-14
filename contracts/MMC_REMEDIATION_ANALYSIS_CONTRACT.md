# Frozen MMC remediation analysis contract

Frozen 11 December 2026, before any new model fit or posterior inspection. Sources, not predictive scores, determine the route. See MMC_SOURCE_FREEZE.json and CONTRACT_FREEZE.json.

## Scientific qualification and branches

H0: retain all historical nine-study/17-arm/1648-eye/100-postoperative inputs and formal R2 posteriors, untouched. GPS0.4mg/mL and uniform Injection are historical unsupported simplifications. Historical Papazoglou0.35 is a range midpoint; Ghanbarnia concentrations are rounded count-weighted solution proxies and its routes are mixed.

M1: NOT QUALIFIED for formal uniform-exposure inference or primary calibration. Official GPS marginals recover known-concentration conditional proxies0.329787/0.321951, but do not recover full-arm exposure, missing concentration or concentration×route allocation. Papazoglou PF has unweighted0.3–0.4 range; Ghanbarnia includes injection and sponge solutions with no joint table. A common biologically interpretable exposure definition cannot be restored. No fabricated patient records, independence assumption, missing=zero, or arbitrary midpoint replacement. M1 coefficients will not be estimated in this bounded round. The recoverable proxies remain in provenance, not silently promoted to measurements.

M2 PRIMARY: all nine studies,17arms,1648baseline eyes,17baseline anchors,100postoperative observations. Remove BOTH gamma_r_mmc and eta_r_inj sample sites and terms. Retain every other parameter, prior, nested study/arm/rate random effect, procedure offset, baseline inversion, medications, likelihood, device resistance, peri-stent bypass and flap relaxation. No replacement free parameters. This is a changed conditional prediction model, not merely a two-cell data correction. Model intercept becomes an MMC-independent reference rather than exposure0.2/sponge.

M3_NO_MMC SECONDARY: exclude both GPS arms, and remove the same MMC terms because the remaining15arms fail uniform concentration/route comparability. Expected8studies/15arms/1509eyes/15anchors/90observations verified by actual data before fitting. This is an explicit GPS-excluded hydraulic analysis; do not mislabel it as an audited MMC-preserving branch. Refit all its training folds; no reuse of historical H0 posterior or score deletion.

No new IOP extraction or likelihood change. Stop for investigation if a core IOP provenance conflict appears. Current targeted review identifies MMC problems, not such a core IOP conflict.

## Fixed computation scope

For M2 and M3_NO_MMC, six full-data fits each: transient/static/equal-resistance ablation × S0/S1. Full fits qualify computation and describe training errors; they do not establish predictive robustness. For M2 complete54LOSO fits; for M3_NO_MMC complete48LOSO fits. Total planned114accepted fits (12full+102LOSO), plus any retained failed attempts. No observation-level LOO/reloo in this round; current manuscript must retire H0 corrected LOO from current-model evidence. No other scientific branch, tuning search, alternative prior, or geometry fit.

Start with four parallel chains,2000warmup and2000retained draws/chain, target_accept0.97,max_depth12. LOSO may use1500warmup with2000draws, matching historical settings. If any gate fails, increase draws4000then6000, warmup≥draws/2 and target_accept0.99then0.995; preserve all attempts. If still fails, report incomplete qualification; no threshold relaxation. Shared priors copied exactly from R2. Seeds deterministic and retained. Diagnose every sampled and derived parameter component except observation-level predicted mu_iop: unrounded rank-normalized Rhat≤1.01,bulk/tailESS≥400,finite summaries,4chains,0divergences,all-chainBFMI≥0.3,0steps≥4095. No result from failed fits is formal inference.

Each held study gets one shared new-study random effect and new-arm resistance/rate effects shared across its visits. Marginalize these jointly with posterior draws. Predictive score is log-mean-exp of the summed held-study log likelihood; it is not sum of marginal observation scores. Preserve reported/imputed postoperative medication conditioning; no claim of information-free preoperative forecasting. S1 uses zero native outflow below9mmHg, otherwise sameS0network. No historical prediction reuse.

Primary comparisons transient minus static and transient minus ablation by paired study-joint ELPD, SE=sqrt(K×sample variance of study differences). Also pooled observationRMSE,MAE,90%predictive coverage, each study, procedure, early≤30days and late≥180days. Report largest positive contribution/share, omit-one scoring totals explicitly as score diagnostics only. Positive total scores alone with largeSE/concentration are qualified evidence, not universal superiority. Report direction reversals honestly; no posterior-dependent branch selection.

## Mechanical and exploratory reporting

For every accepted full-data fit summarize applicable shared parameters; M2/M3 have no gamma or eta. Compare accepted transient S0/S1 against historical H0. Repropagate device-only XEN45/XEN63 effective resistance ratio and Lambda on days1–730, central90%intervals; tabulate day1/day42. Whole-eye log-radius elasticity follows the same analytic network and must propagate current bleb and bypass draws under clearly fixed reference baseline/medication/procedure settings. Analytic identities are unchanged; numerical posterior results must be new. No causal MMC dose inference, physiological identification or individual validation.

Exploratory disposition OPTION B fixed prospectively: preserve old V2/V2b/D21/risk simulations as historical archives; remove their quantitative risk/benefit magnitudes from current main scientific results. Retain only conditional analytic design interpretation. No heterogeneity recalibration, D21effect refresh, optimal-date search or1024grid. This keeps remediation bounded and prevents old variance/MMC assumptions contaminating new mean-model results.

## Version and integrity policy

Every new output stays in this task directory. Historical files read-only; verify recorded8606hashes at start and end. Save copied inputs, provenance, code hashes, accepted and failed posteriors, diagnostics, predictions and correction draft. No external repository/release/Zenodo mutation, no new manuscript, no ethics/consent/AI edits. Final single decision chosen from the five statuses in the user request based on qualified source and predictive/mechanical evidence, not on historical reproducibility alone.
