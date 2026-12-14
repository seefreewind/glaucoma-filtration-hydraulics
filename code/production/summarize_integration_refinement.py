from pathlib import Path
import json
import pandas as pd
O=Path(__file__).resolve().parents[1];R=O/'Reports'
a=pd.read_csv(R/'REFINED_MAHESHWARI_INTEGRATION.csv');c=pd.read_csv(R/'REFINED_INTEGRATION_COMPARISONS.csv');e=a[a.integration_draws_per_posterior==512];z=c[c.integration_draws_per_posterior==512]
s=z.groupby(['branch','boundary','comparison']).delta_ELPD.agg(['min','max','mean','std']).reset_index();s.to_csv(R/'REFINED_INTEGRATION_COMPARISON_SUMMARY.csv',index=False)
f=e.groupby(['branch','boundary','model']).agg(lpd_min=('joint_lpd','min'),lpd_max=('joint_lpd','max'),min_expanded_weight_ESS=('expanded_likelihood_weight_ESS','min'),min_posterior_weight_ESS=('posterior_weight_ESS','min'),max_posterior_weight_share=('maximum_posterior_weight_share','max')).reset_index();f['seed_lpd_range']=f.lpd_max-f.lpd_min;f.to_csv(R/'REFINED_INTEGRATION_FOLD_SUMMARY.csv',index=False)
text='''# Bounded numerical integration outcome

No additional model fitting: all114 formal fits and159 retained MCMC attempts remain unchanged. The three original QA seeds identified Maheshwari as the only study with within-model seed log-score range>1. The frozen addendum rescored all12affected study/model/branch/boundary folds at128 and512new random-effect draws per existing posterior draw, with three independent seed streams. Original scores and QA results remain unchanged. This is a targeted numerical sensitivity, not a new selected primary analysis.

## Paired totals after only the flagged fold is rescored

'''+s.to_markdown(index=False,floatfmt='.5f')+'''

These ranges cover three512-replicate seeds, keeping all other study scores at their original values. They are not confidence intervals or new study-level validation. Both checkpoints and every repeat are in REFINED_INTEGRATION_COMPARISONS.csv; no favorable endpoint is chosen.

## Residual concentration by affected fold

'''+f.to_markdown(index=False,floatfmt='.5f')+'''

Expanded weight ESS treats new-random-effect contributions as integration weights; it is not a count of independent posterior samples. Posterior-weight ESS instead combines the512conditional likelihood contributions at each original posterior draw. Severe concentration in the latter cannot be removed by adding new random effects to the same posterior draws. It is distinct from component-level MCMC ESS, and no original MCMC threshold is relaxed or retrospectively redefined.

All displayed paired-total directions remain positive. Mean prediction error, updated mechanical ratios and source-driven removal of unsupported MMC terms remain informative. The transient Maheshwari score still relies on very few posterior draws after this bounded refinement, and some seed variation persists. Thus a precise formal study-joint ELPD advantage has unresolved numerical qualification. This is a score-precision concern, not evidence that the main conclusion reversed, and not a new clinical-source conflict. No universal superiority, calibrated early intervals or individual-risk validity is established.

The next narrowly bounded scientific remediation should assess chain-wise integrated score stability and rare likelihood-contributing posterior regions for the four transient Maheshwari leave-study-out posteriors, with matched-reference checks. Increase effective posterior exploration or use a validated marginal-likelihood integration strategy without changing priors, source inputs or scientific branches. Set an explicit numerical precision criterion before further computation, retain original and all replacement/sensitivity results, and re-evaluate paired totals. This round stops at its disclosed512-replicate cap; it does not open a design scan or an additional scientific model search.
'''
(R/'INTEGRATION_REFINEMENT_OUTCOME.md').write_text(text)
for name in ['MMC_ROBUSTNESS_REPORT.md','PREDICTIVE_INTEGRATION_QA.md']:
 p=R/name;s0=p.read_text().split('\n## Bounded integration refinement result\n')[0];p.write_text(s0+'\n## Bounded integration refinement result\n\n'+text+'\n')
print(s.to_string(index=False));print(f.to_string(index=False))
