from pathlib import Path
import json
import pandas as pd,numpy as np
O=Path(__file__).resolve().parents[1];R=O/'Reports'
q=json.loads((O/'results/QUEUE_COMPLETED.json').read_text());d=pd.read_csv(R/'MMC_CORRECTED_MODEL_DIAGNOSTICS.csv');m=pd.read_csv(R/'MMC_MODEL_COMPARISON.csv');c=pd.read_csv(R/'MMC_PAIRED_ELPD_COMPARISONS.csv');p=pd.read_csv(R/'HYDRAULIC_PARAMETER_COMPARISON.csv');g=pd.read_csv(R/'POSTERIOR_MECHANISTIC_ROBUSTNESS.csv');att=pd.read_csv(R/'MCMC_ALL_ATTEMPTS.csv')
assert q['jobs']==114 and q['accepted']==114 and q['failed']==0
assert len(d)==114 and d.converged.all() and len(m)==12 and len(c)==8
assert ((d.chains==4)&(d.max_rhat<=1.01)&(d.min_bulk>=400)&(d.min_tail>=400)&(d.min_bfmi>=.3)&(d.divergences==0)&(d.depth_hits==0)).all()
# Reporting only: final scientific decision supplied explicitly after inspection, never selected by this script.
ratios=g[(g.row_type=='effective_device_ratio_XEN45_XEN63') & g.day.isin([1,42])][['branch','boundary','day','median','lo90','hi90']]
sel=c[['branch','boundary','comparison','delta_ELPD','SE','n_studies_positive','largest_share_of_positive','omit_one_score_min']]
columns=['branch','boundary','model','LOSO_RMSE','LOSO_MAE','LOSO_coverage90','training_RMSE']
(R/'MMC_ROBUSTNESS_REPORT.md').write_text('''# MMC robustness evidence

Primary M2 and secondary M3_NO_MMC were selected before fitting because recovered solution concentrations and routes lack a defensible common exposure definition. M1 is not a formally estimated branch. Both coefficients were structurally removed, with all other matched R2priors and hierarchical/hydraulic/likelihood settings retained. This is a conditional-model change, not recovery of individual MMCexposure.

## Completed fits and diagnostic qualification

'''+f'{len(d)}accepted fits ({len(d[d.held=="FULL"])}full-data, {len(d[d.held!="FULL"])}LOSO); {len(att)}total retained attempts, {int((~att.converged).sum())}failed attempts. Every accepted fit passes four-chain component-level gates. See NUMERICAL_EXECUTION_ADDENDUM.md: after a diagnostic failure at the frozen 6000-draw limit, a disclosed diagnostic-only extension allowed 8000/12000 draws, preserving the original contract, worker, priors and gates. Worst acceptedRhat={d.max_rhat.max():.9f};minimum bulkESS={d.min_bulk.min():.3f};tailESS={d.min_tail.min():.3f};minimumBFMI={d.min_bfmi.min():.6f};zero divergences/depth hits. No failed fit supplies formal inference.\n\n'+'''## Paired held-study evidence

'''+sel.to_markdown(index=False,floatfmt='.4f')+'\n\n'+m[columns].to_markdown(index=False,floatfmt='.4f')+'''

SE is calculated from paired study-joint log predictive density differences, not observation-level independence. See MMC_CORRECTED_LOSO_RESULTS.csv for all1140prediction rows and LOSO_STUDY_JOINT_SCORES.csv for102study scores. Study/time/procedure errors and coverage are reported separately. Contribution shares and omit-one-score totals diagnose concentration; they are not eight-study retraining. M3_NO_MMC comprises actualGPS-excluded training and its48LOSO refits.

Predictive means marginalize shared new-study and arm effects across each held study's visits. The model conditions on baseline and reported/imputed postoperative medication. It is not an information-free preoperative forecast, patient-level risk validation, or independent confirmation of tissue-flow mechanisms. Study-level joint scores can be concentrated; a positive summed score is not superiority in every study. No observation-level LOO was recalculated, so H0correctedLOO cannot accompany these posteriors as current-model evidence.

## Historical comparator and interpretation

H0 is preserved as the originalMMC-dependent analysis. Its code/data are reproducible but its uniformGPS0.4mg/mLand binary routes are unsupported. M2/M3data do not erase biologicalMMCeffects: omitted exposure variation may remain confounded with procedure,center,study and arm effects. No causal dose effect is estimated. Mechanical quantities are repropagated from each fulljoint posterior; old1.72/3.55values cannot be assumed unchanged. OptionB retires historical individual-risk magnitudes from current principal evidence.
''')
(R/'GEOMETRIC_SENSITIVITY_UPDATE_REPORT.md').write_text('''# Updated posterior mechanical and geometric evidence

Analytic identities remain Reff=R/(1+RG),Lambda=RG,R∝d⁻⁴,anddlnReff/dlnd=−4/(1+Lambda) when bypass conductance,length andviscosity are fixed. If bypass geometry also changes with diameter, this derivative is not universal. Identities do not validate a fitted bypass or biological sealing mechanism.

Recomputed XEN45/XEN63effective-device resistance ratios (median; equal-tail90%joint-posterior intervals):

'''+ratios.to_markdown(index=False,floatfmt='.5f')+'''

POSTERIOR_MECHANISTIC_ROBUSTNESS.csv gives daily1–730time evolution for the ratio,device-specificLambda,Reff,device logarithmic diameter elasticity,reference bleb resistance,pressure,whole-eye derivative and normalized pressure elasticity forH0/M2/M3_NO_MMCunderS0/S1. HYDRAULIC_PARAMETER_COMPARISON.csv gives all applicable full-data shared parameter summaries. Removed gamma/eta are absent inM2/M3,never reported as fittedzero coefficients.

Whole-eye scenarios use fixedbaseline25mmHg,RTM8mmHg·min/µL,netflow2µL/min,p_sub2mmHg,population procedure offsets and no new study/arm random effects. H0includes its historicalMMC0.4and route coefficients; new branches have no exposure conditioning. Differences in referencebleb/pressure therefore compare explicit different model scenarios, not matched biologicalMMCexposure. Device-only ratios/Lambda do not depend on bleb choice. XEN63 is represented by one calibration cohort; its common-bypass geometric ratio is a model-derived posterior quantity, not independent multi-study validation or direct measurement of peri-stent flow.

ForS0,dP/dlnd=[(25−2)8/(8+Reff+Rbleb)²]Reff[−4/(1+Lambda)]. ForS1below9mmHg,dP/dlnd=2Reff[−4/(1+Lambda)];above9theS0expression applies. Pressure is continuous and derivative may kink at9. The dimensionless whole-eye pressure elasticity is (dP/dln d)/P and is separately tabulated as reference_log_pressure_diameter_elasticity; the unnormalized derivative has units mmHg. Thus greaterbleb resistance attenuates theS0pressure response but has no local effect on theS1low-pressure derivative until theboundary changes. The independent finite-difference witness is inMECHANICS_DERIVATIVE_VERIFICATION.json. These areconditional hydraulic scenarios,not patient-level outcome distributions.

The numerical day1/day42ratios must be replaced by the table above in any authorized rewrite. Their original values are retained solely asH0history. Posterior differences are described as model sensitivity; no individual mechanistic or causal clinical validation is inferred.
''')
mc=pd.read_csv(R/'PREDICTIVE_MC_QA_COMPARISONS.csv');weights=pd.read_csv(R/'PREDICTIVE_MC_QA_STUDY_SCORES.csv')
mcsummary=mc.groupby(['branch','boundary','comparison']).delta_ELPD.agg(['min','max','mean','std']).reset_index().merge(c[['branch','boundary','comparison','delta_ELPD','SE']],on=['branch','boundary','comparison'])
mcsummary.to_csv(R/'PREDICTIVE_MC_QA_SUMMARY.csv',index=False)
(R/'PREDICTIVE_INTEGRATION_QA.md').write_text('# Held-study integration numerical QA\n\nThree additional random-effect integration seeds were run after the frozen original scores, using the same qualified posterior and matched seeds across models. No new fit or scientific branch. Original scores are retained, not selected or replaced by a favorable seed.\n\n'+mcsummary.to_markdown(index=False,floatfmt='.4f')+'\n\nMinimum normalized likelihood-weight ESS across all repeats/folds='+str(weights.importance_weight_ESS.min())+'; maximum weight share='+str(weights.maximum_weight_share.max())+'. These weight diagnostics describe numerical integration concentration, not MCMC parameter ESS. Repeats share posterior draws, so their variation measures integration randomness rather than all posterior simulation uncertainty. Sign reversals or large variations must qualify the scientific interpretation. Across-study SE and numerical MC variation are separate.\n')

old_loso=pd.read_csv(R/'H0_ARCHIVED_LOSO_COMPARISONS.csv')
with (R/'MMC_ROBUSTNESS_REPORT.md').open('a') as f:
 f.write('\n## Archived H0prediction comparator\n\n'+old_loso[['boundary','comparison','delta_ELPD','SE','transient_RMSE','reference_RMSE']].to_markdown(index=False,floatfmt='.4f')+'\n\nThese are untouched archived H0study-joint LOSO scores, explicitly labeled with the unsupported historical MMCcoding. They are not corrected-model scores and no historical observation-level LOO is mixed into current evidence. H0versusM2also changes the conditional model; differences are not a pure two-cell data-repair effect. M3has a different eight-study target, so absolute summed ELPDmust not be compared across unequal cohorts.\n')

# Pair each new parameter median to its same-boundary/model historical reference; interpretation depends on parameter definition.
h=p[p.branch=='H0'].rename(columns={k:'H0_'+k for k in ['median','lo90','hi90']}).drop(columns=['branch','unit'])
n=p[p.branch!='H0'].merge(h,on=['boundary','model','parameter'],how='left')
n['median_change']=n['median']-n['H0_median'];n['relative_median_change_pct']=100*n.median_change/n.H0_median.replace(0,np.nan)
n['interpretation']='Matched parameter labels; Delta_R reference conditioning changes when MMCterms removed; not causal'
n.to_csv(R/'PARAMETER_CHANGES_VS_H0.csv',index=False)
print(sel.to_string(index=False));print(ratios.to_string(index=False))

strata=pd.read_csv(R/'LOSO_TIME_PROCEDURE_STUDY_METRICS.csv')
with (R/'MMC_ROBUSTNESS_REPORT.md').open('a') as out:
 out.write('\n## Interval and subgroup limits\n\nThe nominal 90% predictive intervals cover only85/100 primary M2 observations under either boundary. Early coverage is23/33 (69.7%), while late coverage is48/52 (92.3%). GPS-excluded transient coverage is76/90 (84.4%) underS0 and75/90 (83.3%) underS1; early coverage is22/31 (71.0%) and21/31 (67.7%). Thus lower mean prediction error does not establish calibrated early prediction intervals or individual safety.\n\n')
 out.write(strata[(strata.branch=='M2') & (~strata.stratum.str.startswith('study_'))].to_markdown(index=False,floatfmt='.4f'))
 out.write('\n\nPrimary M2RMSE is lower than both references within the displayed early/late and procedure strata, with smaller improvement inPreserFlo than some other procedures. These pooled strata are descriptive, correlated and unevenly supported; XEN63has one cohort. Seven of nine study-joint differences favor transient in each primary comparison, with Gubser andMaheshwari exceptions. INN005supplies approximately51–52% of positive transient-versus-ablation contributions. Removing any single scoring contribution leaves positive totals, but is not a fresh reduced-cohort fit. Across-study SE remains substantial; no universal or causal device/mechanism superiority is established.\n')
