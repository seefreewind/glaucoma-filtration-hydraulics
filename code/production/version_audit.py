from pathlib import Path
import json,csv,hashlib
O=Path(__file__).resolve().parents[1];R=O/'Reports';old=list(csv.DictReader(open(O/'data/H0_frozen_master.csv')));changes=[]
for aid in dict.fromkeys(r['arm_id'] for r in old):
 rows=[r for r in old if r['arm_id']==aid];r=rows[0]
 for field in ['mmc_conc_mg_ml','mmc_route']:
  changes.append(dict(study=r['study_id'],arm=aid,field=field,historical_value=r[field],M2_model_value='NOT_IN_MODEL',M3_model_value='EXCLUDED_STUDY' if r['study_id']=='SHEYBANI_2023_36972738' else 'NOT_IN_MODEL',rows_affected=len(rows),reason='Both coefficients structurally removed; original source labels retained in provenance; no zero imputation'))
for name in ['study_id','arm_id','procedure','sample_size_baseline','time_day','iop_mean','iop_sd','n_at_timepoint','baseline_iop_mean','baseline_meds_at_iop_measurement','meds_mean']:
 changes.append(dict(study='ALL',arm='ALL',field=name,historical_value='FROZEN',M2_model_value='UNCHANGED',M3_model_value='UNCHANGED_EXCEPT_GPS_REMOVAL',rows_affected=0,reason='No numerical extraction or likelihood revision'))
with (R/'DATA_VERSION_DIFF.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(changes[0]));w.writeheader();w.writerows(changes)
h=json.loads((O/'Manifests/SHA256_MANIFEST.json').read_text());imp=[]
for path,sha in h.items():
 if not any(x in path for x in ['BMMB_Discussion_Mechanistic_Revision_R2','BMMB_Public_Release','BMMB_Figure_Table_Optimization_R3','BMMB_R4_2_Finalization_Exploratory_Design','BMMB_Final_Proof_and_Submission_Check','BMMB_Submission_Package_Closure']):continue
 if '/.git/' in path:continue
 category=None
 if any(x in path.lower() for x in ['.nc','.csv','.json','.docx','.png','.svg','.tiff','.pdf','metrics','figure','results','supplementary','manuscript']):category='DEPENDENT_RESULT_OR_PRESENTATION_REQUIRES_VERSIONED_REASSESSMENT'
 if any(x in path for x in ['/code/','/src/','/scripts/','/data/real/']):category='INPUT_OR_CODE_PRESERVE_H0_ADD_M2_VERSION'
 if 'Zenodo_Archived' in path or 'GitHub_Remote_Snapshot' in path:category='IMMUTABLE_PUBLIC_ARCHIVE_RETAIN_DO_NOT_REPLACE'
 if category:imp.append(dict(historical_path=path,historical_sha256=sha,impact_class=category,action='Retain historical bytes; supersede interpretation only in separately authorized new version',current_round='READ_ONLY',scope_note='Conservative dependency inventory; not a claim every value changes'))
with (R/'PUBLIC_VERSION_IMPACT_MANIFEST.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(imp[0]));w.writeheader();w.writerows(imp)
(R/'PUBLIC_RELEASE_CORRECTION_NOTICE_DRAFT.md').write_text('''# Draft public correction notice — NOT PUBLISHED

Affected version: GitHub release tag `1` (Zenodo metadata version `1.0.0`), release commit ea335fed2d896ac7b3859ebf39f03fe43ba40e0e; Zenodo version DOI https://doi.org/10.5281/zenodo.25050523 (concept25050522). Preserve both historical records and their exact files. The subsequent README commit is a distinct state.

A source-provenance audit identified inappropriate uniform MMC covariates in the aggregate calibration dataset. In the GPS trial,40µgtotal dose does not establish0.40mg/mL; official registry results show mixed0.2/0.4mg/mL concentrations and mixed trabeculectomy routes. Papazoglou PreserFlo0.35mg/mL is a range midpoint, not an observed group mean. Ghanbarnia weighted solution-concentration proxies pool operative routes; uniform Injection is unsupported. An additional marginal-overlap check shows that the registered concentration,volume anddose fields cannot all describe corresponding final injection quantities under D=C×V; stock/final/dilution or field-definition ambiguity remains unresolved. These issues affect covariate interpretation and potentially fitted coefficients, predictions and derived simulations; they are not corrected by reproducing the archived computations.

The candidate remediation uses a hydraulic model with both concentration and route coefficients removed; all other priors, hierarchical structure, IOP inputs and hydraulic equations are retained. A separate GPS-excluded analysis is labeled explicitly. This changes the conditional model; it is not a silent two-cell patch. The frozen analysis contract, full diagnostics, new study-level refitting/predictions and posterior mechanics must accompany any scientific replacement. The final executive/decision reports in this candidate determine whether replacement conclusions are qualified.

Old observation-level LOO,MMCcoefficients,posterior geometry numbers andV2b/D21risk magnitudes must not be presented as results of the new model. Historical simulations remain reproducible archives; current main evidence excludes their individual-risk magnitudes. No individual clinical efficacy/safety validation is implied.

Proposed version policy: after author authorization and a qualified final scientific decision, publish a distinct corrected release and new Zenodo version, with a new version DOI linked through the existing concept record. Markv1.0.0 as superseded for current inference in the new documentation, without deleting or retroactively overwriting its original assets. Preserve original data, transparent field differences, source evidence and failed attempts. This round performs no public write and assigns no fabricated new DOI or release tag.
''')
(R/'EXPLORATORY_DESIGN_DISPOSITION.md').write_text('''# Exploratory design disposition — Option B

Selected prospectively in the frozen contract. HistoricalV2a/V2b/staged-release,D21and3–9mmHgthreshold results remain untouched in their reproducibility archives. None is recomputed or relabeled as an updatedM2/M3result. V2b mixture weights depend on MMC and its heterogeneity engine was not jointly calibrated to the new mean model. Prior mean drift and weak SD calibration therefore remain unresolved for individual risk.

Remove quantitative old D21benefit,absolute hypotony risk,composite success and high-pressure burden magnitudes from current main evidence/Abstract. Preserve their historical unfavorable results too; removal from current inference is not selective deletion. Keep a transparent historical supplemental/archive explanation if useful, explicitly stating the model version and nonvalidation.

Current conditional design interpretation can use only the analytic network: increasing effective surgical resistance raises pressure for positive net flow, trading lower low-pressure exposure against higher high-pressure exposure; releasing an idealized restriction restores the assumed open network. These are fixed-model,matched-condition implications. They do not establish an optimal date, clinical benefit or individual event probability. No variance refit,gridscan,1024designs or optimal-date search was launched.
''')
print('Impact inventory',len(imp),'entries')
