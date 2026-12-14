from pathlib import Path
import shutil,json,hashlib
O=Path(__file__).resolve().parents[1];C=O/'Release_Candidate';C.mkdir(exist_ok=True);T=C/'revisions'/O.name;T.mkdir(parents=True,exist_ok=True)
# An unpublished overlay; historical repository remains entirely read-only.
for folder in ['code','data','Reports','Manifests','results','work']:(T/folder).mkdir(exist_ok=True)
for p in (O/'code').glob('*.py'):
 if not p.name.startswith('._'):shutil.copyfile(p,T/'code'/p.name)
for p in (O/'Manifests').glob('*.json'):
 if not p.name.startswith('._'):shutil.copyfile(p,T/'Manifests'/p.name)
for p in (O/'Reports').iterdir():
 if p.name.startswith('._') or p.suffix not in ['.csv','.md']:continue
 shutil.copyfile(p,T/'Reports'/p.name)
shutil.copyfile(O/'work/GPS_OFFICIAL.json',T/'work/GPS_OFFICIAL.json')
for name in ['H0_frozen_master.csv','M2_no_MMC_candidate.csv','M3_NO_MMC_candidate.csv']:shutil.copyfile(O/'data'/name,T/'data'/name)
for name in ['ENVIRONMENT.json','FINAL_QA_CHECKS.json','MECHANICS_DERIVATIVE_VERIFICATION.json','QUEUE_COMPLETED.json','POSTERIOR_SERIALIZATION_VALIDATED.json','POSTPROCESSING_COMPLETED.json','REFINED_INTEGRATION_COMPLETED.json']:
 if (O/'results'/name).exists():shutil.copyfile(O/'results'/name,T/'results'/name)
if (O/'results/ENVIRONMENT.json').exists():
 env=json.loads((O/'results/ENVIRONMENT.json').read_text());(C/'requirements-inference-MMC.txt').write_text('\n'.join(k+'=='+v for k,v in env['packages'].items() if v!='NOT_INSTALLED')+'\n')
(C/'README.md').write_text('''# Unpublished MMC remediation candidate overlay

This is a reviewable local candidate overlay, not a release or submission-ready manuscript. It has not undergone a clean public-repository integration/reproduction test; a later authorized release must complete that step and preserve archive-version distinctions. Read revisions/BMMB_MMC_Covariate_Provenance_and_Robustness/Reports/FINAL_SCIENTIFIC_DECISION.md first. Preserve GitHub tag1 / Zenodoversion1.0.0 and original files unchanged. This overlay must be integrated into a distinctly versioned future repository only after author authorization; it assigns no DOI. It is not a standalone fork with all inherited dependencies.

This overlay preserves the project-relative revisions/task layout; merge it into a separately versioned copy of the original repository, without overwriting history. Code references the inherited src and Python inference environment. The recorded8606-file integrity check concerns the private historical workspace, not files claimed to be all present in the public package. The full queue requires those recorded integrity artifacts; individual fit_worker commands can reproduce a specified branch/boundary/model/fold from the supplied frozen data and inherited src. From the original project root, the active queue command is `.venv/bin/python -B revisions/BMMB_MMC_Covariate_Provenance_and_Robustness/code/run_resident_queue.py`; postprocessing runs aggregate.py, validate_outputs.py, mechanics.py, predictive_mc_qa.py and report_results.py in that order. The original run_queue.py is preserved as execution history. The resident queue uses extended_worker.py to apply the separately disclosed diagnostic-only sampling extension; original frozen fit_worker.py is byte-identical. Example single-fit reproduction from project root: `.venv/bin/python -B revisions/BMMB_MMC_Covariate_Provenance_and_Robustness/code/extended_worker.py --branch M2 --boundary S0 --key transient --held FULL`. Absolute paths in historical integrity manifests identify this private audit environment; a future public integration must replace audit orchestration with an explicitly documented portable entry point, without rewriting those historical attestations. The queue requires the frozen analysis contract and8606-file initial integrity check. Existing accepted runs resume. Models are expensive and not automatically rerun by opening this package. Full accepted and failed posterior arrays/logs remain under the task results directory rather than duplicated here.

H0_frozen_master.csv preserves the historical input. M2_no_MMC_candidate.csv illustrates omission of both MMCmodel fields while leaving all other input fields intact; it does not claim source concentrations are universally unknown. Other dose/duration/source-note fields are retained legacy metadata, explicitly flagged as unmodeled; the reported source categories and their limitations are authoritative in the provenance CSV, not a uniform olddose cell. The worker reads H0frozen inputs for the unchanged baseline/IOP/medication data and explicitly removes the irrelevant MMCdesign terms. All17source labels/categories/unknowns are in the task Reports/ALL_17_ARMS_MMC_PROVENANCE.csv. M3_NO_MMC excludesGPSand also omits both effects. Old individual-risk simulations are archival, not candidate results.

Original codeMIT; author-created aggregate compilations/reportsCCBY4.0to the extent of authors'rights, as previously authorized. The official GPS registry JSON snapshot is included as attributed source evidence and retains its source terms; it is not claimed as author-created data. Third-party papers and sourcePDFs are excluded and are not relicensed. No public mutation was performed.
''')
h={str(p.relative_to(C)):hashlib.sha256(p.read_bytes()).hexdigest() for p in C.rglob('*') if p.is_file() and not p.name.startswith('._') and p.name!='CANDIDATE_SHA256.json'}
(C/'CANDIDATE_SHA256.json').write_text(json.dumps(h,indent=2));print('Candidate overlay',len(h),'files')
