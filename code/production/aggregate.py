from pathlib import Path
import json,csv
import numpy as np,pandas as pd
O=Path(__file__).resolve().parents[1];R=O/'Reports';res=O/'results';diag=[];attempts=[];models=[];contrasts=[];points=[];folds=[];strata=[];status=[]
for branch in ['M2','M3_NO_MMC']:
 K=9 if branch=='M2' else 8
 for boundary in ['S0','S1']:
  D=res/branch/boundary
  for p in sorted(D.glob('*_attempt*.json')):
   if p.name.startswith('._'):continue
   d=json.loads(p.read_text());d['file']=str(p);attempts.append(d)
  for key in ['transient','static','ablation']:
   accepted=[]
   for p in sorted(D.glob(key+'_*.json')):
    if p.name.startswith('._') or any(x in p.stem for x in ['_attempt','_prediction','_training','FAILURE']):continue
    d=json.loads(p.read_text())
    if 'converged' in d:accepted.append(d);diag.append(d)
   fullpath=D/(key+'_FULL.json');pp=list(D.glob(key+'_*_prediction.json'));pp=[p for p in pp if not p.name.startswith('._')]
   status.append(dict(branch=branch,boundary=boundary,model=key,full_accepted=bool(fullpath.exists() and json.loads(fullpath.read_text()).get('converged')),LOSO_fits_accepted=sum(d.get('converged',False) and d['held']!='FULL' for d in accepted),LOSO_predictions_completed=len(pp),LOSO_expected=K,LOO='NOT_RUN_BY_CONTRACT',M1='NOT_QUALIFIED_SOURCE_COMPARABILITY'))
   if len(pp)!=K:continue
   preds=[json.loads(p.read_text()) for p in pp];rs=[{**r,'branch':branch,'boundary':boundary,'model':key} for p in preds for r in p['rows']];points.extend(rs)
   for p in preds:folds.append(dict(branch=branch,boundary=boundary,model=key,study=p['study'],joint_lpd=p['joint_lpd'],n=len(p['rows'])))
   df=pd.DataFrame(rs);err=df.predicted-df.observed
   tr=json.loads((D/(key+'_FULL_training.json')).read_text())
   models.append(dict(branch=branch,boundary=boundary,model=key,n_studies=K,n_observations=len(df),study_joint_ELPD=sum(p['joint_lpd'] for p in preds),LOSO_RMSE=float(np.sqrt(np.mean(err**2))),LOSO_MAE=float(np.mean(abs(err))),LOSO_coverage90=float(df.covered.mean()),training_RMSE=tr['all']['rmse'],training_early_RMSE=tr['early_le30']['rmse'],training_late_RMSE=tr['late_ge180']['rmse']))
   groups=[('all',df),('early_le30',df[df.day<=30]),('late_ge180',df[df.day>=180])]+[('procedure_'+pr,g) for pr,g in df.groupby('procedure')]+[('study_'+sid,g) for sid,g in df.groupby('study')]
   for name,g in groups:
    er=g.predicted-g.observed;strata.append(dict(branch=branch,boundary=boundary,model=key,stratum=name,n=len(g),RMSE=float(np.sqrt(np.mean(er**2))),MAE=float(np.mean(abs(er))),coverage90=float(g.covered.mean())))
for branch in ['M2','M3_NO_MMC']:
 for boundary in ['S0','S1']:
  z=pd.DataFrame([r for r in folds if r['branch']==branch and r['boundary']==boundary]);K=9 if branch=='M2' else 8
  if z.empty:continue
  pivot=z.pivot(index='study',columns='model',values='joint_lpd')
  if len(pivot)!=K or not all(x in pivot for x in ['transient','static','ablation']):continue
  for ref in ['static','ablation']:
   diff=pivot.transient-pivot[ref];pos=diff.clip(lower=0);total=float(diff.sum());
   contrasts.append(dict(branch=branch,boundary=boundary,comparison='transient_minus_'+ref,delta_ELPD=total,SE=float(np.sqrt(K*np.var(diff,ddof=1))),n_studies=K,n_studies_positive=int((diff>0).sum()),largest_positive_study=diff.idxmax(),largest_positive_contribution=float(diff.max()),largest_share_of_positive=float(pos.max()/pos.sum()) if pos.sum()>0 else None,largest_share_of_total=float(diff.max()/total) if total!=0 else None,omit_one_score_min=float((total-diff).min()),omit_one_score_max=float((total-diff).max()),note='omit-one totals remove scoring contribution; not retraining'))
   pivot['delta_transient_minus_'+ref]=diff
  pivot.reset_index().assign(branch=branch,boundary=boundary).to_csv(R/f'STUDY_JOINT_CONTRIBUTIONS_{branch}_{boundary}.csv',index=False)
status += [dict(branch='H0',boundary='HISTORICAL',model='ALL',full_accepted='HISTORICAL_ONLY',LOSO_fits_accepted=0,LOSO_predictions_completed=0,LOSO_expected=0,LOO='HISTORICAL_NOT_CURRENT',M1='NOT_APPLICABLE'),dict(branch='M1',boundary='NOT_RUN',model='ALL',full_accepted=False,LOSO_fits_accepted=0,LOSO_predictions_completed=0,LOSO_expected=0,LOO='NOT_RUN',M1='NOT_QUALIFIED_SOURCE_COMPARABILITY')]
for name,records in [('MMC_CORRECTED_MODEL_DIAGNOSTICS.csv',diag),('MCMC_ALL_ATTEMPTS.csv',attempts),('MMC_MODEL_COMPARISON.csv',models),('MMC_PAIRED_ELPD_COMPARISONS.csv',contrasts),('MMC_CORRECTED_LOSO_RESULTS.csv',points),('LOSO_STUDY_JOINT_SCORES.csv',folds),('LOSO_TIME_PROCEDURE_STUDY_METRICS.csv',strata),('MODEL_BRANCH_COMPUTATION_STATUS.csv',status)]:pd.DataFrame(records).to_csv(R/name,index=False)
print('Accepted',len(diag),'attempts',len(attempts),'comparisons',len(contrasts))

import sys,platform,importlib.metadata as metadata
versions={}
for package in ['numpy','pandas','scipy','arviz','jax','jaxlib','numpyro','xarray','h5netcdf','h5py']:
 try:versions[package]=metadata.version(package)
 except metadata.PackageNotFoundError:versions[package]='NOT_INSTALLED'
(res/'ENVIRONMENT.json').write_text(json.dumps({'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'machine':platform.machine(),'packages':versions,'production_JAX_x64':True,'production_host_devices':4,'execution':'serial fixed-boundary resident processes after initial fresh workers; four parallel chains per fit'},indent=2))

clinical=pd.read_csv(O/'data/H0_frozen_master.csv');counts=[]
for branch in ['M2','M3_NO_MMC']:
 df=clinical if branch=='M2' else clinical[clinical.study_id!='SHEYBANI_2023_36972738']
 counts.append(dict(branch=branch,studies=df.study_id.nunique(),arms=df.arm_id.nunique(),baseline_eyes=int(df.groupby('arm_id').sample_size_baseline.first().sum()),baseline_anchors=int((df.time_day==0).sum()),postoperative_observations=int((df.time_day>0).sum())))
pd.DataFrame(counts).to_csv(R/'COHORT_COUNTS.csv',index=False)

# Historical comparator only: read archived H0study-joint LOSO, never H0correctedLOO.
historical=[]
H0=O.parent/'BMMB_Discussion_Mechanistic_Revision_R2'/'results'
for b in ['S0','S1']:
 saved={k:json.loads((H0/b/('loso_'+k+'.json')).read_text()) for k in ['transient','static','ablation']}
 for ref in ['static','ablation']:
  aa={x['study']:x['joint_lpd'] for x in saved['transient']['folds']};bb={x['study']:x['joint_lpd'] for x in saved[ref]['folds']};ids=sorted(aa);assert ids==sorted(bb) and len(ids)==9
  dd=np.array([aa[sid]-bb[sid] for sid in ids]);historical.append(dict(branch='H0_ARCHIVED_UNSUPPORTED_MMC_CODING',boundary=b,comparison='transient_minus_'+ref,delta_ELPD=float(dd.sum()),SE=float(np.sqrt(len(dd)*np.var(dd,ddof=1))),n_studies=9,transient_RMSE=saved['transient']['rmse'],reference_RMSE=saved[ref]['rmse'],source=str(H0/b),interpretation='Archived historical scores; not new inference or a validated exposure mapping; no observationLOO mixed into new evidence'))
pd.DataFrame(historical).to_csv(R/'H0_ARCHIVED_LOSO_COMPARISONS.csv',index=False)
