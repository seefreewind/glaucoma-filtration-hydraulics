from pathlib import Path
import sys,hashlib,json
import pandas as pd,numpy as np,arviz as az
O=Path(__file__).resolve().parents[1];P=O.parent/'BMMB_MMC_Covariate_Provenance_and_Robustness';sys.path[:0]=[str(O.parents[1]),str(P/'code')]
from src.prepare_gate2b_inputs import prepare_gate2b_data
import held_predictions as hp
u=pd.read_csv(O/'Reports/FIVE_REMAINING_SCORE_UNITS.csv');inner=pd.read_csv(O/'Reports/INNER_INTEGRATION_DIAGNOSTICS.csv');qa=pd.read_csv(P/'Reports/PREDICTIVE_MC_QA_STUDY_SCORES.csv');rows=[]
for r in u.itertuples():
 full=prepare_gate2b_data(master_csv=P/'data/H0_frozen_master.csv',exclude_studies=['SHEYBANI_2023_36972738'] if r.branch=='M3_NO_MMC' else [],write_audit=False);hp.BOUNDARY=r.boundary
 it=az.from_netcdf(r.existing_endpoint_posterior);seed=730000+int(hashlib.sha256((r.branch+r.boundary+r.model+r.study).encode()).hexdigest()[:7],16)%1000000+991
 _,v=hp.held_study_predictions(r.model,it,full,r.study,seed);assert abs(v-r.original_score)<1e-8
 for rep in range(3):
  h=qa[(qa.branch==r.branch)&(qa.boundary==r.boundary)&(qa.model==r.model)&(qa.study==r.study)&(qa['repeat']==rep)].iloc[0];actual=float(inner[(inner.unit_id==r.unit_id)&(inner['repeat']==rep)&(inner.vectors==1)].log_score.iloc[0]);assert abs(actual-h.joint_lpd)<1e-8
  rows.append(dict(unit_id=r.unit_id,repeat=rep,original_production_seed=seed,original_recomputed=v,original_saved=r.original_score,original_error=abs(v-r.original_score),QA_recomputed=actual,QA_saved=h.joint_lpd,QA_error=abs(actual-h.joint_lpd)))
 it.close()
pd.DataFrame(rows).to_csv(O/'Reports/ORIGINAL_AND_THREE_SEED_REPRODUCTION.csv',index=False)
for p in (O/'results').glob('U*_rep*.npz'):
 if p.name.startswith('._'):continue
 with np.load(p) as a:
  assert all(np.isfinite(a[k]).all() for k in a.files)
print('Original formal score and all15 historical single-vector QA scores reproduced; all saved likelihood arrays finite')
