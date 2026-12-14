from pathlib import Path
import sys,json,inspect,gc,hashlib
import numpy as np,pandas as pd,arviz as az
from scipy.special import logsumexp
O=Path(__file__).resolve().parents[1];ROOT=O.parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(O/'code'))
from src.prepare_gate2b_inputs import prepare_gate2b_data
import held_predictions as hp
src=inspect.getsource(hp.held_study_predictions)
src=src.replace('return out,float(logsumexp(np.sum(lls,axis=0))-np.log(S))','return out,float(logsumexp(np.sum(lls,axis=0))-np.log(S)),np.sum(lls,axis=0)')
assert src!=inspect.getsource(hp.held_study_predictions)
namespace=dict(hp.__dict__);exec(src,namespace);fn=namespace['held_study_predictions'];rows=[]
for branch in ['M2','M3_NO_MMC']:
 full=prepare_gate2b_data(master_csv=O/'data/H0_frozen_master.csv',exclude_studies=['SHEYBANI_2023_36972738'] if branch=='M3_NO_MMC' else [],write_audit=False)
 for boundary in ['S0','S1']:
  namespace['BOUNDARY']=boundary
  for sid in full['study_ids']:
   for key in ['transient','static','ablation']:
    dest=O/'results'/branch/boundary/(key+'_'+sid+'.nc');idat=az.from_netcdf(dest)
    for rep in range(3):
     seed=810000+int(hashlib.sha256((branch+boundary+sid).encode()).hexdigest()[:7],16)%1000000+rep*100003
     pts,joint,ll=fn(key,idat,full,sid,seed);w=np.exp(ll-logsumexp(ll))
     rows.append(dict(branch=branch,boundary=boundary,study=sid,model=key,repeat=rep,seed=seed,draws=len(ll),joint_lpd=joint,importance_weight_ESS=float(1/np.sum(w*w)),maximum_weight_share=float(w.max())))
    idat.close();del idat;gc.collect()
    pd.DataFrame(rows).to_csv(O/'results/PREDICTIVE_MC_QA_PROGRESS.csv',index=False)
df=pd.DataFrame(rows);df.to_csv(O/'Reports/PREDICTIVE_MC_QA_STUDY_SCORES.csv',index=False);cmp=[]
for (branch,b,rep),z in df.groupby(['branch','boundary','repeat']):
 pv=z.pivot(index='study',columns='model',values='joint_lpd')
 for ref in ['static','ablation']:
  diff=pv.transient-pv[ref];cmp.append(dict(branch=branch,boundary=b,repeat=rep,comparison='transient_minus_'+ref,delta_ELPD=float(diff.sum()),SE=float(np.sqrt(len(diff)*np.var(diff,ddof=1)))))
pd.DataFrame(cmp).to_csv(O/'Reports/PREDICTIVE_MC_QA_COMPARISONS.csv',index=False)
print(pd.DataFrame(cmp).to_string(index=False))
