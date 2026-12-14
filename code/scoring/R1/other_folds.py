from pathlib import Path
import sys,json,time,inspect,hashlib,gc
import numpy as np,pandas as pd,arviz as az
from scipy.special import logsumexp
O=Path(__file__).resolve().parents[1];P=O.parent/'BMMB_MMC_Covariate_Provenance_and_Robustness';ROOT=O.parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(P/'code'))
from src.prepare_gate2b_inputs import prepare_gate2b_data
import held_predictions as hp
src=inspect.getsource(hp.held_study_predictions).replace('return out,float(logsumexp(np.sum(lls,axis=0))-np.log(S))','return np.sum(lls,axis=0)');ns=dict(hp.__dict__);exec(src,ns);rows=[]
original=pd.read_csv(P/'Reports/LOSO_STUDY_JOINT_SCORES.csv')
for branch in ['M2','M3_NO_MMC']:
 full=prepare_gate2b_data(master_csv=P/'data/H0_frozen_master.csv',exclude_studies=['SHEYBANI_2023_36972738'] if branch=='M3_NO_MMC' else [],write_audit=False)
 for bd in ['S0','S1']:
  ns['BOUNDARY']=bd
  for sid in full['study_ids']:
   if sid=='MAHESHWARI_2024_37968512':continue
   for key in ['transient','static','ablation']:
    idat=az.from_netcdf(P/'results'/branch/bd/(key+'_'+sid+'.nc'));D=idat.posterior.sizes['draw'];S=D*4
    for rep in range(3):
     base=810000+int(hashlib.sha256((branch+bd+sid).encode()).hexdigest()[:7],16)%1000000+rep*100003;acc=np.full(S,-np.inf)
     for j in range(32):acc=np.logaddexp(acc,ns['held_study_predictions'](key,idat,full,sid,base+j*1009))
     la=acc-np.log(32);w=np.exp(la-logsumexp(la));chain=[float(logsumexp(v)-np.log(D)) for v in la.reshape(4,D)];half=[float(logsumexp(v)-np.log(D//2)) for v in la.reshape(8,D//2)]
     rows.append(dict(branch=branch,boundary=bd,study=sid,model=key,repeat=rep,log_score=float(logsumexp(la)-np.log(S)),MCSE_blocks=max(np.std(chain,ddof=1)/2,np.std(half,ddof=1)/np.sqrt(8)),chain_range=float(np.ptp(chain)),posterior_weight_ESS=float(1/np.sum(w*w)),maximum_weight=float(w.max())))
    idat.close();gc.collect();pd.DataFrame(rows).to_csv(O/'Reports/OTHER_FOLD_32_VECTOR_DIAGNOSTICS.csv',index=False)
    print('CHECK',branch,bd,sid,key,flush=True)
summ=[]
for (b,bd,sid,k),g in pd.DataFrame(rows).groupby(['branch','boundary','study','model']):
 mc=float(np.sqrt(g.MCSE_blocks.max()**2+(g.log_score.std(ddof=1)/np.sqrt(3))**2));val=float(g.log_score.mean());old=float(original[(original.branch==b)&(original.boundary==bd)&(original.study==sid)&(original.model==k)].joint_lpd.iloc[0]);ran=float(np.ptp(g.log_score));qualified=bool(mc<=.25 and g.chain_range.max()<=1 and ran<=.5 and abs(old-val)<=max(.5,3*mc))
 summ.append(dict(branch=b,boundary=bd,study=sid,model=k,original_score=old,audit_score=val,MCSE=mc,seed_range=ran,chain_range_max=float(g.chain_range.max()),minimum_weight_ESS=float(g.posterior_weight_ESS.min()),maximum_weight=float(g.maximum_weight.max()),original_minus_audit=old-val,qualified=qualified))
pd.DataFrame(summ).to_csv(O/'Reports/OTHER_FOLD_NUMERICAL_QUALIFICATION.csv',index=False);(O/'results/OTHER_FOLD_CHECK_FINISHED.json').write_text(json.dumps({'cells':90,'qualified':sum(x['qualified'] for x in summ),'new_fits':0},indent=2))
