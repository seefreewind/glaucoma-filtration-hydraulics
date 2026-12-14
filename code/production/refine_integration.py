from pathlib import Path
import sys,json,inspect,gc,hashlib,time
import numpy as np,pandas as pd,arviz as az
from scipy.special import logsumexp
O=Path(__file__).resolve().parents[1];ROOT=O.parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(O/'code'))
from src.prepare_gate2b_inputs import prepare_gate2b_data
import held_predictions as hp
src=inspect.getsource(hp.held_study_predictions).replace('return out,float(logsumexp(np.sum(lls,axis=0))-np.log(S))','return np.sum(lls,axis=0)')
ns=dict(hp.__dict__);exec(src,ns);fn=ns['held_study_predictions']
qa=pd.read_csv(O/'Reports/PREDICTIVE_MC_QA_STUDY_SCORES.csv');groups=qa.groupby(['branch','boundary','study','model']).joint_lpd.agg(['min','max']);flag=groups[groups['max']-groups['min']>1].reset_index()[['branch','boundary','study']].drop_duplicates();assert set(flag.study)=={'MAHESHWARI_2024_37968512'}
rows=[]
for _,z in flag.iterrows():
 full=prepare_gate2b_data(master_csv=O/'data/H0_frozen_master.csv',exclude_studies=['SHEYBANI_2023_36972738'] if z.branch=='M3_NO_MMC' else [],write_audit=False);ns['BOUNDARY']=z.boundary
 for model in ['transient','static','ablation']:
  idat=az.from_netcdf(O/'results'/z.branch/z.boundary/(model+'_'+z.study+'.nc'));S=idat.posterior.sizes['chain']*idat.posterior.sizes['draw']
  for rep in range(3):
   sums=np.full(S,-np.inf);total=-np.inf;sum2=-np.inf;mx=-np.inf
   base=2100000+int(hashlib.sha256((z.branch+z.boundary+z.study).encode()).hexdigest()[:7],16)%1000000+rep*10000019
   for j in range(512):
    ll=fn(model,idat,full,z.study,base+j*1009);sums=np.logaddexp(sums,ll);total=np.logaddexp(total,logsumexp(ll));sum2=np.logaddexp(sum2,logsumexp(2*ll));mx=max(mx,float(ll.max()))
    if j+1 in [128,512]:
     n=j+1;perdraw=sums-np.log(n);w=np.exp(perdraw-logsumexp(perdraw));rows.append(dict(branch=z.branch,boundary=z.boundary,study=z.study,model=model,repeat=rep,integration_draws_per_posterior=n,posterior_draws=S,seed_base=base,joint_lpd=float(total-np.log(S*n)),expanded_likelihood_weight_ESS=float(np.exp(2*total-sum2)),maximum_expanded_weight_share=float(np.exp(mx-total)),posterior_weight_ESS=float(1/np.sum(w*w)),maximum_posterior_weight_share=float(w.max())))
     pd.DataFrame(rows).to_csv(O/'results/REFINED_INTEGRATION_PROGRESS.csv',index=False)
   print('DONE',z.branch,z.boundary,model,rep,flush=True)
  idat.close();del idat;gc.collect()
pd.DataFrame(rows).to_csv(O/'Reports/REFINED_MAHESHWARI_INTEGRATION.csv',index=False)
original=pd.read_csv(O/'Reports/LOSO_STUDY_JOINT_SCORES.csv');out=[]
for (branch,boundary,rep,n),g in pd.DataFrame(rows).groupby(['branch','boundary','repeat','integration_draws_per_posterior']):
 z=original[(original.branch==branch)&(original.boundary==boundary)].copy();new=g.set_index('model').joint_lpd
 for k,v in new.items():z.loc[(z.study=='MAHESHWARI_2024_37968512')&(z.model==k),'joint_lpd']=v
 pv=z.pivot(index='study',columns='model',values='joint_lpd')
 for ref in ['static','ablation']:
  dd=pv.transient-pv[ref];out.append(dict(branch=branch,boundary=boundary,repeat=rep,integration_draws_per_posterior=n,comparison='transient_minus_'+ref,delta_ELPD=float(dd.sum()),SE=float(np.sqrt(len(dd)*dd.var(ddof=1))),positive_studies=int((dd>0).sum()),note='Numerical sensitivity: only flagged Maheshwari fold jointly rescored for all models; remaining scores unchanged; original scores preserved'))
pd.DataFrame(out).to_csv(O/'Reports/REFINED_INTEGRATION_COMPARISONS.csv',index=False)
(O/'results/REFINED_INTEGRATION_COMPLETED.json').write_text(json.dumps({'folds':12,'independent_seed_repeats':3,'draws_per_posterior':[128,512],'new_fits':0,'original_scores_overwritten':False,'unix':time.time()},indent=2))
