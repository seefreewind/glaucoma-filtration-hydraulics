from pathlib import Path
import json
import numpy as np,pandas as pd,arviz as az
from scipy.special import expit
from scipy.stats import norm
from bridge import root,fixed
O=Path(__file__).resolve().parents[1];P=O.parent/'BMMB_MMC_Covariate_Provenance_and_Robustness'
def score(branch,boundary,key):
 raw=pd.read_csv(P/'data/H0_frozen_master.csv');post=raw[(raw.time_day>0)&(~raw.study_id.eq('SHEYBANI_2023_36972738') if branch=='M3_NO_MMC' else True)].sort_values(['arm_id','time_day'])
 # Use the exact preparation row order (arm_id order is study then arm, not necessarily globally lexical).
 import sys
 sys.path.insert(0,str(O.parents[1]));from src.prepare_gate2b_inputs import prepare_gate2b_data
 full=prepare_gate2b_data(master_csv=P/'data/H0_frozen_master.csv',exclude_studies=['SHEYBANI_2023_36972738'] if branch=='M3_NO_MMC' else [],write_audit=False);mask=full['post_df'].study_id.eq('MAHESHWARI_2024_37968512').to_numpy();post=full['post_df'][mask];ls=[]
 for lam in [.25,.5,.75]:
  name=O/'results/tempered'/branch/boundary/key/(str(lam)+'.json');d=json.loads(name.read_text())
  if not d['qualified']:return False,{'reason':'Intermediate MCMC diagnostic failure','fit':str(name)}
  idat=az.from_netcdf(name.with_suffix('.nc'));mu=idat.posterior.mu_iop.values[:,:,mask];sig=np.sqrt(post.iop_se.to_numpy()[None,None,:]**2+idat.posterior.sigma_res.values[:,:,None]**2);ell=norm.logpdf(post.iop_mean.to_numpy()[None,None,:],mu,sig).sum(-1);ls.append(ell.reshape(-1));idat.close()
 rows=[];steps=[]
 for rep in range(3):
  with np.load(O/'results'/f'{branch}_{boundary}_{key}_rep{rep}.npz') as ar:a0=ar['log_likelihood_p0'];l1=ar['log_likelihood_p1']
  endpoints=[a0]+ls+[l1];total=0.;chain=np.zeros(4);blocks=np.zeros(8);okay=True
  for link in range(4):
   a=endpoints[link]*.25;b=endpoints[link+1]*.25;S0=a.shape[-1];S1=b.shape[-1];D0=S0//4;D1=S1//4;r=root(a,b);f,it=fixed(a,b,r+100);f2,it2=fixed(a,b,r-100);okay &= abs(f-r)<1e-7 and abs(f2-r)<1e-7 and max(it,it2)<200
   cr=[];br=[]
   for c in range(4):
    cr.append(root(a[...,c*D0:(c+1)*D0],b[c*D1:(c+1)*D1]))
    for half in range(2):br.append(root(a[...,c*D0+half*(D0//2):c*D0+(half+1)*(D0//2)],b[c*D1+half*(D1//2):c*D1+(half+1)*(D1//2)]))
   p0=expit(a-r);p0=p0.mean(0) if a.ndim==2 else p0;p0=p0.reshape(4,D0);p1=expit(r-b).reshape(4,D1);e0=float(az.ess(p0,method='bulk'));e1=float(az.ess(p1,method='bulk'));m0=float(p0.sum(1).max()/p0.sum());m1=float(p1.sum(1).max()/p1.sum());rg=float(np.ptp(cr));okay &= min(e0,e1)>=100 and max(m0,m1)<=.6 and rg<=1
   steps.append(dict(branch=branch,boundary=boundary,model=key,repeat=rep,link=link,lambda0=link*.25,lambda1=(link+1)*.25,log_ratio=r,bridge_ESS0=e0,bridge_ESS1=e1,max_chain_share0=m0,max_chain_share1=m1,chain_range=rg,overlap0=float(p0.mean()),overlap1=float(p1.mean()),iterations=max(it,it2),qualified=bool(okay)))
   total+=r;chain+=np.array(cr);blocks+=np.array(br)
  mc=max(float(chain.std(ddof=1)/2),float(blocks.std(ddof=1)/np.sqrt(8)));rows.append(dict(branch=branch,boundary=boundary,model=key,repeat=rep,log_score=total,MCSE_blocks=mc,chain_range=float(np.ptp(chain)),links_qualified=bool(okay),chain_roots=json.dumps(chain.tolist()),half_chain_roots=json.dumps(blocks.tolist())))
 g=pd.DataFrame(rows);mc=float(np.sqrt(g.MCSE_blocks.max()**2+(g.log_score.std(ddof=1)/np.sqrt(3))**2));qualified=bool(g.links_qualified.all() and mc<=.25 and g.chain_range.max()<=1 and np.ptp(g.log_score)<=.5)
 dest=O/'results/tempered'/branch/boundary/key;g.to_csv(dest/'SEGMENTED_REPEATS.csv',index=False);pd.DataFrame(steps).to_csv(dest/'SEGMENTED_LINKS.csv',index=False);result={'branch':branch,'boundary':boundary,'model':key,'log_score':float(g.log_score.mean()),'MCSE':mc,'qualified':qualified,'seed_range':float(np.ptp(g.log_score)),'chain_range':float(g.chain_range.max())};(dest/'SEGMENTED_RESULT.json').write_text(json.dumps(result,indent=2));return qualified,result
