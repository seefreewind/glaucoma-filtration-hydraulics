from pathlib import Path
import sys,inspect,json
import numpy as np,pandas as pd,arviz as az,xarray as xr
O=Path(__file__).resolve().parents[1];P=O.parent/'BMMB_MMC_Covariate_Provenance_and_Robustness';ROOT=O.parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(P/'code'))
from src.prepare_gate2b_inputs import prepare_gate2b_data
import held_predictions as hp
src=inspect.getsource(hp.held_study_predictions).replace('out=[];lls=[]','out=[];lls=[];mus=[]').replace('sd=np.sqrt','mus.append(mu);sd=np.sqrt').replace('return out,float(logsumexp(np.sum(lls,axis=0))-np.log(S))','return np.sum(lls,axis=0),np.stack(mus)');ns=dict(hp.__dict__);exec(src,ns)
rows=[];top=pd.read_csv(O/'Reports/HIGH_WEIGHT_DRAWS.csv');sid='MAHESHWARI_2024_37968512'
for (b,bd,k,rep),g in top.groupby(['branch','boundary','model','repeat']):
 full=prepare_gate2b_data(master_csv=P/'data/H0_frozen_master.csv',exclude_studies=['SHEYBANI_2023_36972738'] if b=='M3_NO_MMC' else [],write_audit=False);ns['BOUNDARY']=bd;idat=az.from_netcdf(P/'results'/b/bd/(k+'_'+sid+'.nc'));D=idat.posterior.sizes['draw'];S=D*4
 old=pd.read_csv(P/'Reports/REFINED_MAHESHWARI_INTEGRATION.csv');seed=int(old[(old.branch==b)&(old.boundary==bd)&(old.model==k)&(old['repeat']==rep)&(old.integration_draws_per_posterior==512)].seed_base.iloc[0]);cache={}
 with np.load(O/'results'/f'{b}_{bd}_{k}_rep{rep}.npz') as ar:
  a=ar['log_likelihood_p0']
  for _,r in g.iterrows():
   idx=int(r.chain*D+r.draw);j=int(a[:,idx].argmax())
   if j not in cache:cache[j]=ns['held_study_predictions'](k,idat,full,sid,seed+j*1009)
   ll,mu=cache[j];assert abs(ll[idx]-a[j,idx])<1e-8
   row=dict(branch=b,boundary=bd,model=k,repeat=int(rep),chain=int(r.chain),draw=int(r.draw),conditional_aux_vector=j,conditional_joint_log_likelihood=float(ll[idx]),conditional_peak_trajectory=json.dumps(mu[:,idx].tolist()),note='Draw-specific maximum-conditional-likelihood auxiliary scenario; diagnostic only, not held prediction mean')
   for param in ['tau_study_r','tau_arm_r','tau_arm_k','r_bleb_0','delta_r_ref','k_fib_ref','delta_r_suture','tau_lysis','g_leak_xen','sigma_res']:
    if param in idat.posterior:
     v=idat.posterior[param].values.reshape(S);row[param]=float(v[idx]);row[param+'_posterior_percentile']=float(np.mean(v<=v[idx])*100)
   rows.append(row)
 idat.close()
pd.DataFrame(rows).to_csv(O/'Reports/HIGH_WEIGHT_DRAW_TRAJECTORIES.csv',index=False)
inv=[]
for _,r in pd.read_csv(P/'Reports/MMC_CORRECTED_MODEL_DIAGNOSTICS.csv').iterrows():
 path=P/'results'/r.branch/r.boundary/(r.model+'_'+r.held+'.nc');d=xr.open_dataset(path,group='posterior');assert d.sizes['chain']==4 and d.sizes['draw']==r.draws_per_chain and 'gamma_r_mmc' not in d and 'eta_r_inj' not in d
 inv.append(dict(branch=r.branch,boundary=r.boundary,model=r.model,held=r.held,chains=d.sizes['chain'],draws=d.sizes['draw'],converged=r.converged,posterior_asset=str(path)));d.close()
pd.DataFrame(inv).to_csv(O/'Reports/POSTERIOR_ASSET_INVENTORY.csv',index=False)
print('Draw-specific diagnostic trajectories',len(rows),'and114 posterior asset metadata checked')
endpoint_checks=[];mapping=[];heldrows=[]
for b in ['M2','M3_NO_MMC']:
 exclude=['SHEYBANI_2023_36972738'] if b=='M3_NO_MMC' else []
 full=prepare_gate2b_data(master_csv=P/'data/H0_frozen_master.csv',exclude_studies=exclude,write_audit=False);train=prepare_gate2b_data(master_csv=P/'data/H0_frozen_master.csv',exclude_studies=exclude+[sid],write_audit=False)
 for kind in ['study','arm']:
  ids=full[kind+'_ids'];tid=train[kind+'_ids']
  for i,name in enumerate(ids):mapping.append(dict(branch=b,kind=kind,identifier=name,full_index=i,training_index=tid.index(name) if name in tid else None,augmented=name not in tid))
 aa=full['arm_meta'].set_index('arm_id');bb=train['arm_meta'].set_index('arm_id')
 assert np.allclose(aa.loc[bb.index].r_tm_est,bb.r_tm_est,atol=1e-12,rtol=0)
 x=full['post_df'];y=train['post_df'];xx=x.merge(y,on=['study_id','arm_id','time_day'],suffixes=('_full','_train'))
 for col in ['iop_mean','iop_se','meds_imputed']:
  err=float(np.max(abs(xx[col+'_full']-xx[col+'_train'])));assert err<1e-12
  endpoint_checks.append(dict(branch=b,field=col,common_rows=len(xx),maximum_absolute_difference=err))
 assert not (x.time_day<=0).any() and not (y.study_id==sid).any()
 for r in x[x.study_id==sid].to_dict('records'):heldrows.append({**r,'branch':b})
pd.DataFrame(mapping).to_csv(O/'Reports/AUGMENTATION_MAP.csv',index=False);pd.DataFrame(endpoint_checks).to_csv(O/'Reports/PREPROCESSING_ENDPOINT_EQUALITY.csv',index=False);pd.DataFrame(heldrows).to_csv(O/'Reports/MAHESHWARI_HELD_ROWS.csv',index=False)
from scipy.special import logsumexp
segments=[];cumulative=[]
for path in (O/'results').glob('*_rep*.npz'):
 if path.name.startswith('._'):continue
 name=path.stem;tag=name.rsplit('_rep',1);rep=int(tag[1]);prefix=tag[0];branch,rest=('M3_NO_MMC',prefix[len('M3_NO_MMC_'):]) if prefix.startswith('M3_NO_MMC_') else ('M2',prefix[len('M2_'):]);boundary,key=rest.split('_',1)
 with np.load(path) as ar:la=ar['log_integrated_likelihood']
 D=len(la)//4;w=np.exp(la-logsumexp(la))
 for c in range(4):
  for j in range(10):
   lo=c*D+j*D//10;hi=c*D+(j+1)*D//10;segments.append(dict(branch=branch,boundary=boundary,model=key,repeat=rep,chain=c,draw_start=j*D//10,draw_end=(j+1)*D//10,global_mass=float(w[lo:hi].sum()),global_high_weight_count=int((w[lo:hi]>.01).sum())))
  for n in sorted(set([min(x,D) for x in range(100,D+100,100)]+[D])):cumulative.append(dict(branch=branch,boundary=boundary,model=key,repeat=rep,chain=c,draws=n,log_density=float(logsumexp(la[c*D:c*D+n])-np.log(n))))
pd.DataFrame(segments).to_csv(O/'Reports/CHAIN_SEGMENT_WEIGHT_MASS.csv',index=False);pd.DataFrame(cumulative).to_csv(O/'Reports/DETAILED_CUMULATIVE_JOINT_SCORES.csv',index=False)
