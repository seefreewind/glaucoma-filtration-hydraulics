from pathlib import Path
import sys,json,inspect,hashlib,gc
import numpy as np,pandas as pd,arviz as az
from scipy.special import expit,logsumexp
from scipy.stats import norm
from bridge import root,fixed
O=Path(__file__).resolve().parents[1];ROOT=O.parents[1];P=O.parent/'BMMB_MMC_Covariate_Provenance_and_Robustness';R1=O.parent/'BMMB_MMC_R1_Maheshwari_Joint_Score_Qualification';sys.path[:0]=[str(ROOT),str(P/'code')]
from src.prepare_gate2b_inputs import prepare_gate2b_data
import held_predictions as hp
assert all(x['passed'] for x in json.loads((O/'HISTORY_VERIFICATION.json').read_text())['start'])
assert all(x['passed'] for x in json.loads((O/'results/SYNTHETIC_TESTS.json').read_text()))
assert json.loads((O/'results/TEMPERED_SYNTHETIC_TEST.json').read_text())['passed']
units=pd.read_csv(O/'Reports/SINGLE_TARGET_SCORE_UNIT.csv');old=pd.read_csv(R1/'Reports/OTHER_FOLD_32_VECTOR_DIAGNOSTICS.csv')
src=inspect.getsource(hp.held_study_predictions).replace("ur=rng.normal(size=S)*f('tau_study_r');arm_re={};out=[];lls=[]","ur=rng.normal(size=S)*f('tau_study_r');arm_re={};out=[];lls=[];mus=[]").replace('sd=np.sqrt','mus.append(mu);sd=np.sqrt').replace('return out,float(logsumexp(np.sum(lls,axis=0))-np.log(S))','return np.sum(lls,axis=0),np.stack(mus)')
allrep=[];chains=[];inner=[];high=[];inventory=[];maps=[];witnesses=[];quals=[];mass=[]
for u in units.itertuples():
 b,bd,k,sid=u.branch,u.boundary,u.model,u.study
 full=prepare_gate2b_data(master_csv=P/'data/H0_frozen_master.csv',exclude_studies=['SHEYBANI_2023_36972738'] if b=='M3_NO_MMC' else [],write_audit=False)
 train=prepare_gate2b_data(master_csv=P/'data/H0_frozen_master.csv',exclude_studies=([sid,'SHEYBANI_2023_36972738'] if b=='M3_NO_MMC' else [sid]),write_audit=False)
 cols=['arm_id','time_day','iop_mean','iop_se','meds_imputed'];a=full['post_df'][~full['post_df'].study_id.eq(sid)][cols].sort_values(['arm_id','time_day']).reset_index(drop=True);t=train['post_df'][cols].sort_values(['arm_id','time_day']).reset_index(drop=True);pd.testing.assert_frame_equal(a,t)
 for arm in train['arm_meta'].itertuples():assert float(full['arm_meta'].set_index('arm_id').loc[arm.arm_id,'r_tm_est'])==float(arm.r_tm_est)
 idat=az.from_netcdf(u.existing_endpoint_posterior);fi=az.from_netcdf(u.full_endpoint_posterior);D=idat.posterior.sizes['draw'];S=4*D;D1=fi.posterior.sizes['draw'];assert idat.posterior.sizes['chain']==fi.posterior.sizes['chain']==4
 for label,it,path in [('training',idat,u.existing_endpoint_posterior),('full',fi,u.full_endpoint_posterior)]:
  diag=json.loads(Path(path).with_suffix('.json').read_text());assert diag['converged'] and diag['max_rhat']<=1.01 and min(diag['min_bulk'],diag['min_tail'])>=400 and diag['min_bfmi']>=.3 and diag['divergences']==diag['depth_hits']==0
  assert not any(v in it.posterior for v in ['gamma_r_mmc','eta_r_inj'])
  inventory.append(dict(unit_id=u.unit_id,endpoint=label,path=path,chains=4,draws=it.posterior.sizes['draw'],**{n:diag[n] for n in ['max_rhat','min_bulk','min_tail','min_bfmi','divergences','depth_hits']}))
 mask=full['post_df'].study_id.eq(sid).to_numpy();post=full['post_df'][mask];mu=fi.posterior.mu_iop.values.reshape(-1,full['n_obs'])[:,mask];sd=np.sqrt(post.iop_se.to_numpy()[None,:]**2+fi.posterior.sigma_res.values.reshape(-1,1)**2);l1=norm.logpdf(post.iop_mean.to_numpy()[None,:],mu,sd).sum(1)
 ns=dict(hp.__dict__);ns['BOUNDARY']=bd;exec(src,ns)
 witness=src.replace("ur=rng.normal(size=S)*f('tau_study_r')", "ur=p.u_study_r.values.reshape(S,-1)[:,full['study_ids'].index(sid)]").replace("(rng.normal(size=S)*f('tau_arm_r'),rng.normal(size=S)*f('tau_arm_k'))", "(p.v_arm_r.values.reshape(S,-1)[:,int(am.arm_idx)],p.v_arm_k.values.reshape(S,-1)[:,int(am.arm_idx)])")
 wn=dict(hp.__dict__);wn['BOUNDARY']=bd;exec(witness,wn);ell,mm=wn['held_study_predictions'](k,fi,full,sid,123);me=float(abs(mm.T-mu).max());le=float(abs(ell-l1).max());assert me<1e-6 and le<1e-5
 arms=full['arm_meta'][full['arm_meta'].study_id.eq(sid)];narm=len(arms);assert idat.posterior.z_arm_r.shape[-1]+narm==fi.posterior.z_arm_r.shape[-1] and idat.posterior.z_study_r.shape[-1]+1==fi.posterior.z_study_r.shape[-1]
 witnesses.append(dict(unit_id=u.unit_id,held_study=sid,held_arms=narm,augmentation_dimensions=1+2*narm,postoperative_rows=int(mask.sum()),max_mu_error=me,max_loglik_error=le,preprocessing_equal=True))
 for am in full['arm_meta'].itertuples():maps.append(dict(unit_id=u.unit_id,arm_id=am.arm_id,full_idx=int(am.arm_idx),training_idx=int(train['arm_meta'].set_index('arm_id').loc[am.arm_id,'arm_idx']) if am.arm_id in set(train['arm_meta'].arm_id) else -1,held=am.study_id==sid))
 for rep in range(3):
  base=810000+int(hashlib.sha256((b+bd+sid).encode()).hexdigest()[:7],16)%1000000+rep*100003;ls=[]
  for j in range(512):
   ll,_=ns['held_study_predictions'](k,idat,full,sid,base+j*1009);ls.append(ll)
  a0=np.stack(ls)
  for n in [1,32,128,512]:
   la=logsumexp(a0[:n],axis=0)-np.log(n);w=np.exp(la-logsumexp(la));value=float(logsumexp(la)-np.log(S))
   if n==32:
    h=old[(old.branch==b)&(old.boundary==bd)&(old.study==sid)&(old.model==k)&(old['repeat']==rep)].iloc[0];assert abs(value-h.log_score)<1e-8
   inner.append(dict(unit_id=u.unit_id,repeat=rep,vectors=n,log_score=value,weight_ESS=float(1/(w*w).sum()),maximum_weight=float(w.max())))
  np.savez_compressed(O/'results'/f'{u.unit_id}_rep{rep}.npz',log_likelihood_p0=a0,log_likelihood_p1=l1,log_integrated_likelihood=la)
  for c in range(4):
   v=la[c*D:(c+1)*D];wc=np.exp(v-logsumexp(v));chains.append(dict(unit_id=u.unit_id,repeat=rep,chain=c,log_score=float(logsumexp(v)-np.log(D)),weight_ESS=float(1/(wc*wc).sum()),maximum_weight=float(wc.max()),global_weight_share=float(w[c*D:(c+1)*D].sum()),first_half=float(logsumexp(v[:D//2])-np.log(D//2)),second_half=float(logsumexp(v[D//2:])-np.log(D-D//2))))
   for z,ix in enumerate(np.array_split(np.arange(c*D,(c+1)*D),10)):mass.append(dict(unit_id=u.unit_id,repeat=rep,chain=c,segment=z,mass=float(w[ix].sum())))
  for idx in np.argsort(w)[-10:][::-1]:
   row=dict(unit_id=u.unit_id,repeat=rep,chain=int(idx//D),draw=int(idx%D),weight=float(w[idx]),log_integrated_likelihood=float(la[idx]),top10_mass=float(np.sort(w)[-10:].sum()))
   for name in ['tau_study_r','tau_arm_r','tau_arm_k','r_bleb_0','delta_r_ref','k_fib_ref','r_flap_inf','delta_r_suture','tau_lysis','g_leak_pf','g_leak_xen','tau_leak','r_migs_equal','sigma_res']:
    if name in idat.posterior:
     vals=idat.posterior[name].values.reshape(S);row[name]=float(vals[idx]);row[name+'_percentile']=float(100*(vals<=vals[idx]).mean())
   # Recompute each top draw's highest conditional-likelihood trajectory, without treating it as a posterior prediction.
   js=int(np.argmax(a0[:,idx]));_,m=ns['held_study_predictions'](k,idat,full,sid,base+js*1009);row['selected_aux_vector']=js;row['conditional_trajectory']=json.dumps(m[:,idx].tolist());high.append(row)
  rr=root(a0,l1);fr,it=fixed(a0,l1,rr+100);fr2,it2=fixed(a0,l1,rr-100);initerr=max(abs(fr-rr),abs(fr2-rr));cr=[];hr=[]
  for c in range(4):
   cr.append(root(a0[:,c*D:(c+1)*D],l1[c*D1:(c+1)*D1]))
   for half in range(2):hr.append(root(a0[:,c*D+half*(D//2):c*D+(half+1)*(D//2)],l1[c*D1+half*(D1//2):c*D1+(half+1)*(D1//2)]))
  v0=expit(a0-rr).mean(0).reshape(4,D);v1=expit(rr-l1).reshape(4,D1);mc=max(np.std(cr,ddof=1)/2,np.std(hr,ddof=1)/np.sqrt(8))
  allrep.append(dict(unit_id=u.unit_id,repeat=rep,log_score=rr,MCSE_blocks=mc,chain_range=float(np.ptp(cr)),bridge_ESS0=float(az.ess(v0,method='bulk')),bridge_ESS1=float(az.ess(v1,method='bulk')),max_chain_share0=float(v0.sum(1).max()/v0.sum()),max_chain_share1=float(v1.sum(1).max()/v1.sum()),overlap0=float(v0.mean()),overlap1=float(v1.mean()),fixed_iterations=max(it,it2),solver_error=initerr,chain_roots=json.dumps(cr),half_chain_roots=json.dumps(hr)))
  print('ENDPOINT',u.unit_id,rep,rr,mc,flush=True)
 g=pd.DataFrame(allrep);g=g[g.unit_id==u.unit_id];mc=float(np.sqrt(g.MCSE_blocks.max()**2+(g.log_score.std(ddof=1)/np.sqrt(3))**2));ok=bool(mc<=.25 and g.chain_range.max()<=1 and np.ptp(g.log_score)<=.5 and min(g.bridge_ESS0.min(),g.bridge_ESS1.min())>=100 and max(g.max_chain_share0.max(),g.max_chain_share1.max())<=.6 and g.fixed_iterations.max()<200 and g.solver_error.max()<1e-7)
 quals.append(dict(unit_id=u.unit_id,branch=b,boundary=bd,study=sid,model=k,method='EXISTING_ENDPOINT_BRIDGE',log_score=float(g.log_score.mean()),MCSE=mc,chain_range=float(g.chain_range.max()),seed_range=float(np.ptp(g.log_score)),qualified=ok,status='QUALIFIED_FROM_EXISTING_POSTERIOR' if ok else 'ADDITIONAL_TEMPERATURE_REQUIRED'))
 for name,rows in [('INN005_ABLATION_ENDPOINT_BRIDGE_RESULTS.csv',allrep),('SINGLE_ENDPOINT_QUALIFICATION.csv',quals),('INN005_ABLATION_CHAIN_DIAGNOSTICS.csv',chains),('INNER_INTEGRATION_DIAGNOSTICS.csv',inner),('HIGH_WEIGHT_DRAWS.csv',high),('ENDPOINT_ASSET_INVENTORY.csv',inventory),('AUGMENTATION_MAP.csv',maps),('FORWARD_PREPROCESSING_WITNESS.csv',witnesses),('CONTIGUOUS_SEGMENT_MASS.csv',mass)]:pd.DataFrame(rows).to_csv(O/'Reports'/name,index=False)
 post.to_csv(O/'Reports'/f'{u.unit_id}_HELD_ROWS.csv',index=False);idat.close();fi.close();gc.collect()
(O/'results/ZERO_FIT_FINISHED.json').write_text(json.dumps({'units':1,'new_MCMC':0,'qualified':sum(x['qualified'] for x in quals)},indent=2))
