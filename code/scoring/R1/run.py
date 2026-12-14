from pathlib import Path
import sys,json,inspect,hashlib,gc,time
import numpy as np,pandas as pd,arviz as az
from scipy.special import expit,logsumexp
from scipy.stats import norm
from bridge import root,fixed
O=Path(__file__).resolve().parents[1];ROOT=O.parents[1];P=O.parent/'BMMB_MMC_Covariate_Provenance_and_Robustness';sys.path.insert(0,str(ROOT));sys.path.insert(0,str(P/'code'))
from src.prepare_gate2b_inputs import prepare_gate2b_data
import held_predictions as hp
assert all(x['passed'] for x in json.loads((O/'HISTORY_VERIFICATION.json').read_text())['start'])
assert all(x['passed'] for x in json.loads((O/'results/SYNTHETIC_TESTS.json').read_text()))
src=inspect.getsource(hp.held_study_predictions).replace('ur=rng.normal(size=S)*f(\'tau_study_r\');arm_re={};out=[];lls=[]','ur=rng.normal(size=S)*f(\'tau_study_r\');arm_re={};out=[];lls=[];mus=[]').replace('sd=np.sqrt','mus.append(mu);sd=np.sqrt').replace('return out,float(logsumexp(np.sum(lls,axis=0))-np.log(S))','return np.sum(lls,axis=0),np.stack(mus)')
ns=dict(hp.__dict__);exec(src,ns);fn=ns['held_study_predictions'];sid='MAHESHWARI_2024_37968512';allrows=[];chains=[];tops=[];bridges=[];reproductions=[];tests=[]
order=[('M2','S1','transient')]+[(b,s,k) for b in ['M2','M3_NO_MMC'] for s in ['S0','S1'] for k in ['transient','static','ablation'] if (b,s,k)!=('M2','S1','transient')]
old=pd.read_csv(P/'Reports/REFINED_MAHESHWARI_INTEGRATION.csv')
for branch,boundary,key in order:
 full=prepare_gate2b_data(master_csv=P/'data/H0_frozen_master.csv',exclude_studies=['SHEYBANI_2023_36972738'] if branch=='M3_NO_MMC' else [],write_audit=False);ns['BOUNDARY']=boundary
 idat=az.from_netcdf(P/'results'/branch/boundary/(key+'_'+sid+'.nc'));fi=az.from_netcdf(P/'results'/branch/boundary/(key+'_FULL.nc'));D=idat.posterior.sizes['draw'];S=4*D
 mask=full['post_df'].study_id.eq(sid).to_numpy();post=full['post_df'][mask];mu=fi.posterior.mu_iop.values.reshape(-1,full['n_obs'])[:,mask];sd=np.sqrt(post.iop_se.to_numpy()[None,:]**2+fi.posterior.sigma_res.values.reshape(-1,1)**2);l1=norm.logpdf(post.iop_mean.to_numpy()[None,:],mu,sd).sum(1)
 # Independent fixed-RE forward witness against saved full-data mu_iop.
 witness=src.replace("ur=rng.normal(size=S)*f('tau_study_r')", "ur=p.u_study_r.values.reshape(S,-1)[:,full['study_ids'].index(sid)]").replace("(rng.normal(size=S)*f('tau_arm_r'),rng.normal(size=S)*f('tau_arm_k'))", "(p.v_arm_r.values.reshape(S,-1)[:,int(am.arm_idx)],p.v_arm_k.values.reshape(S,-1)[:,int(am.arm_idx)])")
 wn=dict(hp.__dict__);wn['BOUNDARY']=boundary;exec(witness,wn);ell,mm=wn['held_study_predictions'](key,fi,full,sid,123)
 assert np.max(abs(mm.T-mu))<1e-6 and np.max(abs(ell-l1))<1e-5
 tests.append(dict(branch=branch,boundary=boundary,model=key,full_mu_max_error=float(np.max(abs(mm.T-mu)))))
 for rep in range(3):
  base=2100000+int(hashlib.sha256((branch+boundary+sid).encode()).hexdigest()[:7],16)%1000000+rep*10000019;ls=[];peakmu=None;best=-np.inf
  for j in range(512):
   ll,mm=fn(key,idat,full,sid,base+j*1009);ls.append(ll)
   if ll.max()>best:best=float(ll.max());peakmu=mm[:,ll.argmax()].tolist()
  a=np.stack(ls);la=logsumexp(a,axis=0)-np.log(512);w=np.exp(la-logsumexp(la));ess=1/(w*w).sum();mx=w.max();hist=old[(old.branch==branch)&(old.boundary==boundary)&(old.model==key)&(old['repeat']==rep)&(old.integration_draws_per_posterior==512)].iloc[0];assert abs(ess-hist.posterior_weight_ESS)<1e-7 and abs(mx-hist.maximum_posterior_weight_share)<1e-8
  reproductions.append(dict(branch=branch,boundary=boundary,model=key,repeat=rep,posterior_weight_ESS=ess,maximum_weight=mx,lpd=float(logsumexp(la)-np.log(S)),historical_match=True))
  np.savez_compressed(O/'results'/f'{branch}_{boundary}_{key}_rep{rep}.npz',log_likelihood_p0=a,log_likelihood_p1=l1,log_integrated_likelihood=la)
  for c in range(4):
   v=la[c*D:(c+1)*D];wc=np.exp(v-logsumexp(v));chains.append(dict(branch=branch,boundary=boundary,model=key,repeat=rep,chain=c,lpd=float(logsumexp(v)-np.log(D)),weight_ESS=float(1/(wc*wc).sum()),maximum_weight=float(wc.max()),global_weight_share=float(w[c*D:(c+1)*D].sum()),high_weight_count=int((w[c*D:(c+1)*D]>.01).sum()),first_half_lpd=float(logsumexp(v[:D//2])-np.log(D//2)),second_half_lpd=float(logsumexp(v[D//2:])-np.log(D-D//2))))
   for n in [D//4,D//2,D]:allrows.append(dict(branch=branch,boundary=boundary,model=key,repeat=rep,chain=c,draws=n,lpd=float(logsumexp(v[:n])-np.log(n))))
  for idx in np.argsort(w)[-10:][::-1]:
   row=dict(branch=branch,boundary=boundary,model=key,repeat=rep,chain=int(idx//D),draw=int(idx%D),weight=float(w[idx]),log_integrated_likelihood=float(la[idx]),peak_conditional_trajectory=json.dumps(peakmu))
   for name in ['tau_study_r','tau_arm_r','tau_arm_k','r_bleb_0','delta_r_ref','k_fib_ref','r_flap_inf','delta_r_suture','tau_lysis','g_leak_pf','g_leak_xen','tau_leak','sigma_res']:
    if name in idat.posterior:row[name]=float(idat.posterior[name].values.reshape(S)[idx])
   tops.append(row)
  rr=root(a,l1);fr,it=fixed(a,l1,rr+100);fr2,it2=fixed(a,l1,rr-100);assert abs(fr-rr)<1e-7 and abs(fr2-rr)<1e-7
  rchains=[];rblocks=[]
  n1=fi.posterior.sizes['draw']
  for c in range(4):
   rchains.append(root(a[:,c*D:(c+1)*D],l1[c*n1:(c+1)*n1]))
   for half in range(2):rblocks.append(root(a[:,c*D+half*(D//2):c*D+(half+1)*(D//2)],l1[c*n1+half*(n1//2):c*n1+(half+1)*(n1//2)]))
  v0=expit(a-rr).mean(axis=0).reshape(4,D);v1=expit(rr-l1).reshape(4,n1)
  e0=float(az.ess(v0,method='bulk'));e1=float(az.ess(v1,method='bulk'));share0=float(v0.sum(1).max()/v0.sum());share1=float(v1.sum(1).max()/v1.sum())
  mc=max(np.std(rchains,ddof=1)/2,np.std(rblocks,ddof=1)/np.sqrt(8))
  bridges.append(dict(branch=branch,boundary=boundary,model=key,repeat=rep,log_score=rr,MCSE_blocks=mc,chain_range=float(np.ptp(rchains)),bridge_ESS0=e0,bridge_ESS1=e1,max_chain_share0=share0,max_chain_share1=share1,mean_overlap0=float(v0.mean()),mean_overlap1=float(v1.mean()),fixed_iterations=max(it,it2),chain_roots=json.dumps(rchains),half_chain_roots=json.dumps(rblocks)))
  pd.DataFrame(bridges).to_csv(O/'Reports/BRIDGE_OVERLAP_DIAGNOSTICS.csv',index=False);print('COMPLETE',branch,boundary,key,rep,rr,mc,flush=True)
 idat.close();fi.close();gc.collect()
for name,data in [('MAHESHWARI_WEIGHT_CONCENTRATION.csv',reproductions),('CHAIN_LEVEL_JOINT_SCORE_DIAGNOSTICS.csv',chains),('CUMULATIVE_JOINT_SCORE_DIAGNOSTICS.csv',allrows),('HIGH_WEIGHT_DRAWS.csv',tops),('FULL_DATA_FORWARD_WITNESS.csv',tests)]:pd.DataFrame(data).to_csv(O/'Reports'/name,index=False)
(O/'results/SCORING_COMPLETE.json').write_text(json.dumps({'new_MCMC_fits':0,'cells':12,'repeats':3,'history_reproduced':True},indent=2))
