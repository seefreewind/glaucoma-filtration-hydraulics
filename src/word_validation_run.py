"""Resumable, isolated validation; never overwrite frozen analyses or TeX."""
from __future__ import annotations
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import json,hashlib,time,sys,warnings,copy,gc
import numpy as np,pandas as pd
import jax,jax.numpy as jnp
import arviz as az,numpyro
from numpyro.infer import MCMC,NUTS,init_to_median,Predictive
from numpyro import handlers
from scipy.special import logsumexp
from scipy.stats import norm
from src.fit_real_models import model_m1c
from src.fit_transient_mech import model_m1c_transient
from src.prepare_gate2b_inputs import prepare_gate2b_data
from src.physics import DEFAULT_P_EV,DEFAULT_Q_IN_0,DEFAULT_Q_U,get_device_resistance
jax.config.update('jax_enable_x64',True);numpyro.set_host_device_count(4)
O=Path('outputs/word_validation_20261209');O.mkdir(exist_ok=True)
MODELS={'transient':(model_m1c_transient,{'enable_peri_stent_leak':True}),'static':(model_m1c,{}),'ablation':(model_m1c,{'equal_shunt_ablation':True})}
def dump(path,obj):
 path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False));tmp.replace(path)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def latent_names(model,data,kw):
 tr=handlers.trace(handlers.seed(model,0)).get_trace(data,**kw)
 return [k for k,s in tr.items() if s['type']=='sample' and not s.get('is_observed',False)]
def diagnostics(idat,names):
 summ=az.summary(idat,var_names=names,hdi_prob=.90,round_to='none')
 finite=np.isfinite(summ[['r_hat','ess_bulk','ess_tail']].to_numpy()).all()
 r=float(summ.r_hat.max());b=float(summ.ess_bulk.min());t=float(summ.ess_tail.min());div=int(idat.sample_stats.diverging.sum())
 return dict(divergences=div,max_rhat=r,min_ess_bulk=b,min_ess_tail=t,converged=bool(finite and div==0 and r<=1.01 and b>=400 and t>=400),worst_rhat=summ.r_hat.idxmax(),worst_bulk=summ.ess_bulk.idxmin(),worst_tail=summ.ess_tail.idxmin(),summary=summ.reset_index().rename(columns={'index':'parameter'}).to_dict('records'))
def fit(key,data,tag,seed,warm=2000,samples=2000):
 path=O/(tag+'.nc');jp=O/(tag+'.json');model,kw=MODELS[key]
 if path.exists() and jp.exists():return az.from_netcdf(path),json.loads(jp.read_text())
 names=latent_names(model,data,kw);attempts=[]
 for attempt,(n,tap) in enumerate([(samples,.97),(max(samples*2,4000),.99),(max(samples*3,6000),.995)]):
  started=time.time();print('START',tag,attempt,'samples',n,flush=True)
  m=MCMC(NUTS(model,target_accept_prob=tap,max_tree_depth=12,init_strategy=init_to_median(num_samples=25)),num_warmup=max(warm,n//2),num_samples=n,num_chains=4,chain_method='parallel',progress_bar=False)
  m.run(jax.random.PRNGKey(seed+attempt*17),data,**kw,extra_fields=('num_steps','accept_prob'))
  idat=az.from_numpyro(m);diag=diagnostics(idat,names)
  config=dict(seed=seed+attempt*17,warmup=max(warm,n//2),samples=n,chains=4,target_accept=tap,max_tree_depth=12,seconds=time.time()-started)
  attempts.append({**config,**{k:v for k,v in diag.items() if k!='summary'}})
  diag.update(config=config,attempts=attempts,model=key,n_obs=data['n_obs'],sampled_variables=names,tree_depth_hits=int((idat.sample_stats.n_steps>=4095).sum()) if 'n_steps' in idat.sample_stats else None)
  idat.to_netcdf(path);dump(jp,diag)
  print('DONE',tag,diag['converged'],diag['max_rhat'],diag['min_ess_bulk'],diag['min_ess_tail'],flush=True)
  del m;gc.collect()
  if diag['converged']:return idat,diag
 raise RuntimeError('Convergence gate failed: '+tag)
def subset_obs(d,keep):
 out=dict(d)
 for k,v in d.items():
  if k.startswith('obs_'):out[k]=v[keep]
 out['n_obs']=int(np.sum(keep));out['post_df']=d['post_df'].loc[keep].reset_index(drop=True)
 return out
def evaluated_mu(key,idat,data):
 model,kw=MODELS[key];names=latent_names(model,data,kw)
 post={n:jnp.asarray(idat.posterior[n].values.reshape((-1,)+idat.posterior[n].shape[2:])) for n in names}
 return np.asarray(Predictive(model,posterior_samples=post,return_sites=['mu_iop'])(jax.random.PRNGKey(91),data,**kw)['mu_iop'])
def paired_delta(a,b):
 diff=np.asarray(a)-np.asarray(b);return dict(delta=float(diff.sum()),se=float(np.sqrt(len(diff)*np.var(diff,ddof=1))))
def precise_loo(key,idat,data):
 dest=O/f'loo_{key}.json'
 if dest.exists():return json.loads(dest.read_text())
 loo=az.loo(idat,pointwise=True);k=np.asarray(loo.pareto_k);scores=np.asarray(loo.loo_i).copy();threshold=min(.7,1-1/np.log10(idat.posterior.sizes['chain']*idat.posterior.sizes['draw']))
 bad=np.flatnonzero(k>threshold);corrections=[]
 for i in bad:
  keep=np.arange(data['n_obs'])!=i
  refit,diag=fit(key,subset_obs(data,keep),f'reloo_{key}_{i:03d}',31000+int(i)*31+list(MODELS).index(key)*1000)
  # Deterministic evaluation uses withheld row only; likelihood value does not update posterior.
  held=subset_obs(data,~keep);mu=evaluated_mu(key,refit,held)[:,0]
  sigma=refit.posterior.sigma_res.values.reshape(-1)
  ll=norm.logpdf(float(data['obs_iop'][i]),mu,np.sqrt(float(data['obs_se'][i])**2+sigma**2))
  lp=float(logsumexp(ll)-np.log(len(ll)));scores[i]=lp
  row=data['post_df'].iloc[i]
  corrections.append(dict(index=int(i),study=str(row.study_id),arm=str(row.arm_id),day=float(row.time_day),pareto_k=float(k[i]),psis=float(np.asarray(loo.loo_i)[i]),exact_refit_lpd=lp,fit_converged=diag['converged']))
  del refit;gc.collect()
 res=dict(model=key,threshold=threshold,original_psis_elpd=float(loo.elpd_loo),corrected_elpd=float(scores.sum()),corrected_se=float(np.sqrt(len(scores)*np.var(scores,ddof=1))),max_pareto_k=float(k.max()),n_exact_refits=len(bad),corrections=corrections,pointwise_lpd=scores.tolist(),note='Hybrid exact-refit LOO for flagged observations and PSIS for unflagged observations; each refit Monte Carlo error remains.')
 dump(dest,res);return res

def held_study_predictions(key,idat,full,sid,seed):
 p=idat.posterior;S=p.sizes['chain']*p.sizes['draw'];rng=np.random.default_rng(seed)
 def f(n,default=0.):return p[n].values.reshape(S) if n in p else np.full(S,default)
 ur=rng.normal(size=S)*f('tau_study_r');arm_re={};out=[];lls=[]
 rows=full['post_df'][full['post_df'].study_id==sid]
 arms=full['arm_meta'].set_index('arm_id')
 for i,row in rows.iterrows():
  am=arms.loc[row.arm_id];proc=str(am.procedure);t=float(row.time_day)
  if row.arm_id not in arm_re:arm_re[row.arm_id]=(rng.normal(size=S)*f('tau_arm_r'),rng.normal(size=S)*f('tau_arm_k'))
  vr,vk=arm_re[row.arm_id];off=0. if proc=='Trab' else f('delta_r_'+proc)
  logr=f('log_delta_r_ref')-f('gamma_r_mmc')*(float(am.mmc_conc_mg_ml)-.2)+f('eta_r_inj')*float(am.mmc_route=='Injection')+off
  rb=f('r_bleb_0')+np.exp(logr+ur+vr)*(1-np.exp(-np.exp(f('log_k_ref')+vk)*t))
  if proc=='Trab':rd=f('r_flap_inf')+f('delta_r_suture')*np.exp(-t/f('tau_lysis',10.)) if key=='transient' else f('r_flap_trab')
  elif key=='ablation':rd=f('r_migs_equal')
  elif key=='static':rd=np.full(S,get_device_resistance(proc))
  else:
   gl=f('g_leak_pf') if proc=='PreserFlo' else f('g_leak_xen')
   rd=1/(1/get_device_resistance(proc)+gl*np.exp(-t/f('tau_leak',14.)))
  rs=rb+rd;rt=float(am.r_tm_est);q=DEFAULT_Q_IN_0*np.exp(-full['beta_med']*float(row.meds_imputed))-DEFAULT_Q_U
  mu=(q*rt*rs+DEFAULT_P_EV*rs+full['p_sub']*rt)/(rt+rs)
  sd=np.sqrt(float(row.iop_se)**2+f('sigma_res')**2);yp=mu+rng.normal(size=S)*sd
  lo,hi=np.percentile(yp,[5,95]);obs=float(row.iop_mean);ll=norm.logpdf(obs,mu,sd);lls.append(ll)
  out.append(dict(index=int(i),study=sid,observed=obs,predicted=float(mu.mean()),lo90=float(lo),hi90=float(hi),covered=bool(lo<=obs<=hi),lpd=float(logsumexp(ll)-np.log(S))))
 return out,float(logsumexp(np.sum(lls,axis=0))-np.log(S))
def loso(key,full):
 dest=O/f'loso_{key}.json'
 if dest.exists():return json.loads(dest.read_text())
 rows=[];folds=[]
 for j,sid in enumerate(full['study_ids']):
  train=prepare_gate2b_data(exclude_studies=[sid]);ref,diag=fit(key,train,f'loso_{key}_{j}',42000+1000*list(MODELS).index(key)+j*37,warm=1500,samples=2000)
  pts,joint=held_study_predictions(key,ref,full,sid,51000+j*91);rows+=pts
  folds.append(dict(study=sid,converged=diag['converged'],n=len(pts),joint_lpd=joint,rmse=float(np.sqrt(np.mean([(x['observed']-x['predicted'])**2 for x in pts])))))
  dump(O/f'loso_{key}_progress.json',dict(rows=rows,folds=folds));del ref;gc.collect()
 result=dict(model=key,rmse=float(np.sqrt(np.mean([(x['observed']-x['predicted'])**2 for x in rows]))),mae=float(np.mean([abs(x['observed']-x['predicted']) for x in rows])),coverage90=float(np.mean([x['covered'] for x in rows])),rows=sorted(rows,key=lambda x:x['index']),folds=folds,note='Predictive means marginalize new study and arm random effects; differs from historical fixed-effect-only point predictions. Shared new random effects preserve within-study dependence for joint score.')
 dump(dest,result);return result
SCENARIOS=[('psub_1',{'p_sub':1.}),('psub_3',{'p_sub':3.}),('beta_010',{'beta_med':.10}),('beta_018',{'beta_med':.18}),('meds_proc_mean',{'all_missing_postop_strategy':'proc_mean'}),('meds_unadjusted',{'meds_mode':'unadjusted_postop'}),('meds_complete',{'meds_mode':'complete_meds_arms_only'}),('pure_oag',{'exclude_studies':['MAHESHWARI_2024_37968512']}),('standalone',{'exclude_studies':['GHANBARNIA_2026_41638527']}),('prospective',{'include_designs':['RCT','Prospective']})]
TRACK=['gamma_r_mmc','r_bleb_0','delta_r_ref','k_fib_ref','delta_r_suture','tau_lysis','g_leak_pf','g_leak_xen','tau_leak']
def trial_from_posterior(idat,psub=2.,beta=.14):
 from src import insilico_engine as ie
 p=idat.posterior;total=p.sizes['chain']*p.sizes['draw'];idx=np.sort(np.random.default_rng(202603).choice(total,200,replace=False))
 names=['r_bleb_0','log_delta_r_ref','log_k_ref','r_flap_inf','delta_r_suture','tau_lysis','g_leak_pf','g_leak_xen','tau_leak','gamma_r_mmc','eta_r_inj','delta_r_PreserFlo','delta_r_XEN45','delta_r_XEN63']
 post={n:p[n].values.reshape(total)[idx] for n in names};post['n_draws']=200
 var=ie.load_variance_engine();crn=ie.build_paired_cohort_crn(200,500,seed=20202);orig=(ie.DEFAULT_P_SUB,ie.DEFAULT_BETA_MED);ie.DEFAULT_P_SUB=psub;ie.DEFAULT_BETA_MED=beta
 cfg={'XEN45':dict(arm_type='shunt',is_injection=1.,proc_offset_key='XEN45',diameter_um=45.,length_mm=6.,leak_regime='xen'),'XEN63':dict(arm_type='shunt',is_injection=1.,proc_offset_key='XEN63',diameter_um=63.,length_mm=6.,leak_regime='xen'),'PreserFlo':dict(arm_type='shunt',proc_offset_key='PreserFlo',leak_regime='pf'),'Trab':dict(arm_type='trab',proc_offset_key='Trab')}
 for day in [14,21,30]:cfg[f'D{day}_leak']=dict(arm_type='smart_shunt',proc_offset_key='PreserFlo',smart_open_day=float(day),leak_regime='pf')
 cfg['D21_ideal']=dict(arm_type='smart_shunt',proc_offset_key='PreserFlo',smart_open_day=21.,leak_regime='none')
 outs={};draws={}
 try:
  for name,kw in cfg.items():
   r=ie.simulate_trial_arm(post,var,crn,mmc_conc=.4,return_draw_arrays=True,**kw);draws[name]=r.pop('_draws');outs[name]=r
 finally:ie.DEFAULT_P_SUB,ie.DEFAULT_BETA_MED=orig
 contrast={}
 for smart in ['D21_ideal','D21_leak','D30_leak']:
  contrast[smart]={}
  for ref in ['XEN45','XEN63','PreserFlo','Trab']:
   contrast[smart][ref]={}
   for met in ['wga18_2y','wga14_2y','hyp_A','hyp_B']:
    d=draws[smart][met]-draws[ref][met];lo,hi=np.percentile(d,[5,95]);contrast[smart][ref][met]=dict(mean=float(d.mean()),lo90=float(lo),hi90=float(hi))
 return dict(arms=outs,contrasts=contrast,variance='locked V2b; no recalibration or variance-parameter uncertainty',visit_grid='canonical original trial grid; release-day comparisons conditional on this grid',ranking18=sorted(cfg,key=lambda k:outs[k]['wga18_2y_pct']['mean'],reverse=True),ranking14=sorted(cfg,key=lambda k:outs[k]['wga14_2y_pct']['mean'],reverse=True))
def sensitivity(full,primary):
 dest=O/'sensitivity.json'
 if dest.exists():return json.loads(dest.read_text())
 results=[]
 for j,(sid,kw) in enumerate([('primary',{})]+SCENARIOS):
  if sid=='primary':idat=primary;diag=diagnostics(idat,latent_names(*[MODELS['transient'][0],full,MODELS['transient'][1]]));d=full
  else:d=prepare_gate2b_data(**kw);idat,diag=fit('transient',d,'sens_'+sid,62000+j*53)
  summ=az.summary(idat,var_names=TRACK,hdi_prob=.90,round_to='none');mu=idat.posterior.mu_iop.values.reshape(-1,d['n_obs']).mean(axis=0);y=np.asarray(d['obs_iop'])
  trials=trial_from_posterior(idat,d['p_sub'],d['beta_med'])
  rec=dict(id=sid,kwargs=kw,n_studies=d['n_studies'],n_arms=d['n_arms'],n_obs=d['n_obs'],converged=diag['converged'],max_rhat=diag['max_rhat'],min_ess_bulk=diag['min_ess_bulk'],min_ess_tail=diag['min_ess_tail'],rmse=float(np.sqrt(np.mean((mu-y)**2))),parameters=summ.reset_index().rename(columns={'index':'parameter'}).to_dict('records'),trial=trials)
  results.append(rec);dump(O/'sensitivity_progress.json',results)
  if sid!='primary':del idat;gc.collect()
 dump(dest,results);return results

def main():
 frozen=[Path('data/real/rct_longitudinal_master.csv'),Path('outputs/gate3a/best_gate3a_idata.nc'),Path('outputs/gate3b/variance_engine_locked.json'),Path('manuscript/manuscript_metrics.json'),Path('manuscript/metrics_macros.tex')]
 frozen+=list(Path('data/real').glob('*.csv'))
 hashes={str(p):sha(p) for p in frozen}
 dump(O/'frozen_hashes_before.json',hashes)
 dump(O/'run_config.json',dict(models=list(MODELS),thresholds=dict(rhat=1.01,ess_bulk=400,ess_tail=400,divergences=0),scenarios=SCENARIOS,python=sys.version,devices=[str(d) for d in jax.devices()],code_sha256=sha(__file__)))
 # Seeded kernel witness in the existing project environment.
 x=jax.random.normal(jax.random.PRNGKey(73),(8,8));assert np.isfinite(np.asarray(x@x.T)).all();print('WITNESS',x.shape,jax.devices(),flush=True)
 full=prepare_gate2b_data();idat,diag=fit('ablation',full,'ablation_full',271828,warm=3000,samples=4000)
 bases={'ablation':idat,'static':az.from_netcdf('outputs/gate2b/best_model_idata.nc'),'transient':az.from_netcdf('outputs/gate3a/best_gate3a_idata.nc')}
 loo={k:precise_loo(k,v,full) for k,v in bases.items()};comparisons={k:paired_delta(loo['transient']['pointwise_lpd'],loo[k]['pointwise_lpd']) for k in ['static','ablation']};dump(O/'loo_comparison.json',dict(models=loo,transient_minus=comparisons))
 los={k:loso(k,full) for k in MODELS};lcmp={k:paired_delta([x['joint_lpd'] for x in los['transient']['folds']],[x['joint_lpd'] for x in los[k]['folds']]) for k in ['static','ablation']};dump(O/'loso_comparison.json',dict(models=los,transient_minus_joint_study=lcmp))
 sensitivity(full,bases['transient'])
 after={str(p):sha(p) for p in frozen};assert after==hashes;dump(O/'frozen_hashes_after.json',after)
 dump(O/'COMPLETED.json',dict(completed=True,unix=time.time(),frozen_unchanged=True))
 print('ALL COMPUTATIONS COMPLETED',flush=True)
if __name__=='__main__':main()
