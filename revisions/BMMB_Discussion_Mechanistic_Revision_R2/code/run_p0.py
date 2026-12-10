import os,sys,time,json,gc
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('MPLBACKEND','Agg')
from pathlib import Path
ROOT=Path.cwd();O=ROOT/'revisions/BMMB_Discussion_Mechanistic_Revision_R2';sys.path.insert(0,str(ROOT));sys.path.insert(0,str(O/'code'))
import numpy as np,arviz as az,jax,numpyro,pandas as pd
from numpyro.infer import MCMC,NUTS,init_to_median
from scipy.special import logsumexp
from scipy.stats import norm
import matched_models as mm
from src import word_validation_run as w
from src.prepare_gate2b_inputs import prepare_gate2b_data
jax.config.update('jax_enable_x64',True);numpyro.set_host_device_count(4)
w.O=O/'results'
w.MODELS={'transient':(mm.model_m1c_transient,{'enable_peri_stent_leak':True}),'static':(mm.model_m1c,{}),'ablation':(mm.model_m1c,{'equal_shunt_ablation':True})}
KEYS=list(w.MODELS)
def fit(key,data,tag,seed,warm=2000,samples=2000):
 dest=w.O;path=dest/(tag+'.nc');jp=dest/(tag+'.json')
 if jp.exists() and path.exists():
  d=json.loads(jp.read_text())
  if d.get('converged'):return az.from_netcdf(path),d
 model,kw=w.MODELS[key];names=w.latent_names(model,data,kw);attempts=[]
 for attempt,(n,ta) in enumerate([(samples,.97),(max(4000,samples*2),.99),(max(6000,samples*3),.995)]):
  ap=dest/f'{tag}_attempt{attempt}'
  if ap.with_suffix('.json').exists():
   a=json.loads(ap.with_suffix('.json').read_text());attempts.append(a['config']);continue
  started=time.time();print('START',mm.BOUNDARY,key,tag,attempt,flush=True)
  m=MCMC(NUTS(model,target_accept_prob=ta,max_tree_depth=12,init_strategy=init_to_median(num_samples=25)),num_warmup=max(warm,n//2),num_samples=n,num_chains=4,chain_method='parallel',progress_bar=False)
  m.run(jax.random.PRNGKey(seed+17*attempt),data,**kw,extra_fields=('energy','num_steps','accept_prob'))
  idat=az.from_numpyro(m);d=w.diagnostics(idat,names);bfmi=np.asarray(az.bfmi(idat));hits=int((idat.sample_stats.n_steps>=4095).sum())
  d.update(bfmi=bfmi.tolist(),tree_depth_hits=hits)
  d['converged']=bool(d['converged'] and np.all(bfmi>=.3) and hits==0)
  cfg=dict(seed=seed+17*attempt,warmup=max(warm,n//2),samples=n,chains=4,target_accept=ta,max_tree_depth=12,seconds=time.time()-started,boundary=mm.BOUNDARY,model=key)
  attempts.append(cfg);d.update(config=cfg,attempts=attempts,n_obs=data['n_obs'],sampled_variables=names)
  idat.to_netcdf(ap.with_suffix('.nc'));w.dump(ap.with_suffix('.json'),d)
  print('DONE',tag,d['converged'],d['max_rhat'],d['min_ess_bulk'],d['min_ess_tail'],time.time()-started,flush=True)
  if d['converged']:
   import shutil
   shutil.copyfile(ap.with_suffix('.nc'),path);w.dump(jp,d)
   del m;gc.collect();return idat,d
  del m,idat;gc.collect()
 raise RuntimeError('Diagnostics gate failed '+tag)
w.fit=fit
# Shared held-study effects integrated as in historical implementation; replace only pressure boundary.
import inspect
held=inspect.getsource(w.held_study_predictions)
held=held.replace('mu=(q*rt*rs+DEFAULT_P_EV*rs+full[\'p_sub\']*rt)/(rt+rs)',"mu=(q*rt*rs+DEFAULT_P_EV*rs+full['p_sub']*rt)/(rt+rs)\n  if mm.BOUNDARY=='S1':mu=np.where(full['p_sub']+q*rs<9.,full['p_sub']+q*rs,mu)")
w.__dict__['mm']=mm;exec(held,w.__dict__)
full=prepare_gate2b_data();metrics=[]
for bi,boundary in enumerate(['S0','S1']):
 mm.BOUNDARY=boundary;w.O=O/'results'/boundary;w.O.mkdir(exist_ok=True)
 bases={}
 for ki,key in enumerate(KEYS):
  idat,d=fit(key,full,key+'_full',620000+bi*10000+ki*1000)
  mu=idat.posterior.mu_iop.values.reshape(-1,full['n_obs']).mean(0);obs=np.asarray(full['obs_iop']);t=np.asarray(full['obs_t'])
  row={'boundary':boundary,'model':key,'converged':d['converged']}
  for label,mask in [('all',np.ones(len(t),bool)),('early',t<=30),('late',t>=180)]:row['rmse_'+label]=float(np.sqrt(np.mean((mu[mask]-obs[mask])**2)))
  row.update({k:d[k] for k in ['max_rhat','min_ess_bulk','min_ess_tail','divergences','tree_depth_hits']})
  metrics.append(row);pd.DataFrame(metrics).to_csv(O/'BOUNDARY_MODEL_COMPARISON.csv',index=False)
  az.summary(idat,hdi_prob=.9,round_to='none').to_csv(w.O/(key+'_posterior_summary.csv'))
  del idat;gc.collect()
for bi,boundary in enumerate(['S0','S1']):
 mm.BOUNDARY=boundary;w.O=O/'results'/boundary
 # LOO / LOSO are mandatory; persist at each step for resume.
 for key in KEYS:
  idat=az.from_netcdf(w.O/(key+'_full.nc'))
  loo=w.precise_loo(key,idat,full);del idat;gc.collect()
  los=w.loso(key,full)
  for row in metrics:
   if row['boundary']==boundary and row['model']==key:row.update(corrected_elpd=loo['corrected_elpd'],loso_rmse=los['rmse'],loso_mae=los['mae'],loso_coverage90=los['coverage90'])
  pd.DataFrame(metrics).to_csv(O/'BOUNDARY_MODEL_COMPARISON.csv',index=False)
 w.dump(w.O/'COMPLETED.json',{'status':'P0_mean_fits_and_cv_complete'})
w.dump(O/'results/P0_COMPUTE_COMPLETED.json',{'status':'six_mean_models_and_predictive_comparisons_complete','variance_recalibration':'pending'})
