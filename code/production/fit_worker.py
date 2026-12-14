import os
os.environ['XLA_FLAGS']='--xla_force_host_platform_device_count=4';os.environ['OMP_NUM_THREADS']='4';os.environ['MPLBACKEND']='Agg';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,json,time,gc,hashlib,shutil,argparse
from pathlib import Path
O=Path(__file__).resolve().parents[1];ROOT=O.parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(O/'code'))
import numpy as np,pandas as pd,arviz as az,jax,numpyro
from numpyro.infer import MCMC,NUTS,init_to_median
from numpyro import handlers
from src.prepare_gate2b_inputs import prepare_gate2b_data
import mmc_models as mm,held_predictions as hp
jax.config.update('jax_enable_x64',True);numpyro.set_host_device_count(4)
p=argparse.ArgumentParser();p.add_argument('--branch',required=True);p.add_argument('--boundary',required=True);p.add_argument('--key',required=True);p.add_argument('--held',default='FULL');a=p.parse_args();mm.BOUNDARY=hp.BOUNDARY=a.boundary
D=O/'results'/a.branch/a.boundary;D.mkdir(parents=True,exist_ok=True);tag=a.key+'_'+a.held;dest=D/tag
cfg={"transient":(mm.model_m1c_transient,{'enable_peri_stent_leak':True}),'static':(mm.model_m1c,{}),'ablation':(mm.model_m1c,{'equal_shunt_ablation':True})};model,kw=cfg[a.key]
def dump(p,d):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False));tmp.replace(p)
exclude=['SHEYBANI_2023_36972738'] if a.branch=='M3_NO_MMC' else []
full=prepare_gate2b_data(master_csv=O/'data/H0_frozen_master.csv',exclude_studies=exclude,write_audit=False)
assert (full['n_studies'],full['n_arms'],full['n_obs'])==((9,17,100) if a.branch=='M2' else (8,15,90))
assert int(full['arm_meta'].sample_size_baseline.sum())==(1648 if a.branch=='M2' else 1509)
data=full if a.held=='FULL' else prepare_gate2b_data(master_csv=O/'data/H0_frozen_master.csv',exclude_studies=exclude+[a.held],write_audit=False)
# Avoid even evaluating unverified concentrations in the model. Removing coefficients is structural, not a missing=zero exposure assumption.
import jax.numpy as jnp
data['mmc_arm']=jnp.zeros(data['n_arms']);data['is_inj_arm']=jnp.zeros(data['n_arms'])
trace=handlers.trace(handlers.seed(model,0)).get_trace(data,**kw);assert 'gamma_r_mmc' not in trace and 'eta_r_inj' not in trace
seed=730000+int(hashlib.sha256((a.branch+a.boundary+a.key+a.held).encode()).hexdigest()[:7],16)%1000000
accepted=dest.with_suffix('.json');nc=dest.with_suffix('.nc');idat=None
if accepted.exists() and nc.exists() and json.loads(accepted.read_text()).get('converged'):idat=az.from_netcdf(nc)
else:
 for attempt,(n,ta) in enumerate([(2000,.97),(4000,.99),(6000,.995)]):
  ap=D/(tag+f'_attempt{attempt}');jp=ap.with_suffix('.json');npth=ap.with_suffix('.nc')
  if jp.exists() and npth.exists():
   diag=json.loads(jp.read_text())
   if diag.get('converged'):shutil.copyfile(npth,nc);dump(accepted,diag);idat=az.from_netcdf(nc);break
   continue
  started=time.time();print('START',tag,attempt,flush=True)
  warm=max(2000 if a.held=='FULL' else 1500,n//2)
  m=MCMC(NUTS(model,target_accept_prob=ta,max_tree_depth=12,init_strategy=init_to_median(num_samples=25)),num_warmup=warm,num_samples=n,num_chains=4,chain_method='parallel',progress_bar=False)
  m.run(jax.random.PRNGKey(seed+17*attempt),data,**kw,extra_fields=('energy','num_steps','accept_prob'))
  idat=az.from_numpyro(m);names=[v for v in idat.posterior.data_vars if v!='mu_iop'];s=az.summary(idat,var_names=names,round_to='none',hdi_prob=.9)
  bfmi=np.asarray(az.bfmi(idat));finite=bool(np.isfinite(s[['r_hat','ess_bulk','ess_tail']]).all().all())
  diag=dict(branch=a.branch,boundary=a.boundary,model=a.key,held=a.held,attempt=attempt,chains=4,draws_per_chain=n,warmup=warm,target_accept=ta,max_tree_depth=12,seed=seed+17*attempt,seconds=time.time()-started,max_rhat=float(s.r_hat.max()),min_bulk=float(s.ess_bulk.min()),min_tail=float(s.ess_tail.min()),min_bfmi=float(bfmi.min()),bfmi=bfmi.tolist(),divergences=int(idat.sample_stats.diverging.sum()),depth_hits=int((idat.sample_stats.n_steps>=4095).sum()),finite=finite,worst_rhat=s.r_hat.idxmax(),worst_bulk=s.ess_bulk.idxmin(),worst_tail=s.ess_tail.idxmin(),n_obs=data['n_obs'],n_studies=data['n_studies'],n_arms=data['n_arms'])
  diag['converged']=bool(finite and diag['max_rhat']<=1.01 and min(diag['min_bulk'],diag['min_tail'])>=400 and diag['min_bfmi']>=.3 and diag['divergences']==0 and diag['depth_hits']==0)
  idat.to_netcdf(npth);s.to_csv(D/(tag+f'_attempt{attempt}_components.csv'));dump(jp,diag);print('DONE',diag,flush=True)
  del m;gc.collect()
  if diag['converged']:shutil.copyfile(npth,nc);dump(accepted,diag);break
  del idat;idat=None;gc.collect()
if idat is None:raise RuntimeError('Unqualified after all retained attempts: '+tag)
if a.held=='FULL':
 mu=idat.posterior.mu_iop.values.reshape(-1,full['n_obs']).mean(0);obs=np.asarray(full['obs_iop']);times=np.asarray(full['obs_t']);metrics={}
 for name,mask in [('all',np.ones(len(obs),bool)),('early_le30',times<=30),('late_ge180',times>=180)]:metrics[name]={'n':int(mask.sum()),'rmse':float(np.sqrt(np.mean((mu[mask]-obs[mask])**2))),'mae':float(np.mean(np.abs(mu[mask]-obs[mask])))}
 dump(D/(tag+'_training.json'),metrics)
 az.summary(idat,hdi_prob=.9,round_to='none').to_csv(D/(tag+'_posterior_summary.csv'))
else:
 rows,joint=hp.held_study_predictions(a.key,idat,full,a.held,seed+991)
 for row in rows:
  orig=full['post_df'].loc[row['index']];row.update(day=float(orig.time_day),arm=orig.arm_id,procedure=orig.procedure)
 dump(D/(tag+'_prediction.json'),{'branch':a.branch,'boundary':a.boundary,'model':a.key,'study':a.held,'joint_lpd':joint,'rows':rows,'new_study_random_effect':'one per posterior draw shared across all arms/visits','new_arm_random_effects':'shared across each arm visits'})
print('COMPLETE',a.branch,a.boundary,tag,flush=True)
