import os
os.environ['XLA_FLAGS']='--xla_force_host_platform_device_count=4';os.environ['OMP_NUM_THREADS']='4';os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import sys,json,argparse,time
import numpy as np,arviz as az,jax,jax.numpy as jnp,numpyro
from numpyro.infer import MCMC,NUTS,init_to_median
from numpyro.primitives import Messenger
from numpyro import handlers
from numpyro.infer.util import log_density
O=Path(__file__).resolve().parents[1];P=O.parent/'BMMB_MMC_Covariate_Provenance_and_Robustness';ROOT=O.parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(P/'code'))
from src.prepare_gate2b_inputs import prepare_gate2b_data
import mmc_models as mm
jax.config.update('jax_enable_x64',True);numpyro.set_host_device_count(4)
p=argparse.ArgumentParser();p.add_argument('--branch');p.add_argument('--boundary');p.add_argument('--model');p.add_argument('--lam',type=float);a=p.parse_args();mm.BOUNDARY=a.boundary
full=prepare_gate2b_data(master_csv=P/'data/H0_frozen_master.csv',exclude_studies=['SHEYBANI_2023_36972738'] if a.branch=='M3_NO_MMC' else [],write_audit=False);full['mmc_arm']=jnp.zeros(full['n_arms']);full['is_inj_arm']=jnp.zeros(full['n_arms']);mask=full['post_df'].study_id.eq('MAHESHWARI_2024_37968512').to_numpy();weights=jnp.array(np.where(mask,a.lam,1.))
fun,kw={'transient':(mm.model_m1c_transient,{'enable_peri_stent_leak':True}),'static':(mm.model_m1c,{}),'ablation':(mm.model_m1c,{'equal_shunt_ablation':True})}[a.model]
class Weighted(Messenger):
 def process_message(self,msg):
  if msg['type']=='sample' and msg['name']=='obs_iop':msg['scale']=weights*(msg.get('scale') if msg.get('scale') is not None else 1.)
def model(data):
 with Weighted():return fun(data,**kw)
D=O/'results/tempered'/a.branch/a.boundary/a.model;D.mkdir(parents=True,exist_ok=True);base=D/str(a.lam)
if base.with_suffix('.json').exists():raise RuntimeError('No automatic overwriting or retry of intermediate fit')
# Decimal lambda paths must retain literal suffix, not Path.with_suffix stripping .25.
name=str(base)
if Path(name+'.json').exists():raise RuntimeError('Intermediate already exists')
fi=az.from_netcdf(P/'results'/a.branch/a.boundary/(a.model+'_FULL.nc'));tr=handlers.trace(handlers.seed(fun,0)).get_trace(full,**kw);names=[n for n,v in tr.items() if v['type']=='sample' and not v.get('is_observed',False)];pars={n:jnp.asarray(fi.posterior[n].values[0,0]) for n in names};lj,_=log_density(fun,(full,),kw,pars);lw,_=log_density(model,(full,),{},pars)
ell=np.sum(-.5*np.log(2*np.pi*(np.asarray(full['obs_se'])[mask]**2+float(fi.posterior.sigma_res.values[0,0])**2))-.5*(np.asarray(full['obs_iop'])[mask]-fi.posterior.mu_iop.values[0,0,mask])**2/(np.asarray(full['obs_se'])[mask]**2+float(fi.posterior.sigma_res.values[0,0])**2));err=abs(float(lw-lj)-(a.lam-1)*ell);assert err<1e-7;fi.close()
import hashlib
seed=5100000+int(hashlib.sha256((a.branch+a.boundary+a.model+str(a.lam)).encode()).hexdigest()[:7],16)%1000000;t=time.time();m=MCMC(NUTS(model,target_accept_prob=.995,max_tree_depth=12,init_strategy=init_to_median(num_samples=25)),num_warmup=3000,num_samples=6000,num_chains=4,chain_method='parallel',progress_bar=False);m.run(jax.random.PRNGKey(seed),full,extra_fields=('energy','num_steps'));idat=az.from_numpyro(m);summ=az.summary(idat,var_names=[v for v in idat.posterior if v!='mu_iop'],round_to='none');bf=np.asarray(az.bfmi(idat));diag=dict(branch=a.branch,boundary=a.boundary,model=a.model,lam=a.lam,seed=seed,chains=4,draws=6000,warmup=3000,seconds=time.time()-t,max_rhat=float(summ.r_hat.max()),min_bulk=float(summ.ess_bulk.min()),min_tail=float(summ.ess_tail.min()),min_bfmi=float(bf.min()),divergences=int(idat.sample_stats.diverging.sum()),depth_hits=int((idat.sample_stats.n_steps>=4095).sum()),log_joint_scaling_error=err)
diag['qualified']=bool(np.isfinite(summ[['r_hat','ess_bulk','ess_tail']]).all().all() and diag['max_rhat']<=1.01 and min(diag['min_bulk'],diag['min_tail'])>=400 and diag['min_bfmi']>=.3 and diag['divergences']==0 and diag['depth_hits']==0)
idat.to_netcdf(name+'.nc');summ.to_csv(name+'_components.csv');Path(name+'.json').write_text(json.dumps(diag,indent=2));print(diag,flush=True)
