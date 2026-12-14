"""Dense-grid release evaluation with explicit leakage and endpoint definitions.

Physical shunt equations mirror src.insilico_engine. Endpoints use visit times,
not canonical-array indices. These weekly endpoints differ from main Trial 2.
"""
from pathlib import Path
import json,math
import numpy as np
from src import insilico_engine as ie
from src.word_validation_run import O,dump
DAYS=np.array([1,7,14,21,28,35,42,90,180,365,540,730,1095],dtype=float)
def dense_arm(post,var,crn,open_day=21,leak=True,psub=2.,fixed=False,times=DAYS):
 vp=var['params'];S=post['n_draws'];t=times[None,None,:]
 sq,sr0,srm,sl,sm=[vp[x] for x in ['sigma_log_qin','sigma_log_r0','sigma_log_rmax','sigma_log_leak','sigma_meas']]
 rtm0=float(ie.compute_baseline_rtm(25.,n_med_baseline=0.))
 sigma=ie.anchor_sigma_log_rtm_exact(25.,4.5,sq,sm)
 rtm=rtm0*np.exp(sigma*crn['z_tm']-.5*sigma**2)
 q0=ie.DEFAULT_Q_IN_0*np.exp(sq*crn['z_q']-.5*sq**2)
 baseline=ie.DEFAULT_P_EV+np.maximum(q0-ie.DEFAULT_Q_U,.15)*rtm+sm*crn['z_base_meas']
 qnet=np.maximum(q0-ie.DEFAULT_Q_U,.05)[:,:,None]
 rsh=np.full_like(t,ie.hagen_poiseuille_resistance_clinical(70.,8.5)) if fixed else np.where(t<open_day,5.589439,1.352365)
 if leak:
  g=post['g_leak_pf'][:,None]*np.exp(sl*crn['z_lk']-.5*sl**2)
  tau=post['tau_leak'][:,None]*np.exp(.35*crn['z_tlk'])
  rd=1/(1/rsh+g[:,:,None]*np.exp(-t/tau[:,:,None]))
 else:rd=np.broadcast_to(rsh,(*rtm.shape,len(times)))
 dr=np.exp(post['log_delta_r_ref']-post['gamma_r_mmc']*.2+post['delta_r_PreserFlo'])
 b0=post['r_bleb_0'][:,None]*np.exp(sr0*crn['z_r0']-.5*sr0**2)
 rmax=b0+dr[:,None]*np.exp(srm*crn['z_rm']-.5*srm**2)
 if var['use_encap_mixture']:
  prob=1/(1+math.exp(-float(np.clip(vp['logit_p_encap_ref']-vp['beta_encap_mmc']*.2,-12,12))))
  rmax=np.where(crn['u_encap']<prob,b0+dr[:,None]*vp['encap_rmax_mult']*np.exp(.35*crn['z_rm']),rmax)
 k=np.exp(post['log_k_ref'])[:,None]*np.exp(.4*crn['z_k']-.5*.4**2)
 rb=rmax[:,:,None]-(rmax-b0)[:,:,None]*np.exp(-k[:,:,None]*t)
 rs=rd+rb;rt=rtm[:,:,None]
 y=(qnet*rt*rs+ie.DEFAULT_P_EV*rs+psub*rt)/(rt+rs)+sm*crn['z_meas']
 return y,baseline

def endpoints(y,base,times=DAYS):
 early=np.flatnonzero(times<=42);weekly=np.flatnonzero((times>=7)&(times<=42));late=np.flatnonzero((times>=90)&(times<=730))
 A=(y[:,:,early]<6).any(axis=2)
 B=np.zeros_like(A)
 for a,b in zip(weekly[:-1],weekly[1:]):B|=(y[:,:,a]<6)&(y[:,:,b]<6)
 out={'hyp_A_D1_D42':100*A.mean(axis=1),'hyp_B_weekly_pairs':100*B.mean(axis=1)}
 for cutoff in [18,14]:out[f'wga{cutoff}_2y']=100*((~B)&np.all((y[:,:,late]>=5.5)&(y[:,:,late]<=cutoff)&(y[:,:,late]<=.8*base[:,:,None]),axis=2)).mean(axis=1)
 return out

def run():
 import arviz as az
 sens=json.loads((O/'sensitivity.json').read_text());res=[];var=ie.load_variance_engine()
 for sc in sens:
  if sc['id']=='primary':path=Path('outputs/gate3a/best_gate3a_idata.nc')
  else:
   path=O/'sensitivity_worker'/f"sens_{sc['id']}.nc"
   if not path.exists():path=O/f"sens_{sc['id']}.nc"
  p=az.from_netcdf(path).posterior;total=p.sizes['chain']*p.sizes['draw'];idx=np.sort(np.random.default_rng(202603).choice(total,200,replace=False))
  names=['r_bleb_0','log_delta_r_ref','log_k_ref','g_leak_pf','tau_leak','gamma_r_mmc','delta_r_PreserFlo']
  post={n:p[n].values.reshape(total)[idx] for n in names};post['n_draws']=200
  crn=ie.build_paired_cohort_crn(200,500,n_t=len(DAYS),seed=40404)
  cfg={f'D{day}_{regime}':(day,regime=='leak',False) for day in [14,21,30] for regime in ['leak','ideal']};cfg['PreserFlo_leak']=(0,True,True)
  arms={};draws={};psub=sc['kwargs'].get('p_sub',2.)
  for name,(day,leak,fixed) in cfg.items():
   y,base=dense_arm(post,var,crn,day,leak,psub,fixed);v=endpoints(y,base);v['first_post_release_iop']=y[:,:,int(np.argmax(DAYS>=max(day,1)))].mean(axis=1);draws[name]=v
   arms[name]={k:dict(mean=float(a.mean()),lo90=float(np.percentile(a,5)),hi90=float(np.percentile(a,95))) for k,a in v.items()}
  contrasts={}
  for day in [14,21,30]:
   name=f'D{day}_leak';contrasts[name]={}
   for met in draws[name]:
    if met=='first_post_release_iop':continue
    diff=draws[name][met]-draws['PreserFlo_leak'][met];contrasts[name][met]=dict(mean=float(diff.mean()),lo90=float(np.percentile(diff,5)),hi90=float(np.percentile(diff,95)))
  res.append(dict(scenario=sc['id'],psub=psub,arms=arms,contrasts_vs_PreserFlo=contrasts))
  dump(O/'dense_release_progress.json',res)
 dump(O/'dense_release_sensitivity.json',dict(days=DAYS.tolist(),layerA='any IOP<6 on D1–D42',layerB='both IOP<6 on any adjacent weekly pair D7–D42',success='no dense Layer B and every M3–M24 scheduled IOP>=5.5, <=threshold, <=80% baseline',regimes=['explicit PF peri-stent leak','ideal seal'],scenarios=res,note='Definitions differ from main canonical Trial 2; compare only within the same grid and endpoint definition.'))
 print('DENSE RELEASE VALIDATION COMPLETED',flush=True)
if __name__=='__main__':run()
