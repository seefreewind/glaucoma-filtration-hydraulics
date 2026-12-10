"""R2 matched-seal latent trajectories; endpoints defined by actual visit times."""
import sys,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from src.insilico_engine import build_paired_cohort_crn
from src.physics import hagen_poiseuille_resistance_clinical,compute_baseline_rtm
from src.virtual_patient_calibrator_v2 import anchor_sigma_log_rtm_exact
RELEASE_DAYS=[7,14,21,28,30,35,42]
R_EARLY=sorted([x*.75/.7185 for x in [3.88,6.35,7.42,10.99,11.79,22.75,37.55,38.41]]+[5.589439])
VISITS=np.array([1,7,14,21,28,35,42,90,180,365,540,730],float)
# All arms share union mesh. Exact release left/right limits are extra diagnostic evaluations.
TIMES=np.unique(np.r_[np.arange(1,43,dtype=float),np.array(RELEASE_DAYS)-1e-5,np.array(RELEASE_DAYS)+1e-5,VISITS])
def load_post(path,S=200,selection_seed=202603):
 import arviz as az
 p=az.from_netcdf(path).posterior;total=p.sizes['chain']*p.sizes['draw'];idx=np.sort(np.random.default_rng(selection_seed).choice(total,S,replace=False));names=['r_bleb_0','log_delta_r_ref','log_k_ref','g_leak_pf','tau_leak','gamma_r_mmc','delta_r_PreserFlo']
 return {n:p[n].values.reshape(total)[idx] for n in names}
def cohort(post,var,N=500,seed=880031,rho=0.):
 S=len(post['r_bleb_0']);crn=build_paired_cohort_crn(S,N,n_t=len(VISITS),seed=seed)
 if rho:
  z=crn['z_meas'].copy()
  for i in range(1,len(VISITS)):z[:,:,i]=rho*z[:,:,i-1]+math.sqrt(1-rho*rho)*z[:,:,i]
  crn['z_meas']=z
 vp=var['params'];sq=vp['sigma_log_qin'];sm=vp['sigma_meas'];sigma=anchor_sigma_log_rtm_exact(25.,4.5,sq,sm)
 rt=compute_baseline_rtm(25.,n_med_baseline=0.)*np.exp(sigma*crn['z_tm']-.5*sigma*sigma)
 q0=2.5*np.exp(sq*crn['z_q']-.5*sq*sq);q=q0-.5
 base=9+np.maximum(q,.15)*rt+sm*crn['z_base_meas']
 g=post['g_leak_pf'][:,None]*np.exp(vp['sigma_log_leak']*crn['z_lk']-.5*vp['sigma_log_leak']**2)
 tau=post['tau_leak'][:,None]*np.exp(.35*crn['z_tlk'])
 b0=post['r_bleb_0'][:,None]*np.exp(vp['sigma_log_r0']*crn['z_r0']-.5*vp['sigma_log_r0']**2)
 dr=np.exp(post['log_delta_r_ref']-.2*post['gamma_r_mmc']+post['delta_r_PreserFlo'])[:,None]
 rm=b0+dr*np.exp(vp['sigma_log_rmax']*crn['z_rm']-.5*vp['sigma_log_rmax']**2)
 if var['use_encap_mixture']:
  prob=1/(1+math.exp(-float(np.clip(vp['logit_p_encap_ref']-.2*vp['beta_encap_mmc'],-12,12))))
  rm=np.where(crn['u_encap']<prob,b0+dr*vp['encap_rmax_mult']*np.exp(.35*crn['z_rm']),rm)
 k=np.exp(post['log_k_ref'])[:,None]*np.exp(.4*crn['z_k']-.5*.4**2)
 return dict(rt=rt,q=q,base=base,g=g,tau=tau,b0=b0,rm=rm,k=k,z_meas=crn['z_meas'],sigma_meas=sm,floored_post_pct=float(100*np.mean(q<.05)),floored_baseline_pct=float(100*np.mean(q<.15)))
def pressure(c,times,rearly,day,seal=1.,mu=.75,scar=1.,boundary='S0',floor=True,left_limit=False):
 t=np.asarray(times)[None,None,:];late=hagen_poiseuille_resistance_clinical(70.,8.5,viscosity_mpa_s=mu)
 # R_early reference anchors normalized to .75; viscosity sensitivity preserves nominal geometry.
 r=np.where(t<(day+1e-12 if left_limit else day),rearly*mu/.75,late)
 rd=1/(1/r+seal*c['g'][:,:,None]*np.exp(-t/c['tau'][:,:,None]))
 rb=c['b0'][:,:,None]+scar*(c['rm']-c['b0'])[:,:,None]*(1-np.exp(-c['k'][:,:,None]*t))
 rs=rd+rb;rt=c['rt'][:,:,None];q=(np.maximum(c['q'],.05) if floor else c['q'])[:,:,None]
 p=(q*rt*rs+9*rs+2*rt)/(rt+rs)
 if boundary=='S1':p=np.where(2+q*rs<9,2+q*rs,p)
 if not np.isfinite(p).all():raise ValueError('Nonfinite pressure')
 return p

def metrics(c,rearly,day,seal=1.,mu=.75,scar=1.,boundary='S0',floor=True,raw=False):
 kw=dict(seal=seal,mu=mu,scar=scar,boundary=boundary,floor=floor)
 # Integration split at release with separately evaluated left/right limits, avoids smoothing discontinuity.
 d=min(max(day,1.),42.);segments=[np.unique(np.r_[np.arange(1,int(np.floor(d))+1),d]),np.unique(np.r_[d,np.arange(int(np.ceil(d)),43)])] if 1<day<=42 else [np.arange(1,43,dtype=float)]
 burden={x:np.zeros_like(c['rt']) for x in ['low','high18','high21','time_high18','time_high21']};premax=np.full_like(c['rt'],np.nan)
 for j,ts in enumerate(segments):
  if len(ts)<2:continue
  pp=pressure(c,ts,rearly,day,**kw,left_limit=(j==0 and 1<day<=42))
  for met,val in [('low',np.maximum(6-pp,0)),('high18',np.maximum(pp-18,0)),('high21',np.maximum(pp-21,0)),('time_high18',(pp>18).astype(float)),('time_high21',(pp>21).astype(float))]:burden[met]+=np.trapezoid(val,ts,axis=2)
 if day>1:
  ts=np.unique(np.r_[np.arange(1,int(day)+1),day]);premax=pressure(c,ts,rearly,day,**kw,left_limit=True).max(2)
 else:premax=pressure(c,[1.],rearly,day,**kw)[:,:,0]
 pre_times=np.unique(np.r_[1.,np.arange(1,min(day,42.)+1),min(max(day,1.),42.)]);pre_p=pressure(c,pre_times,rearly,day,**kw,left_limit=True)
 pre_durations={f'prerelease_time_high{x}':np.trapezoid((pre_p>x).astype(float),pre_times,axis=2).mean(1) for x in [18,21]}
 union_p=pressure(c,TIMES,rearly,day,**kw);p=union_p[:,:,np.searchsorted(TIMES,VISITS)];y=p+c['sigma_meas']*c['z_meas'];early=np.flatnonzero(VISITS<=42);weekly=np.flatnonzero((VISITS>=7)&(VISITS<=42));late=np.flatnonzero((VISITS>=90)&(VISITS<=730))
 hyp=np.zeros_like(c['rt'],bool)
 for a,b in zip(weekly[:-1],weekly[1:]):hyp|=(y[:,:,a]<6)&(y[:,:,b]<6)
 A=~hyp
 out={**pre_durations,**{k:v.mean(1) for k,v in burden.items()},'prerelease_max_iop':premax.mean(1),'hyp_A':100*(y[:,:,early]<6).any(2).mean(1),'hyp_B':100*hyp.mean(1),'P_A':100*A.mean(1),'iop_2y':p[:,:,-1].mean(1),'observed_iop_2y':y[:,:,-1].mean(1),'negative_observed_pct':100*(y<0).mean((1,2))}
 for cutoff in [18,14]:
  B=np.all((y[:,:,late]>=5.5)&(y[:,:,late]<=cutoff)&(y[:,:,late]<=.8*c['base'][:,:,None]),axis=2)
  out.update({f'P_B_{cutoff}':100*B.mean(1),f'P_AB_{cutoff}':100*(A&B).mean(1),f'P_ABc_{cutoff}':100*(A&~B).mean(1),f'P_AcB_{cutoff}':100*(~A&B).mean(1),f'P_AcBc_{cutoff}':100*(~A&~B).mean(1)})
  assert np.allclose(out[f'P_AB_{cutoff}']+out[f'P_ABc_{cutoff}']+out[f'P_AcB_{cutoff}']+out[f'P_AcBc_{cutoff}'],100)
 if day>1:
  pre=pressure(c,[day],rearly,day,**kw,left_limit=True)[:,:,0];after=pressure(c,[day],rearly,day,**kw)[:,:,0];out['release_jump']=np.mean(after-pre,axis=1)
 else:out['release_jump']=np.zeros(len(c['rt']))
 if raw:return out,{'latent':p,'observed':y,'A':A,'base':c['base']}
 return out

def summarize(v):
 a=np.asarray(v);return {'mean':float(a.mean()),'lo90':float(np.percentile(a,5)),'hi90':float(np.percentile(a,95)),'posterior_mcse_naive':float(a.std(ddof=1)/np.sqrt(len(a)))}
def pareto(frame):
 vals=frame[['low_mean','high18_mean','hyp_B_mean','P_B_18_mean','P_AB_18_mean']].to_numpy().copy();vals[:,3:]*=-1
 out=[]
 for i,v in enumerate(vals):out.append(not np.any(np.all(vals<=v,axis=1)&np.any(vals<v,axis=1)))
 return np.asarray(out)
