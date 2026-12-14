import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm
from src.physics import DEFAULT_P_EV,DEFAULT_Q_IN_0,DEFAULT_Q_U,get_device_resistance
BOUNDARY="S0"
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
  if BOUNDARY=='S1':mu=np.where(full['p_sub']+q*rs<9.,full['p_sub']+q*rs,mu)
  sd=np.sqrt(float(row.iop_se)**2+f('sigma_res')**2);yp=mu+rng.normal(size=S)*sd
  lo,hi=np.percentile(yp,[5,95]);obs=float(row.iop_mean);ll=norm.logpdf(obs,mu,sd);lls.append(ll)
  out.append(dict(index=int(i),study=sid,observed=obs,predicted=float(mu.mean()),lo90=float(lo),hi90=float(hi),covered=bool(lo<=obs<=hi),lpd=float(logsumexp(ll)-np.log(S))))
 return out,float(logsumexp(np.sum(lls,axis=0))-np.log(S))
