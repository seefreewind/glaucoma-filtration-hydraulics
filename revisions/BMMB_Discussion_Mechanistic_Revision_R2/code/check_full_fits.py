import os,sys,json
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
O=Path('revisions/BMMB_Discussion_Mechanistic_Revision_R2')
import numpy as np,pandas as pd,arviz as az,jax
jax.config.update('jax_enable_x64',True)
from src.prepare_gate2b_inputs import prepare_gate2b_data
from src.physics import get_device_resistance,compute_baseline_rtm
D=prepare_gate2b_data();ai=np.asarray(D['obs_arm_idx']);t=np.asarray(D['obs_t']);proc=np.asarray(D['proc_idx_arm'])[ai];q=2.5*np.exp(-.14*np.asarray(D['obs_meds']))-.5;rt=np.asarray(D['r_tm_arm'])[ai]
rows=[];m60=[]
for b in ['S0','S1']:
 for key in ['transient','static','ablation']:
  path=O/'results'/b/(key+'_full.nc')
  if not path.exists():continue
  p=az.from_netcdf(path).posterior;S=p.sizes['chain']*p.sizes['draw']
  def f(n,default=None):
   if n not in p:return np.full(S,default)
   a=p[n].values;return a.reshape((S,)+a.shape[2:])
  rb=f('r_max_arm')[:,ai]-(f('r_max_arm')[:,ai]-f('r_bleb_0')[:,None])*np.exp(-f('k_arm')[:,ai]*t)
  rd=np.zeros_like(rb)
  rd[:,proc==0]=(f('r_flap_inf')[:,None]+f('delta_r_suture')[:,None]*np.exp(-t[proc==0]/f('tau_lysis')[:,None])) if key=='transient' else f('r_flap_trab')[:,None]
  for idx,name in [(1,'PreserFlo'),(2,'XEN45'),(3,'XEN63')]:
   mask=proc==idx
   if key=='ablation':rd[:,mask]=f('r_migs_equal')[:,None]
   elif key=='static':rd[:,mask]=get_device_resistance(name)
   else:rd[:,mask]=1/(1/get_device_resistance(name)+f('g_leak_pf' if idx==1 else 'g_leak_xen')[:,None]*np.exp(-t[mask]/f('tau_leak')[:,None]))
  rs=rd+rb;mu=(q*rt*rs+9*rs+2*rt)/(rt+rs)
  if b=='S1':mu=np.where(2+q*rs<9,2+q*rs,mu)
  stored=f('mu_iop');err=float(np.max(abs(mu-stored)));assert err<1e-9,(b,key,err)
  names=[n for n in p.data_vars if n!='mu_iop'];summ=az.summary(p,var_names=names,round_to='none',hdi_prob=.9);summ.to_csv(O/'results'/b/(key+'_all_component_diagnostics.csv'))
  check={'boundary':b,'model':key,'mu_reconstruction_max_error':err,'all_component_max_rhat':float(summ.r_hat.max()),'all_component_min_bulk':float(summ.ess_bulk.min()),'all_component_min_tail':float(summ.ess_tail.min())};check['all_component_pass']=bool(check['all_component_max_rhat']<=1.01 and check['all_component_min_bulk']>=400 and check['all_component_min_tail']>=400);rows.append(check)
  # Conditional temporal extrapolation with true model-specific device term.
  ext=pd.read_csv('data/real/external_validation_longterm_m60.csv');armmap={aid:i for i,aid in enumerate(D['arm_ids'])}
  for _,r in ext.iterrows():
   i=armmap[str(r.linked_training_arm_id)];tt=float(r.time_day);qq=2.5*np.exp(-.14*float(r.meds_m60_mean))-.5;rtt=compute_baseline_rtm(float(r.baseline_iop_mean),n_med_baseline=float(r.baseline_meds_mean));rbb=f('r_max_arm')[:,i]-(f('r_max_arm')[:,i]-f('r_bleb_0'))*np.exp(-f('k_arm')[:,i]*tt)
   if r.procedure=='Trab':rdd=f('r_flap_inf')+f('delta_r_suture')*np.exp(-tt/f('tau_lysis')) if key=='transient' else f('r_flap_trab')
   elif key=='ablation':rdd=f('r_migs_equal')
   elif key=='static':rdd=get_device_resistance(str(r.procedure))
   else:rdd=1/(1/get_device_resistance(str(r.procedure))+f('g_leak_pf')*np.exp(-tt/f('tau_leak')))
   rss=rdd+rbb;pred=(qq*rtt*rss+9*rss+2*rtt)/(rtt+rss)
   if b=='S1':pred=np.where(2+qq*rss<9,2+qq*rss,pred)
   m60.append({'boundary':b,'model':key,'arm':str(r.arm_id),'observed':float(r.iop_m60_mean),'predicted':float(pred.mean()),'absolute_error':abs(float(pred.mean())-float(r.iop_m60_mean))})
pd.DataFrame(rows).to_csv(O/'results/full_model_independent_checks.csv',index=False);pd.DataFrame(m60).to_csv(O/'results/month60_recalibrated_predictions.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(m60).to_string(index=False))
