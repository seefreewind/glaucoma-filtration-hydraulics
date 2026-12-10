from pathlib import Path
import sys,json,inspect,ast,hashlib
import numpy as np,pandas as pd,arviz as az
O=Path('revisions/BMMB_R4_1_Bounded_Mean_Drift_Remediation');R=O.parent/'BMMB_Discussion_Mechanistic_Revision_R2';R4=O.parent/'BMMB_Global_Finalization_R4'
sys.path[:0]=[str(Path.cwd()),str(R/'code')]
import recalibrate_variance as v,staged_engine as e
from src.virtual_patient_calibrator import effective_r_dev_scalar
from src.physics import get_device_resistance
D=v.prepare_gate2b_data(write_audit=False)
tree=ast.parse(inspect.getsource(v._eval_pack_crn));tree.body[0].name='_capture';tree.body[0].body[-1]=ast.Return(value=ast.Call(func=ast.Name(id='locals',ctx=ast.Load()),args=[],keywords=[]));ast.fix_missing_locations(tree);exec(compile(tree,'frozen capture','exec'),v.__dict__)
rows=[];components=[];repeats=[];pair=[];sens=[];mon=[];original=[]
def solve(q,r,s,b):
 p=(q*r*s+9*s+2*r)/(r+s)
 return np.where(2+q*s<9,2+q*s,p) if b=='S1' else p
for b in ['S0','S1']:
 print('START',b,flush=True);v.BOUNDARY=b;idata=az.from_netcdf(R/f'results/{b}/transient_full.nc');mp=v._extract_mean_params(idata);packs=v._build_crn_packs(mp,D,2000);settings=json.loads((R/f'results/{b}/variance_recalibration.json').read_text());mu=idata.posterior.mu_iop.values.reshape(-1,100).mean(0)
 obs=D['post_df'].reset_index(drop=True)
 for model in ['V2a_UnimodalLogNormal','V2b_EncapsulationMixture']:
  rec=settings[model];worst=None
  for pk in packs:
   z=v._capture(pk,mp,rec['params'],rec['use_encap_mixture']);t=pk['t_days'][None,:];N=len(pk['z_q']);r=np.full((N,1),pk['r_tm_0']);q=np.broadcast_to(2.5*np.exp(-.14*pk['meds'])-.5,(N,len(pk['meds'])));rd=np.broadcast_to(effective_r_dev_scalar(pk['procedure'],pk['t_days'],mp),q.shape);b0=np.full((N,1),mp['r_bleb_0']);dr=np.full((N,1),pk['r_max']-mp['r_bleb_0']);k=np.full((N,1),pk['k']);plugin=solve(q,r,rd+b0+dr*(1-np.exp(-k*t)),b)
   for j,day in enumerate(pk['t_days']):
    ix=obs.index[(obs.arm_id==pk['arm_id'])&(obs.time_day==day)][0];lat=z['iop_phys'][:,j];yy=z['iop_raw'][:,j];diff=lat.mean()-plugin[0,j]
    rows.append(dict(boundary=b,model=model,arm=pk['arm_id'],day=day,plugin=plugin[0,j],posterior_averaged=mu[ix],virtual_plugin_latent=lat.mean(),virtual_plugin_observed=yy.mean(),clinical=obs.iloc[ix].iop_mean,latent_drift=diff,noisy_drift=yy.mean()-plugin[0,j]))
    if worst is None or abs(diff)>worst[0]:worst=(abs(diff),pk,j,plugin[0,j])
   if rec['use_encap_mixture']:
    for module in ['none','q','native','initial_bleb','increment','bypass','mixture','flap_rate','full','full_no_floor']:
     Q=q;RT=r;RD=rd;B0=b0;DR=dr;K=k
     if module in ['q','full','full_no_floor']:Q=z['q_net_t'] if module!='full_no_floor' else z['q_in0_i'][:,None]*np.exp(-.14*pk['meds'][None,:])-.5
     if module in ['native','full','full_no_floor']:RT=z['r_tm_i'][:,None]
     if module in ['initial_bleb','full','full_no_floor']:B0=z['r_b0_i'][:,None]
     if module in ['increment','full','full_no_floor']:DR=(z['r_max_i']-z['r_b0_i'])[:,None] if module!='increment' else dr*np.exp(rec['params']['sigma_log_rmax']*pk['z_rm'][:,None]-.5*rec['params']['sigma_log_rmax']**2)
     if module=='mixture':
      prob=1/(1+np.exp(-np.clip(rec['params']['logit_p_encap_ref']-rec['params']['beta_encap_mmc']*(pk['mmc_conc']-.2),-12,12)));DR=np.where(pk['u_encap'][:,None]<prob,dr*rec['params']['encap_rmax_mult']*np.exp(.35*pk['z_rm'][:,None]),dr)
     if module in ['bypass','full','full_no_floor'] and pk['procedure']!='Trab':RD=z['r_dev_t']
     if module in ['flap_rate','full','full_no_floor']:
      K=z['k_i'][:,None]
      if pk['procedure']=='Trab':RD=z['r_dev_t']
     pp=solve(Q,RT,RD+B0+DR*(1-np.exp(-K*t)),b);dif=pp.mean(0)-plugin[0]
     if module=='full':assert np.allclose(pp,z['iop_phys'])
     components.extend(dict(boundary=b,arm=pk['arm_id'],day=day,module=module,drift=x) for day,x in zip(pk['t_days'],dif))
  if rec['use_encap_mixture']:
   _,pk,j,target=worst
   for seed in [91001,91002,91003,91004,91005]:
    rng=np.random.default_rng(seed);pk2={key:(rng.normal(size=val.shape) if key.startswith('z_') else rng.random(val.shape) if key=='u_encap' else val) for key,val in pk.items()};z=v._capture(pk2,mp,rec['params'],True);repeats.append(dict(boundary=b,arm=pk['arm_id'],day=pk['t_days'][j],seed=seed,drift=z['iop_phys'][:,j].mean()-target,mcse=z['iop_phys'][:,j].std(ddof=1)/np.sqrt(2000)))
  # Original paired posterior vectors and CRNs, both variance constructions.
  post=e.load_post(R/f'results/{b}/transient_full.nc',800,202603);c=e.cohort(post,rec,500,880031)
  f,rf=e.metrics(c,1,1,boundary=b,raw=True);dd,rr=e.metrics(c,5.589439,21,boundary=b,raw=True)
  for key in ['hyp_B','P_AB_18','P_B_18','low','high18']:
   delta=dd[key]-f[key];original.append(dict(boundary=b,model=model,outcome=key,fixed=f[key].mean(),D21=dd[key].mean(),difference=delta.mean(),lo90=np.quantile(delta,.05),hi90=np.quantile(delta,.95)))
   if rec['use_encap_mixture']:
    ff=np.load(R/f'results/staged_draws/REFINED_{b}_posterior_pf_D1_S800.npz');df=np.load(R/f'results/staged_draws/REFINED_{b}_posterior_pf_D21_S800.npz');assert np.allclose(f[key],ff[key],atol=1e-10) and np.allclose(dd[key],df[key],atol=1e-10)
  # Matched no-heterogeneity reference evaluated separately for each selected posterior vector.
  cp=dict(rt=np.full((800,1),8.),q=np.full((800,1),2.),base=np.full((800,1),25.),g=post['g_leak_pf'][:,None],tau=post['tau_leak'][:,None],b0=post['r_bleb_0'][:,None],rm=(post['r_bleb_0']+np.exp(post['log_delta_r_ref']-.2*post['gamma_r_mmc']+post['delta_r_PreserFlo']))[:,None],k=np.exp(post['log_k_ref'])[:,None])
  # A separate plug-in parameter-summary comparator, not the posterior-propagated mean.
  cpp={k:val.mean(0,keepdims=True) for k,val in cp.items()};cpp['rm']=cpp['b0']+np.exp(post['log_delta_r_ref'].mean()-.2*post['gamma_r_mmc'].mean()+post['delta_r_PreserFlo'].mean());cpp['k']=np.full((1,1),np.exp(post['log_k_ref'].mean()))
  for grid,ts in [('daily',np.unique(np.r_[np.arange(1,43),21-1e-5,21+1e-5])),('visits',e.VISITS)]:
   pf=e.pressure(c,ts,1,1,boundary=b);pd21=e.pressure(c,ts,5.589439,21,boundary=b);bf=e.pressure(cp,ts,1,1,boundary=b);bd=e.pressure(cp,ts,5.589439,21,boundary=b);plugf=e.pressure(cpp,ts,1,1,boundary=b);plugd=e.pressure(cpp,ts,5.589439,21,boundary=b)
   pre=ts<21;late=ts>=21;gap=pd21-pf
   mon.append(dict(boundary=b,model=model,grid=grid,pre_violations=int((gap[:,:,pre]<-1e-12).sum()),post_mismatches=int((gap[:,:,late]!=0).sum()),min_pre_difference=gap[:,:,pre].min(),H_subset_violations=int(((~rr['A'])&rf['A']).sum()),composite_losses=int((rf['A']&(~rr['A'])).sum()),same_cohort_arrays=True))
   for j,t in enumerate(ts):
    deltaf=pf[:,:,j].mean()-bf[:,0,j].mean();deltad=pd21[:,:,j].mean()-bd[:,0,j].mean()
    pair.append(dict(boundary=b,model=model,grid=grid,day=t,fixed_virtual=pf[:,:,j].mean(),D21_virtual=pd21[:,:,j].mean(),fixed_posterior_mean_model=bf[:,0,j].mean(),D21_posterior_mean_model=bd[:,0,j].mean(),fixed_plugin=plugf[0,0,j],D21_plugin=plugd[0,0,j],delta_fixed=deltaf,delta_D21=deltad,delta_pair=deltad-deltaf,flow_floor_fraction=(c['q']<.05).mean()))
  wk=np.flatnonzero((e.VISITS>=7)&(e.VISITS<=42));late=np.flatnonzero(e.VISITS>=90)
  def Bof(y):return np.all((y[:,:,late]>=5.5)&(y[:,:,late]<=18)&(y[:,:,late]<=.8*c['base'][:,:,None]),axis=2)
  B=Bof(rf['observed']);BD=Bof(rr['observed']);assert np.array_equal(B,BD)
  def H(y,h):return ((y[:,:,wk[:-1]]<h)&(y[:,:,wk[1:]]<h)).any(2)
  baseHf=H(rf['observed'],6);baseHd=H(rr['observed'],6)
  for h in range(3,10):
   hf=H(rf['observed'],h);hd=H(rr['observed'],h);assert not np.any(hd&~hf)
   a=100*hf.mean(1);z=100*hd.mean(1);gain=100*((~hd&B).mean(1)-(~hf&B).mean(1));delta=z-a
   sens.append(dict(boundary=b,model=model,threshold=h,fixed_event=a.mean(),D21_event=z.mean(),risk_difference=delta.mean(),risk_lo90=np.quantile(delta,.05),risk_hi90=np.quantile(delta,.95),late_control=100*B.mean(),late_control_difference=0.,composite_difference=gain.mean(),composite_lo90=np.quantile(gain,.05),composite_hi90=np.quantile(gain,.95),fixed_members_changed=int((hf!=baseHf).sum()),D21_members_changed=int((hd!=baseHd).sum())))
  print('DONE',b,model,flush=True)
for name,data in [('MEAN_DRIFT_COMPARATORS',rows),('HETEROGENEITY_COMPONENT_DECOMPOSITION',components),('INDEPENDENT_MC_REPEATS',repeats),('PAIRED_MONOTONICITY_VERIFICATION',mon),('MATCHED_RELEASE_DRIFT_IMPACT',pair),('EARLY_EVENT_THRESHOLD_SENSITIVITY',sens),('COMPOSITE_EFFECT_SENSITIVITY',sens),('ORIGINAL_VS_SENSITIVITY_RESULTS',original)]:pd.DataFrame(data).to_csv(O/(name+'.csv'),index=False)
old=pd.read_csv(R4/'results/VIRTUAL_MEAN_DRIFT_BY_ARM_TIME.csv');new=pd.DataFrame(rows);merged=new.merge(old,on=['boundary','model','arm','day']);assert np.allclose(merged.latent_drift_x,merged.latent_drift_y,atol=1e-10)
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
fig,aa=plt.subplots(1,2,figsize=(10,4))
for (b,m),z in pd.DataFrame(sens).groupby(['boundary','model']):
 aa[0].plot(z.threshold,z.risk_difference,'o-',label=b+' '+m[:3]);aa[1].plot(z.threshold,z.composite_difference,'o-',label=b+' '+m[:3])
for ax,title in zip(aa,['Early event paired risk difference','Composite paired difference']):ax.set(xlabel='Stress threshold (mmHg), not clinical redefinition',ylabel='Percentage points',title=title);ax.legend();ax.axvline(6,c='gray',ls=':')
fig.tight_layout();fig.savefig(O/'figures/threshold_stress.png',dpi=200);fig.savefig(O/'figures/threshold_stress.svg');plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4))
for (b,m),z in new.groupby(['boundary','model']):ax.scatter(z.plugin,z.latent_drift,s=10,label=b+' '+m[:3],alpha=.6)
ax.axhline(0,c='gray');ax.set(xlabel='Matched plug-in mean IOP (mmHg)',ylabel='Virtual latent mean minus plug-in (mmHg)');ax.legend();fig.tight_layout();fig.savefig(O/'figures/mean_drift.png',dpi=200);plt.close(fig)
print('All computations complete',flush=True)
