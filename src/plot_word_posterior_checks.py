"""Regenerate supplementary checks for the actual locked final models."""
from pathlib import Path
import json
import numpy as np,pandas as pd,arviz as az
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.prepare_gate2b_inputs import prepare_gate2b_data
from src.fix_variance_crn import _build_crn_packs,_eval_pack_crn
from src.virtual_patient_calibrator import _extract_mean_params
O=Path('outputs/word_validation_20261209')
def make(ppc_ratio,sd_ratio):
 data=prepare_gate2b_data();idat=az.from_netcdf('outputs/gate3a/best_gate3a_idata.nc');post=idat.posterior
 mu=post.mu_iop.values.reshape(-1,100);sigma=post.sigma_res.values.reshape(-1,1);se=np.asarray(data['obs_se'])[None,:]
 yrep=mu+np.random.default_rng(20261209).normal(size=mu.shape)*np.sqrt(sigma**2+se**2)
 low,high=np.percentile(yrep,[5,95],axis=0);mean=mu.mean(axis=0)
 fig,axes=plt.subplots(4,5,figsize=(15,15*ppc_ratio),layout='constrained')
 for j,ax in enumerate(axes.flat):
  if j>=17:ax.axis('off');continue
  mask=np.asarray(data['obs_arm_idx'])==j;rows=data['post_df'].loc[mask];x=rows.time_day.to_numpy();obs=rows.iop_mean.to_numpy()
  ax.fill_between(x,low[mask],high[mask],alpha=.2,color='#246383');ax.plot(x,mean[mask],color='#246383',linewidth=1)
  ax.errorbar(x,obs,yerr=rows.iop_se,fmt='o',markersize=2,color='#ad4e24',capsize=1)
  am=data['arm_meta'].iloc[j];ax.set_title(str(am.study_id).split('_')[0]+' / '+str(am.procedure),fontsize=8)
  ax.set_xscale('symlog',linthresh=7);ax.tick_params(labelsize=6);ax.set_xlabel('Day',fontsize=7);ax.set_ylabel('IOP (mmHg)',fontsize=7)
 fig.savefig(O/'SFig1_final_transient_ppc.png',dpi=300);plt.close(fig)
 packs=_build_crn_packs(_extract_mean_params(idat),data,n_sim=2000);mp=_extract_mean_params(idat);locked=json.loads(Path('outputs/gate3b/variance_engine_locked.json').read_text())
 fig,axes=plt.subplots(1,2,figsize=(12,12*sd_ratio),layout='constrained');records=[]
 for ax,key in zip(axes,['V2a_UnimodalLogNormal','V2b_EncapsulationMixture']):
  obs=[];pred=[]
  for pack in packs:
   p,_=_eval_pack_crn(pack,mp,locked[key]['params'],use_encap=locked[key]['use_encap_mixture']);obs.extend(pack['obs_sd']);pred.extend(p)
   for t,o,v in zip(pack['t_days'],pack['obs_sd'],p):records.append(dict(model=key,arm=pack['arm_id'],day=float(t),observed_sd=float(o),predicted_sd=float(v)))
  rmse=np.sqrt(np.mean((np.asarray(obs)-pred)**2));assert abs(rmse-locked[key]['sd_rmse_mmhg'])<.01
  ax.scatter(obs,pred,s=14,alpha=.7,color='#246383');limit=max(max(obs),max(pred))+1;ax.plot([0,limit],[0,limit],':',color='gray');ax.set(xlim=(0,limit),ylim=(0,limit),xlabel='Observed IOP SD (mmHg)',ylabel='Simulated IOP SD (mmHg)',title=key+f'\nReplayed RMSE = {rmse:.2f} mmHg')
 fig.savefig(O/'SFig3_locked_variance_sd.png',dpi=300);plt.close(fig);pd.DataFrame(records).to_csv(O/'locked_variance_sd_replay.csv',index=False)
