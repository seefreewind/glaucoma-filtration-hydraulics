from plot_style_bmmb import *
import pandas as pd,numpy as np,json,xarray as xr,sys,re
sys.path.insert(0,str(Path.cwd()))
from src.prepare_gate2b_inputs import prepare_gate2b_data
raw=pd.read_csv('data/real/rct_longitudinal_master.csv');obs=prepare_gate2b_data(write_audit=False)['post_df'].reset_index(drop=True)
# R2 likelihood order is verified against the stored full-model mu and LOSO index mapping below.
rows=json.loads((R/'results/S1/loso_transient.json').read_text())['rows'];assert all(np.isclose(obs.iloc[r['index']].iop_mean,r['observed']) for r in rows),'Likelihood order differs; stop rather than relabel predictions.'
selected=[]
for proc in ['XEN45','XEN63','PreserFlo','Trab']:
 z=obs[obs.procedure==proc];rank=z.groupby('arm_id').agg(n=('time_day','size'),span=('time_day',lambda x:x.max()-x.min())).reset_index().sort_values(['n','span','arm_id'],ascending=[False,False,True]);selected.append(rank.iloc[0].arm_id)
(O/'Figure_Data/representative_arm_selection.json').write_text(json.dumps({'rule':'maximize number of postoperative visits, then time span, then lexicographic arm ID; evaluated without predictions','arms':selected},indent=2))
pred={}
for model in ['static','transient']:
 with xr.open_dataset(R/f'results/S1/{model}_full.nc',group='posterior') as ds:
  v=ds.mu_iop.values.reshape(-1,len(obs));pred[model]=(v.mean(0),np.quantile(v,[.05,.95],axis=0))
trajectory=obs[['study_id','arm_id','procedure','time_day','iop_mean','iop_sd','n_at_timepoint']].copy()
for model,(mn,qq) in pred.items():trajectory[model+'_mean']=mn;trajectory[model+'_lo90']=qq[0];trajectory[model+'_hi90']=qq[1]
trajectory.to_csv(O/'Figure_Data/all17_fitted_trajectories.csv',index=False)
def trajectory_panel(a,arm):
 z=trajectory[trajectory.arm_id==arm].sort_values('time_day');a.errorbar(z.time_day,z.iop_mean,yerr=z.iop_sd/np.sqrt(z.n_at_timepoint),fmt='o',c='black',ms=3,capsize=2,label='Observed ± SE')
 for model,col,ls in [('static','.5','--'),('transient',COL['S1'],'-')]:a.plot(z.time_day,z[model+'_mean'],c=col,ls=ls,label=model.capitalize());a.fill_between(z.time_day,z[model+'_lo90'],z[model+'_hi90'],color=col,alpha=.18)
 a.set_xscale('symlog',linthresh=7);a.set(xlabel='Postoperative day',ylabel='IOP (mmHg)');sid=str(z.study_id.iloc[0]).split('_');armtag=str(sorted(trajectory.loc[trajectory.study_id==z.study_id.iloc[0],'arm_id'].unique()).index(arm)+1);a.set_title(sid[0].title()+' '+sid[1]+'\n'+str(z.procedure.iloc[0])+' · arm '+armtag,fontsize=8,pad=2)
fig=plt.figure(figsize=(174/25.4,8.9),layout='constrained');gs=fig.add_gridspec(3,2,height_ratios=[1,1.5,.9]);a=fig.add_subplot(gs[0,0]);b=fig.add_subplot(gs[0,1]);delta=pd.read_csv(R/'results/matched_predictive_differences.csv');print(delta.columns.tolist(),flush=True)
# Keep field-name discovery explicit: no manuscript values are substituted.
print(delta.to_dict('records'),flush=True)
for j,bd in enumerate(COL):
 z=delta[delta.boundary==bd]
 for i,(_,r) in enumerate(z.iterrows()):a.errorbar(r.delta_elpd,i+(j-.5)*.15,xerr=r.observation_se,fmt=MARK[bd],c=COL[bd],capsize=3,label=bd if i==0 else None)
a.axvline(0,c='.3',lw=.8);a.set(yticks=[0,1],yticklabels=['vs static','vs equal R'],xlabel='Corrected paired ΔELPD ± 1 SE');a.legend()
folds=[]
for j,model in enumerate(['transient','static','ablation']):
 for k,bd in enumerate(COL):
  q=json.loads((R/f'results/{bd}/loso_{model}.json').read_text());f=pd.DataFrame(q['folds']);b.scatter(np.full(len(f),j)+(k-.5)*.15,f.rmse,s=10,facecolors='none',edgecolors=COL[bd],marker=MARK[bd]);b.scatter(j+(k-.5)*.15,q['rmse'],c=COL[bd],marker=MARK[bd],s=45);f['boundary']=bd;f['model']=model;folds.append(f)
b.set(xticks=[0,1,2],xticklabels=['Transient','Static','Equal R'],ylabel='Held-study RMSE (mmHg)');b.text(.03,.97,'Open: 9 studies\nFilled: pooled observations',va='top',transform=b.transAxes)
sub=gs[1,:].subgridspec(2,2);axes=[]
for i,arm in enumerate(selected):ax=fig.add_subplot(sub[i//2,i%2]);trajectory_panel(ax,arm);axes.append(ax)
axes[0].legend(fontsize=8,loc='lower right');a.text(-.15,1.05,'a',transform=a.transAxes,fontweight='bold',fontsize=11);b.text(-.15,1.05,'b',transform=b.transAxes,fontweight='bold',fontsize=11);axes[0].text(-.15,1.05,'c',transform=axes[0].transAxes,fontweight='bold',fontsize=11)
c=fig.add_subplot(gs[2,:]);comp=pd.read_csv(R/'BOUNDARY_MODEL_COMPARISON.csv')
for j,(bd,z) in enumerate(comp.groupby('boundary')):
 for i,metric in enumerate(['rmse_early','rmse_late']):
  zz=z.set_index('model').loc[['transient','static','ablation']];c.scatter(np.arange(3)+i*4+(j-.5)*.14,zz[metric],c=COL[bd],marker=MARK[bd],label=bd if i==0 else None)
c.set(xticks=[0,1,2,4,5,6],xticklabels=['Transient','Static','Equal R']*2,ylabel='Fitted RMSE (mmHg)');c.text(.2,1.03,'Early ≤30 days',transform=c.transAxes);c.text(.7,1.03,'Late ≥180 days',transform=c.transAxes);c.legend();c.text(-.07,1.05,'d',transform=c.transAxes,fontweight='bold',fontsize=11);save(fig,'Figure_02_Predictive_Performance',delta)
pd.concat(folds).to_csv(O/'Figure_Data/LOSO_fold_metrics.csv',index=False)
for page in range(2):
 fig,axs=plt.subplots(3,3,figsize=(174/25.4,8.7),layout='constrained')
 arms=obs.arm_id.unique()[page*9:(page+1)*9]
 for ax,arm in zip(axs.ravel(),arms):trajectory_panel(ax,arm)
 for ax in axs.ravel()[len(arms):]:ax.axis('off')
 save(fig,'ESM_Fig01'+chr(97+page)+'_All_Arms',trajectory[trajectory.arm_id.isin(arms)],supp=True)
