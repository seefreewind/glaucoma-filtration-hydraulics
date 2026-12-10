from plot_style_bmmb import *
import pandas as pd,numpy as np,json,xarray as xr
# All held-study rows are retained; summary metrics use pooled observations.
fig,aa=canvas(6.8);out=[]
for b in COL:
 for model,offset in [('transient',-.2),('static',0),('ablation',.2)]:
  j=json.loads((R/f'results/{b}/loso_{model}.json').read_text());rr=pd.DataFrame(j['rows']);ff=pd.DataFrame(j['folds']);studies=sorted(rr.study.unique())
  for i,st in enumerate(studies):
   z=rr[rr.study==st];f=ff[ff.study==st].iloc[0];rm=np.sqrt(np.mean((z.observed-z.predicted)**2));ma=np.mean(abs(z.observed-z.predicted));co=z.covered.mean();out.append(dict(boundary=b,model=model,study=st,rmse=rm,mae=ma,coverage90=co,joint_lpd=f.joint_lpd))
   ax=aa[0,0 if b=='S0' else 1];ax.scatter(rm,i+offset,marker={'transient':'o','static':'s','ablation':'^'}[model],c={'transient':'#0072B2','static':'.5','ablation':'#009E73'}[model],s=15,label=model if i==0 else None)
   ax=aa[1,0 if b=='S0' else 1];ax.scatter(co,i+offset,marker={'transient':'o','static':'s','ablation':'^'}[model],c={'transient':'#0072B2','static':'.5','ablation':'#009E73'}[model],s=15)
for row in aa:
 for ax in row:ax.set(yticks=np.arange(9),yticklabels=[x.split('_')[0] for x in studies])
for ax,b in zip(aa[0],COL):ax.set_xlabel('Held-study RMSE (mmHg)');ax.legend(loc='lower center',bbox_to_anchor=(.5,1.04),ncol=3);ax.text(.98,1.16,b,ha='right',transform=ax.transAxes)
for ax in aa[1]:ax.set_xlabel('Coverage of 90% predictive interval');ax.axvline(.9,c='.3',ls=':')
panels(aa.ravel());save(fig,'ESM_Fig02_LOSO_Detail',pd.DataFrame(out),supp=True)
# Posterior dependence: sampled effective parameters, no structural-identifiability claim.
fig,aa=plt.subplots(1,2,figsize=(174/25.4,3.65),layout='constrained');corr=[];names=['g_leak_xen','g_leak_pf','tau_leak','delta_r_suture','tau_lysis','gamma_r_mmc']
for ax,b in zip(aa,COL):
 with xr.open_dataset(R/f'results/{b}/transient_full.nc',group='posterior') as ds:v=np.array([ds[k].values.ravel() for k in names]);cc=np.corrcoef(v)
 im=ax.imshow(cc,vmin=-1,vmax=1,cmap='RdBu_r');ax.set(xticks=range(6),xticklabels=['Gx','Gp','τb','ΔRf','τf','γ'],yticks=range(6),yticklabels=['Gx','Gp','τb','ΔRf','τf','γ']);ax.text(.98,1.02,b,ha='right',transform=ax.transAxes)
 corr.extend(dict(boundary=b,parameter1=names[i],parameter2=names[j],pearson_r=cc[i,j]) for i in range(6) for j in range(6))
fig.colorbar(im,ax=list(aa),label='Posterior Pearson correlation');panels(aa);save(fig,'ESM_Fig03_Parameter_Dependence',pd.DataFrame(corr),supp=True)
# Re-render other R2 figure data under common style, without executing historic simulators.
rob=pd.read_csv(R/'results/staged_robustness_grid.csv');fig,aa=plt.subplots(1,2,figsize=(174/25.4,4),layout='constrained')
for ax,b in zip(aa,COL):
 z=rob[(rob.boundary==b)&np.isclose(rob.R_early_ref075,5.589439)&~rob.fixed_control];p=z.pivot(index='scenario',columns='release_day',values='paired_vs_fixed_P_AB_18_mean');im=ax.imshow(p.values,aspect='auto',cmap='cividis',vmin=0,vmax=rob.paired_vs_fixed_P_AB_18_mean.max());ax.set(xticks=range(7),xticklabels=p.columns,yticks=range(len(p)),yticklabels=[{'historical_variance_fixed':'Historical variance','mu072':'μ = 0.72 mPa·s','rho05':'Visit correlation 0.5','rho09':'Visit correlation 0.9','scar075':'Remodeling × 0.75','scar150':'Remodeling × 1.50','signed_net_flow':'Signed net flow'}.get(x,x.replace('_',' ')) for x in p.index],xlabel='Release day');ax.text(.98,1.02,b,ha='right',transform=ax.transAxes)
fig.colorbar(im,ax=list(aa),label='Composite difference (pp)');panels(aa);save(fig,'ESM_Fig05_Structural_Sensitivity',rob,supp=True)
d=pd.read_csv(R/'STAGED_RELEASE_DESIGN_ATLAS.csv');common=pd.read_csv(R/'results/pareto_common_cells.csv');fig,aa=canvas(5.8)
for ax,((b,seal),z) in zip(aa.ravel(),d[(d.variance=='V2b_EncapsulationMixture')&d.seal.isin(['ideal','posterior_pf'])&~d.fixed_control].groupby(['boundary','seal'])):
 ax.scatter(z.release_day,z.R_early_ref075,c='.65',s=16,label='All grid cells');nd=z[z.pareto_nondominated];ax.scatter(nd.release_day,nd.R_early_ref075,facecolors='none',edgecolors='black',marker='s',s=40,label='Non-dominated');ax.set(xlabel='Release day',ylabel='Initial R (mmHg·min/μL)');ax.text(.98,1.02,b+' '+('posterior bypass' if seal=='posterior_pf' else 'ideal seal'),ha='right',transform=ax.transAxes)
aa[0,0].legend(loc='center right');panels(aa.ravel());save(fig,'ESM_Fig06_Design_Sets',d,supp=True);common.to_csv(O/'Figure_Data/ESM_Fig06_common_cells.csv',index=False)
# Accepted diagnostics.
d=pd.read_csv(R/'results/ALL_ACCEPTED_FIT_DIAGNOSTICS.csv');fig,aa=plt.subplots(1,3,figsize=(174/25.4,3),layout='constrained')
for b in COL:
 z=d[d.boundary==b]
 for ax,k in zip(aa,['max_rhat','min_bulk','min_tail']):ax.scatter(np.arange(len(z)),z[k],c=COL[b],marker=MARK[b],s=9,label=b)
for ax,k,cut in zip(aa,['Maximum R̂','Minimum bulk ESS','Minimum tail ESS'],[1.01,400,400]):ax.axhline(cut,c='.3',ls=':');ax.set(xlabel='Accepted fit',ylabel=k)
aa[0].legend();panels(aa);save(fig,'ESM_Fig07_Diagnostics',d,supp=True)
d=pd.read_csv(R/'results/month60_recalibrated_predictions.csv');fig,ax=plt.subplots(figsize=(84/25.4,3),layout='constrained')
for j,b in enumerate(COL):
 z=d[(d.boundary==b)&(d.model=='transient')];ax.scatter(np.arange(2)+(j-.5)*.1,z.predicted,c=COL[b],marker=MARK[b],label=b)
ax.scatter(range(2),z.observed,c='black',marker='x',label='Observed');ax.set(xticks=[0,1],xticklabels=['PreserFlo','Trab'],ylabel='Month-60 IOP (mmHg)');ax.legend();save(fig,'ESM_Fig08_Temporal_Extrapolation',d,supp=True)
print('Supplementary exports completed',flush=True)
