from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import pandas as pd,numpy as np,json
F=Path(__file__).resolve().parents[1];D=F/'data';OUT=F
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42,'axes.linewidth':.65,'lines.linewidth':1.4})
blue='#2469A0';teal='#168B83';red='#BA5B50';gray='#747C86';cols={'XEN45':blue,'XEN63':teal,'PreserFlo':red}
def save(fig,name):
 for ext in ['svg','pdf','png']:fig.savefig(OUT/(name+'.'+ext),dpi=600,facecolor='white',bbox_inches='tight',pad_inches=.08)
 plt.close(fig)
def panel(ax,l,title):ax.set_title(l+'  '+title,loc='left',fontweight='bold',pad=8)
def ribbon(ax,z,color,label=None,ls='-'):
 z=z.sort_values('day');ax.plot(z.day,z['median'],color=color,label=label,ls=ls);ax.fill_between(z.day,z.lo90,z.hi90,color=color,alpha=.13,lw=0)
# Figure1 deterministic current-model schematic, no fitted coefficients in artwork.
fig,axs=plt.subplots(1,2,figsize=(7.05,3.3),gridspec_kw={'width_ratios':[1.6,1]})
a=axs[0];a.set(xlim=(0,10),ylim=(0,8));a.axis('off');panel(a,'a','Current hydraulic architecture')
def box(x,y,w,h,text,c=blue):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.12',fc='white',ec=c,lw=1));a.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=7)
def arr(x,y,xx,yy):a.annotate('',xy=(xx,yy),xytext=(x,y),arrowprops=dict(arrowstyle='->',lw=1,color=gray))
box(.2,3,2,1.25,'Anterior\nchamber · P');a.text(.2,5.2,'Net inflow q(t)\n2.5 exp(−0.14 m) − 0.5',fontsize=8);arr(1.2,5,1.2,4.3)
box(3,6,2.2,.9,'Native resistance\nR_TM');arr(1.2,4.3,3,6.4);arr(5.3,6.4,8.5,6.4);a.text(6.2,6.8,'P_ev = 9 mmHg',fontsize=8)
box(3,3.1,2.4,1.25,'Lumen R_lumen\n∥ bypass G_b(t)');box(3,.8,2.4,1.1,'Trabeculectomy\nflap R_flap(t)',teal)
arr(2.3,3.6,2.7,3.6);arr(2.6,3.6,3,1.6);arr(5.5,3.7,6.1,3.7);arr(5.5,1.4,6.1,3.3)
box(6.3,3,2.2,1.25,'Bleb R_b(t)');arr(8.6,3.6,9.7,3.6);a.text(6.1,2.1,'P_sub = 2 mmHg',fontsize=8);a.text(2.7,.1,'Surgical alternatives share the downstream bleb',fontsize=7,color=gray)
a=axs[1];panel(a,'b','Native-outflow conditions');a.axis('off');a.text(0,.93,'S0 · signed linear native flow',fontweight='bold',transform=a.transAxes);a.text(0,.8,'Q_TM = (P − 9) / R_TM',transform=a.transAxes);a.text(0,.64,'S1 · nonnegative native flow',fontweight='bold',transform=a.transAxes);a.text(0,.51,'Q_TM = max[(P − 9) / R_TM, 0]',transform=a.transAxes);a.text(0,.34,'Three surgical-pathway formulations\nTransient · Static · Equal-resistance\n\nM2: all nine studies\nM3: GPS excluded',transform=a.transAxes,linespacing=1.6,va='top');fig.tight_layout();save(fig,'Figure1_architecture')
q=pd.read_csv(D/'Table2A_scores.csv');m=pd.read_csv(D/'Table2B_metrics.csv');m=m[m.stratum=='all'];cv=pd.read_csv(D/'Figure2_coverage.csv')
fig=plt.figure(figsize=(7.05,5));gs=fig.add_gridspec(2,2,width_ratios=[1.45,1],hspace=.5,wspace=.48);a=fig.add_subplot(gs[:,0]);panel(a,'a','Study-joint predictive comparisons')
for i,r in q.iterrows():
 color=blue if r.branch=='M2' else teal;a.errorbar(r.delta_ELPD,7-i,xerr=r.study_SE,fmt='o',ms=4,color=color,capsize=2);a.plot([r.delta_ELPD-r.numerical_MCSE,r.delta_ELPD+r.numerical_MCSE],[7-i]*2,color='black',lw=2)
labels=[f"{'M2' if r.branch=='M2' else 'M3'} / {r.boundary} / {r.comparison.split('_minus_')[1]}" for r in q.itertuples()];a.set_yticks(range(8),labels[::-1]);a.axvline(0,color=gray,lw=.8,ls='--');a.set_xlabel('ΔELPD: transient − comparator');a.set_xlim(-3,57);a.text(.02,-.14,'Whiskers: ±1 study SE\nBlack marks: ±1 numerical error estimate',transform=a.transAxes,fontsize=7)
a=fig.add_subplot(gs[0,1]);panel(a,'b','Conditional LOSO error');x=np.arange(4)
for j,(mod,c) in enumerate([('transient',blue),('static',gray),('ablation',red)]):
 z=m[m.model==mod].sort_values(['branch','boundary']);a.bar(x+(j-1)*.24,z.RMSE,width=.23,label=mod,color=c)
a.set_xticks(x,['M2\nS0','M2\nS1','M3\nS0','M3\nS1']);a.set_ylabel('RMSE (mmHg)');a.set_ylim(0,4.2);a.legend(frameon=False,ncol=1,loc='upper left',fontsize=6)
a=fig.add_subplot(gs[1,1]);panel(a,'c','Transient predictive coverage')
for j,(st,c) in enumerate([('all',blue),('day_1_to_30',red)]):
 z=cv[cv.stratum==st].sort_values(['branch','boundary']);a.bar(x+(j-.5)*.34,z.coverage*100,.32,color=c,label='Overall'if st=='all'else 'Days 1–30')
 for xx,r in zip(x+(j-.5)*.34,z.itertuples()):a.text(xx,r.coverage*100+2,f'{r.covered}/{r.n}',ha='center',fontsize=6,rotation=90)
a.axhline(90,color=gray,ls='--',lw=.8);a.set_ylim(0,135);a.set_yticks([0,30,60,90]);a.set_xticks(x,['M2\nS0','M2\nS1','M3\nS0','M3\nS1']);a.set_ylabel('Covered group means (%)');a.legend(frameon=False,fontsize=6,loc='upper right');save(fig,'Figure2_predictive_performance')
g=pd.read_csv(D/'M2_M3_geometry.csv');g=g[g.day<=180]
fig,axs=plt.subplots(3,2,figsize=(7.05,7.8),layout='constrained')
for a in axs.flat:a.set_xscale('log');a.set_xlim(1,180);a.set_xticks([1,7,42,180],['1','7','42','180']);a.set_xlabel('Postoperative day')
for a,typ,l,title,yl in [(axs[0,0],'Lambda','a','Dimensionless bypass strength','Λ = R_lumen G_b'),(axs[0,1],'effective_device_resistance','b','Effective device resistance','Resistance (mmHg·min/μL)'),(axs[1,0],'device_log_diameter_elasticity','c','Fixed-bypass geometry response','∂ln R_eff / ∂ln d')]:
 panel(a,l,title)
 for dev,col in cols.items():ribbon(a,g[(g.branch=='M2')&(g.boundary=='S1')&(g.row_type==typ)&(g.device==dev)],col,dev)
 a.set_ylabel(yl);a.legend(frameon=False,fontsize=6)
a=axs[1,1];panel(a,'d','XEN45 / XEN63 resistance ratio')
for branch,c,lab,ls in [('M2',blue,'M2','-'),('M3_NO_MMC',teal,'M3 (GPS excluded)','--')]:ribbon(a,g[(g.branch==branch)&(g.boundary=='S1')&(g.row_type=='effective_device_ratio_XEN45_XEN63')],c,lab,ls)
a.axhline(3.8416,color=gray,ls=':',lw=1);a.text(4,3.98,'Ideal lumen ratio 3.8416',fontsize=6);a.set_ylabel('Effective resistance ratio');a.set_ylim(1,4.3);a.legend(frameon=False,fontsize=6,loc='lower right')
for a,typ,l,title,yl in [(axs[2,0],'reference_pressure','e','Conditional whole-eye pressure','Pressure (mmHg)'),(axs[2,1],'reference_dP_dlog_diameter','f','Conditional pressure sensitivity','∂P / ∂ln d (mmHg)')]:
 panel(a,l,title)
 for b,c,ls in [('S0',gray,'--'),('S1',red,'-')]:ribbon(a,g[(g.branch=='M2')&(g.boundary==b)&(g.row_type==typ)&(g.device=='PreserFlo')],c,b,ls)
 a.set_ylabel(yl);a.legend(frameon=False,fontsize=6)
axs[2,0].axhline(9,color='black',ls=':',lw=.8);axs[2,0].text(1.2,9.25,'S1 switching pressure',fontsize=6);save(fig,'Figure3_geometry')
bm=pd.read_csv(D/'Figure4_published_benchmark.csv');fig,axs=plt.subplots(1,2,figsize=(7.05,3),gridspec_kw={'width_ratios':[1.6,1]},layout='constrained')
a=axs[0];panel(a,'a','Published component measurements');a.errorbar(bm['median'],np.arange(5),xerr=np.array([bm['median']-bm.minimum,bm.maximum-bm['median']]),fmt='o',color=blue,capsize=3,ms=4);a.set_yticks(np.arange(5),bm.configuration);a.invert_yaxis();a.set_xlim(0,42);a.set_xlabel('Resistance (mmHg·min/μL)')
a=axs[1];panel(a,'b','Bare-lumen reference');a.errorbar([1.59],[0],xerr=[[.07],[.03]],fmt='o',color=blue,capsize=4,label='Published median and range');a.axvline(1.296,color=gray,ls='--',label='Ideal reference: 1.296');a.set_xlim(1.15,1.72);a.set_ylim(-.7,.7);a.set_yticks([]);a.set_xlabel('Resistance (mmHg·min/μL)');a.legend(loc='upper left',bbox_to_anchor=(-.2,1),frameon=False,fontsize=6);a.text(.03,.18,'Aqueous-viscosity reference: 0.7185 mPa s\nFive devices; five readings/configuration\nRanges are minima–maxima, not CIs',transform=a.transAxes,fontsize=6);save(fig,'Figure4_component_benchmark')
# S1 complete paired-study contributions; actual negative contributions remain visible.
c=pd.read_csv(D/'FINAL_STUDY_CONTRIBUTION_SENSITIVITY.csv');p=c.pivot_table(index='study',columns=['branch','boundary','comparison'],values='difference');fig,a=plt.subplots(figsize=(7.05,4.5),layout='constrained');im=a.imshow(p.values,aspect='auto',cmap='RdBu',vmin=-max(abs(p.values[np.isfinite(p.values)])),vmax=max(abs(p.values[np.isfinite(p.values)])));
a.set_yticks(range(len(p)),[s.split('_')[0]for s in p.index]);a.set_xticks(range(len(p.columns)),[f"{'M2'if b=='M2'else'M3'} {bd}\nvs {co.split('_minus_')[1]}"for b,bd,co in p.columns],fontsize=6)
for i in range(len(p)):
 for j in range(len(p.columns)):
  if np.isfinite(p.iloc[i,j]):a.text(j,i,f'{p.iloc[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white'if abs(p.iloc[i,j])>9 else'black')
fig.colorbar(im,ax=a,label='Study-joint ΔELPD');a.set_title('Paired held-study contributions; blank = GPS excluded',loc='left');save(fig,'FigureS1_study_contributions')
o=pd.read_csv(D/'MMC_CORRECTED_LOSO_RESULTS.csv');z=o[(o.branch=='M2')&(o.boundary=='S1')&(o.model=='transient')];fig,axs=plt.subplots(3,3,figsize=(7.05,7.5),layout='constrained')
for a,(study,t) in zip(axs.flat,z.groupby('study')):
 for k,(arm,u) in enumerate(t.groupby('arm')):
  u=u.sort_values('day');col=[blue,red][k%2];a.plot(u.day,u.observed,'o',ms=2,color=col);a.plot(u.day,u.predicted,color=col);a.fill_between(u.day,u.lo90,u.hi90,color=col,alpha=.12)
 a.set_title(study.split('_')[0],fontsize=8,loc='left');a.set_xscale('log');ticks=[v for v in [1,7,30,90,365,730] if t.day.min()<=v<=t.day.max()];ticks=[v for v in ticks if not(v==365 and 730 in ticks and t.day.max()/t.day.min()>100)];a.xaxis.set_major_locator(FixedLocator(ticks));a.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:g}'));a.xaxis.set_minor_formatter(NullFormatter());a.set_xlabel('Day');a.set_ylabel('IOP (mmHg)')
save(fig,'FigureS2_M2_S1_held_predictions')
print('Exported 4 main and 2 supplementary figures from frozen assets; no model simulation.')
