from plot_style_bmmb import *
import numpy as np,pandas as pd,json
from matplotlib.patches import Rectangle
VK='V2b_EncapsulationMixture'
def network(a,trab=False):
 a.axis('off');a.set(xlim=(0,10),ylim=(-2.5,10))
 def box(x,y,w,label):
  a.add_patch(Rectangle((x,y),w,1,fc='white',ec='.25',lw=.8));a.text(x+w/2,y+.5,label,ha='center',va='center',fontsize=8)
 def line(x,y,xx,yy):a.annotate('',xy=(xx,yy),xytext=(x,y),arrowprops={'arrowstyle':'->','lw':.9})
 box(0,4,2,'q(t)');box(3,4,2,'P(t)');line(2,4.5,3,4.5)
 line(5,4.5,5.5,8);box(5.5,7.5,2.3,'R$_{TM}$');line(7.8,8,9.5,8);a.text(8,9,'P$_{ev}$ = 9 mmHg',ha='center')
 if trab:
  line(5,4.5,5.5,3)
  box(5.5,2.5,2.5,'R$_{flap}$(t)');line(8,3,8,1)
 else:
  box(5.5,3,2.5,'R$_{lumen}$');box(5.5,1.5,2.5,'G$_b$(t)');a.plot([5,5.2,5.2],[4.5,4.5,2.0],c='black',lw=.9);line(5.2,3.5,5.5,3.5);line(5.2,2.0,5.5,2.0);line(8,3.5,8.6,3.5);line(8,2.0,8.6,2.0);a.plot([8.6,8.6,7.5],[3.5,1.25,1.25],c='black',lw=.9);line(7.5,1.25,7.5,1)
 box(6,0,3,'R$_{bleb}$(t)');line(7.5,0,7.5,-1);box(6,-2,3,'p$_b$ = 2 mmHg')
 a.text(0,6.5,'Trabeculectomy' if trab else 'Microshunt',fontweight='bold')
 a.text(0,0,'$R_{flap}=R_{flap,∞}+ΔR_{suture}e^{-t/τ_{lysis}}$' if trab else '$R_{lumen}=128μL/(πd^4)$\n$G_b=G_0e^{-t/τ_{leak}}$\n$R_{eff}=(1/R_{lumen}+G_b)^{-1}$',fontsize=8)
def fig1():
 fig,aa=canvas(6.1);a=aa.ravel();network(a[0]);network(a[1],True)
 pp=np.linspace(0,20,301)
 for b in COL:a[2].plot(pp,(pp-9)/8 if b=='S0' else np.maximum(0,(pp-9)/8),color=COL[b],ls='-' if b=='S0' else '--',label=b)
 a[2].axvline(9,c='.4',ls=':');a[2].axhline(0,c='.5',lw=.8);a[2].set(xlabel='Anterior pressure (mmHg)',ylabel='Native flow (μL/min)');a[2].legend();a[2].text(1,-.9,'S0 reverse flow',fontsize=8)
 p=pd.read_csv(R/'results/S1/transient_posterior_summary.csv',index_col=0);t=np.linspace(0,180,361)
 for label,k,ls in [('Bypass / initial','tau_leak','-'),('Extra flap / initial','tau_lysis','--'),('Bleb increment / terminal','k_fib_ref',':')]:
  v=p.loc[k,'mean'];a[3].plot(t,1-np.exp(-v*t) if k=='k_fib_ref' else np.exp(-t/v),ls=ls,label=label)
 a[3].set(xlabel='Postoperative day',ylabel='Normalized process');a[3].legend(loc='center right');panels(a)
 save(fig,'Figure_01_Hydraulic_Architecture',pd.DataFrame({'pressure':pp,'S0_native':(pp-9)/8,'S1_native':np.maximum(0,(pp-9)/8)}))
def fig3():
 fig,aa=canvas(5.7);a=aa.ravel();ll=np.logspace(-3,3,301);a[0].semilogx(ll,1/(1+ll),c='.2');a[0].axvline(1,c='.5',ls=':');a[0].set(xlabel='Dimensionless bypass ratio Λ',ylabel='R$_{eff}$/R$_{lumen}$');a[0].text(.02,.12,'Lumen dominated',transform=a[0].transAxes);a[0].text(.55,.12,'Bypass dominated',transform=a[0].transAxes);a[0].text(.98,.91,'$∂\ln R_{eff}/∂\ln d=-4/(1+Λ)$',transform=a[0].transAxes,ha='right',bbox=dict(facecolor='white',edgecolor='none',pad=1))
 d=pd.read_csv(R/'POSTERIOR_GEOMETRIC_SENSITIVITY.csv');d=d[d.boundary=='S1']
 for dia,name,col in [(45,'XEN45','#0072B2'),(63,'XEN63','#009E73'),(70,'PreserFlo','#E69F00')]:
  z=d[np.isclose(d.diameter_um,dia)&np.isclose(d.length_mm,8.5 if dia==70 else 6)].sort_values('day').drop_duplicates('day');a[1].semilogx(z.day,z.effective_resistance_median,label=name,c=col,ls={45:'-',63:'--',70:':'}[dia]);a[1].fill_between(z.day,z.effective_resistance_lo90,z.effective_resistance_hi90,color=col,alpha=.2);a[1].axhline({45:5.589439,63:1.454977,70:1.352365}[dia],color=col,ls=':',lw=.8)
 a[1].set(xlabel='Postoperative day',ylabel='Effective resistance\n(mmHg·min/μL)');a[1].legend()
 ratio=pd.read_csv(R/'results/xen45_xen63_effective_resistance_ratio.csv');z=ratio[ratio.boundary=='S1'];a[2].semilogx(z.day,z['median'],c=COL['S1']);a[2].fill_between(z.day,z.lo90,z.hi90,color=COL['S1'],alpha=.2);a[2].axhline((63/45)**4,c='.3',ls=':');a[2].set(xlabel='Postoperative day',ylabel='XEN45 / XEN63 resistance')
 g=np.linspace(0,1.5,301);rb=np.linspace(0,25,301);G,B=np.meshgrid(g,rb);eff=1/(1/1.352365+G);s=eff+B;P0=(2*8*s+9*s+2*8)/(8+s);switch=2+2*s<=9;der=np.where(switch,2*eff*(-4/(1+1.352365*G)),(25-2)*8/(8+s)**2*eff*(-4/(1+1.352365*G)))
 im=a[3].pcolormesh(G,B,abs(der),cmap='cividis',shading='auto',rasterized=True);cs=a[3].contour(G,B,2+2*s,levels=[9],colors='white',linewidths=1); a[3].clabel(cs,fmt={9:'9 mmHg switch'},inline=True,fontsize=8);a[3].set(xlabel='Bypass (μL/(min·mmHg))',ylabel='Bleb resistance\n(mmHg·min/μL)');fig.colorbar(im,ax=a[3],label='|∂P/∂ln d| (mmHg)');panels(a);save(fig,'Figure_03_Geometric_Sensitivity',d)
 pd.DataFrame({'G_b':G.ravel(),'R_bleb':B.ravel(),'abs_dP_dlogd':abs(der).ravel(),'S1_subvenous':switch.ravel()}).to_csv(O/'Figure_Data/Figure_03_panel_d.csv',index=False);ratio.to_csv(O/'Figure_Data/Figure_03_panel_c.csv',index=False)
def fig4():
 d=pd.read_csv(R/'figures/FIGURE4_HYDRAULIC_BENCHMARK_data.csv');fig,aa=plt.subplots(1,2,figsize=(174/25.4,3.3),gridspec_kw={'width_ratios':[2,1]},layout='constrained');a,b=aa
 a.errorbar(d.median_mu075,np.arange(5),xerr=np.vstack([d.median_mu075-d.min_mu075,d.max_mu075-d.median_mu075]),fmt='o',c=COL['S0'],capsize=3);a.set(yticks=np.arange(5),yticklabels=d.configuration,xlabel='Resistance (mmHg·min/μL)');a.invert_yaxis();a.axvline(1.352365,c='.3',ls='--',label='Ideal bare lumen: 1.35');a.axvline(5.589439,c='.3',ls=':',label='Initial design R: 5.59');a.legend(loc='upper right');z=d.iloc[0];b.errorbar(z.median_mu075,0,xerr=[[z.median_mu075-z.min_mu075],[z.max_mu075-z.median_mu075]],fmt='o',c=COL['S0'],capsize=3);b.axvline(1.352365,c='.3',ls='--');b.set(yticks=[],xlabel='Bare-lumen resistance\n(mmHg·min/μL)',xlim=(1.2,1.8));diff=100*(z.median_mu075/1.352365207-1);b.text(.05,.85,f'Experimental median\n{diff:.1f}% above ideal\nn = 5 devices',transform=b.transAxes,bbox=dict(facecolor='white',edgecolor='none',pad=1));panels(aa);save(fig,'Figure_04_Hydraulic_Benchmark',d)
def fig5():
 d=pd.read_csv(R/'STAGED_RELEASE_DESIGN_ATLAS.csv');d=d[(d.variance==VK)&(d.seal=='posterior_pf')];fig,aa=canvas(5.7);a=aa.ravel();xmax=d.high18_mean.max()*1.03;ymax=d.low_mean.max()*1.03
 for ax,b in zip(a[:2],COL):
  z=d[(d.boundary==b)&~d.fixed_control];sc=ax.scatter(z.high18_mean,z.low_mean,c=z.release_day,cmap='viridis',vmin=7,vmax=42,s=12+z.R_early_ref075*1.2);zz=z[z.pareto_nondominated];ax.scatter(zz.high18_mean,zz.low_mean,s=12+zz.R_early_ref075*1.2,facecolors='none',edgecolors='black',lw=.8);ctrl=d[(d.boundary==b)&d.fixed_control];ax.scatter(ctrl.high18_mean,ctrl.low_mean,c='black',marker='x',s=40,label='Fixed');anchor=z[np.isclose(z.R_early_ref075,5.589439)];ax.scatter(anchor.high18_mean,anchor.low_mean,marker='+',c='black',s=35,label='Historical R');ax.set(xlim=(0,xmax),ylim=(0,ymax),xlabel='High-18 burden (mmHg·day)',ylabel='Low-6 burden (mmHg·day)');ax.text(.95,1.02,b,ha='right',transform=ax.transAxes);ax.legend(fontsize=8)
 fig.colorbar(sc,ax=list(a[:2]),label='Release day',ticks=[7,21,30,42])
 for val in [5.59,20,40]:a[0].scatter([],[],s=12+val*1.2,c='white',edgecolors='.4',label=f'R = {val:g}')
 a[0].legend(fontsize=8,ncol=2)
 for ax,k,label in [(a[2],'low_mean','Low-6 burden'),(a[3],'high18_mean','High-18 burden')]:
  z=d[(d.boundary=='S1')&~d.fixed_control].pivot(index='R_early_ref075',columns='release_day',values=k);im=ax.imshow(z.values,aspect='auto',cmap='cividis',origin='lower');ax.set(xticks=np.arange(7),xticklabels=z.columns,yticks=np.arange(9),yticklabels=[f'{v:.2f}' for v in z.index],xlabel='Release day',ylabel='Initial resistance\n(mmHg·min/μL)');fig.colorbar(im,ax=ax,label=label+' (mmHg·day)')
 panels(a);save(fig,'Figure_05_Multiobjective_Design',d)
def fig6():
 d=pd.read_csv(R/'results/KEY_COMPARISONS_REFINED.csv');f=pd.read_csv(R/'results/staged_precision_anchor.csv');z=pd.concat([d[d.release_day==21],f[(f.variance==VK)&(f.release_day==21)&f.seal.isin(['lower_bypass','higher_bypass'])]]);seals=['ideal','lower_bypass','posterior_pf','higher_bypass'];fig,aa=canvas(5.9);a=aa.ravel()
 for ax,k in zip(a[:2],['paired_vs_fixed_hyp_B','paired_vs_fixed_P_AB_18']):
  for j,b in enumerate(COL):
   q=z[z.boundary==b].set_index('seal').loc[seals];y=np.arange(4)+(j-.5)*.17;ax.errorbar(q[k+'_mean'],y,xerr=np.vstack([q[k+'_mean']-q[k+'_lo90'],q[k+'_hi90']-q[k+'_mean']]),fmt=MARK[b],c=COL[b],capsize=2,label=b)
  ax.set(yticks=np.arange(4),yticklabels=['Ideal (800)','0.5× bypass (200)','Bypass (800)','2× bypass (200)'],xlabel=('Early-event difference (pp)' if 'hyp' in k else 'Composite difference (pp)'));ax.axvline(0,c='.4',lw=.8);ax.legend()
 for j,b in enumerate(COL):
  r=z[(z.boundary==b)&(z.seal=='posterior_pf')].iloc[0]
  for i,k in enumerate(['low','high18']):a[2].errorbar(r[f'paired_vs_fixed_{k}_mean'],i+(j-.5)*.15,xerr=[[r[f'paired_vs_fixed_{k}_mean']-r[f'paired_vs_fixed_{k}_lo90']],[r[f'paired_vs_fixed_{k}_hi90']-r[f'paired_vs_fixed_{k}_mean']]],fmt=MARK[b],c=COL[b])
 a[2].set(yticks=[0,1],yticklabels=['Low-6','High-18'],xlabel='Paired burden change (mmHg·day)');a[2].axvline(0,c='.4',lw=.8)
 q=d[(d.seal=='posterior_pf')&d.release_day.isin([1,21])].sort_values(['boundary','release_day']);base=np.zeros(4)
 for k,col,label in zip(['P_AB_18','P_ABc_18','P_AcB_18','P_AcBc_18'],['#009E73','#88CCAA','#E69F00','#AA6677'],['A ∩ B','A ∩ Bᶜ','Aᶜ ∩ B','Aᶜ ∩ Bᶜ']):
  v=q[k+'_mean'].to_numpy();a[3].barh(np.arange(4),v,left=base,color=col,label=label,hatch={'P_AB_18':'','P_ABc_18':'///','P_AcB_18':'..','P_AcBc_18':'xx'}[k],edgecolor='white',linewidth=.4);base+=v
 a[3].set(yticks=np.arange(4),yticklabels=['S0 fixed','S0 D21','S1 fixed','S1 D21'],xlabel='Simulated percentage',xlim=(0,100));a[3].legend(loc='upper center',bbox_to_anchor=(.5,-.24),ncol=2);panels(a);save(fig,'Figure_06_Endpoint_Decomposition',z);q.to_csv(O/'Figure_Data/Figure_06_panel_d.csv',index=False)
if __name__=='__main__':
 for f in [fig1,fig3,fig4,fig5,fig6]:f();print(f.__name__,'exported',flush=True)
