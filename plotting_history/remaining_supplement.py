from plot_style_bmmb import *
import numpy as np,pandas as pd
atlas=pd.read_csv(R/'STAGED_RELEASE_DESIGN_ATLAS.csv');fig,aa=plt.subplots(1,2,figsize=(174/25.4,3.8),layout='constrained')
for ax,key in zip(aa,['low_mean','high18_mean']):
 z=atlas[(atlas.boundary=='S0')&(atlas.seal=='posterior_pf')&(atlas.variance=='V2b_EncapsulationMixture')&~atlas.fixed_control].pivot(index='R_early_ref075',columns='release_day',values=key);im=ax.imshow(z.values,origin='lower',aspect='auto',cmap='cividis');ax.set(xticks=range(7),xticklabels=z.columns.astype(int),yticks=range(9),yticklabels=[f'{v:.2f}' for v in z.index],xlabel='Release day',ylabel='Initial R (mmHg·min/μL)');fig.colorbar(im,ax=ax,label=('Low-6' if key=='low_mean' else 'High-18')+' burden (mmHg·day)')
panels(aa);save(fig,'ESM_Fig11_S0_Design_Maps',atlas,supp=True)
d=pd.read_csv(R/'results/staged_joint_monte_carlo_repeats.csv');print(d.columns.tolist(),flush=True)
# Export intact repeat table; inspect column semantics before drawing.
print(d.head(2).to_dict('records'),flush=True)
fig,aa=canvas(5.2)
for ax,(b,metric) in zip(aa.ravel(),[(b,m) for b in COL for m in ['P_AB_18','hyp_B']]):
 z=d[(d.boundary==b)&(d.metric==metric)];groups=list(z.groupby(['seal','release_day']).groups)
 for i,(seal,day) in enumerate(groups):
  zz=z[(z.seal==seal)&(z.release_day==day)]
  for j,(n,q) in enumerate(zz.groupby('posterior_draws')):ax.scatter(np.full(len(q),i)+(j-.5)*.15,q['mean'],s=22,c='.5' if n==200 else COL[b],marker='o' if n==200 else 's',label=f'{n} vectors' if i==0 else None)
 ax.set(xticks=range(len(groups)),xticklabels=[f'D{day}\n'+('Ideal' if seal=='ideal' else 'Bypass') for seal,day in groups],ylabel=('Composite difference (pp)' if metric=='P_AB_18' else 'Early-event difference (pp)'));ax.text(.95,1.02,b,ha='right',transform=ax.transAxes);ax.legend()
panels(aa.ravel());save(fig,'ESM_Fig12_Monte_Carlo_Review',d,supp=True)
