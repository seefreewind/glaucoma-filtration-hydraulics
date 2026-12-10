from plot_style_bmmb import *
import sys,json,numpy as np,pandas as pd,arviz as az
sys.path.insert(0,str(R/'code'));import recalibrate_variance as v
D=v.prepare_gate2b_data(write_audit=False);rows=[]
for b in COL:
 v.BOUNDARY=b;p=az.from_netcdf(R/'results'/b/'transient_full.nc');mp=v._extract_mean_params(p);packs=v._build_crn_packs(mp,D,2000);res=json.loads((R/'results'/b/'variance_recalibration.json').read_text())
 for key in ['V2a_UnimodalLogNormal','V2b_EncapsulationMixture']:
  rec=res[key]
  for pk in packs:
   pr,_=v._eval_pack_crn(pk,mp,rec['params'],rec['use_encap_mixture'])
   rows.extend(dict(boundary=b,model=key,arm=pk['arm_id'],day=t,observed_sd=o,predicted_sd=f) for t,o,f in zip(pk['t_days'],pk['obs_sd'],pr))
d=pd.DataFrame(rows);fig,aa=canvas(5.8)
for a,((b,k),z) in zip(aa.ravel(),d.groupby(['boundary','model'])):
 x=z.observed_sd;y=z.predicted_sd;sl,ic=np.polyfit(x,y,1);rm=np.sqrt(np.mean((x-y)**2));a.scatter(x,y,s=12,color=COL[b],marker=MARK[b]);a.plot([0,10],[0,10],c='.3',ls=':');a.plot([0,10],[ic,ic+10*sl],c=COL[b]);a.set(xlim=(0,10),ylim=(0,10),aspect='equal',xlabel='Observed SD (mmHg)',ylabel='Predicted SD (mmHg)');a.text(.04,.97,f'{b} {k[:3]}\nRMSE {rm:.3f}\nSlope {sl:.3f}',va='top',transform=a.transAxes)
 # Plot range is checked below and expanded if any observation exceeds it.
 mx=max(d.observed_sd.max(),d.predicted_sd.max())*1.05
 for line in a.lines:
  line.set_xdata([0,mx]);line.set_ydata([0,mx] if line.get_linestyle()==':' else [ic,ic+mx*sl])
 for ax in aa.ravel():ax.set(xlim=(0,mx),ylim=(0,mx))
panels(aa.ravel());save(fig,'ESM_Fig04_SD_Calibration',d,supp=True);print('Deterministic reproduction of R2 SD predictions exported; no reoptimization',flush=True)
