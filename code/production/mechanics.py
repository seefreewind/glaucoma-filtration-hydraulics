import os
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import sys
O=Path(__file__).resolve().parents[1];ROOT=O.parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,arviz as az
from src.physics import get_device_resistance,hagen_poiseuille_resistance_clinical as hp
R=O/'Reports';rows=[];params=[]
def stats(x):return dict(median=float(np.median(x)),lo90=float(np.quantile(x,.05)),hi90=float(np.quantile(x,.95)))
def load(p):
 idat=az.from_netcdf(p);post=idat.posterior;S=post.sizes['chain']*post.sizes['draw'];return idat,lambda n,default=0:post[n].values.reshape(S) if n in post else np.full(S,default)
track=['r_bleb_0','delta_r_ref','k_fib_ref','gamma_r_mmc','eta_r_inj','g_leak_xen','g_leak_pf','tau_leak','delta_r_suture','tau_lysis','r_flap_inf','r_flap_trab','r_migs_equal','tau_study_r','tau_arm_r','tau_arm_k','sigma_res','delta_r_PreserFlo','delta_r_XEN45','delta_r_XEN63']
units={n:'dimensionless' for n in track}
units.update({n:'mmHg min/uL' for n in ['r_bleb_0','delta_r_ref','r_flap_inf','r_flap_trab','r_migs_equal','delta_r_suture']})
units.update(k_fib_ref='day^-1',gamma_r_mmc='mL/mg',g_leak_xen='uL/min/mmHg',g_leak_pf='uL/min/mmHg',tau_leak='day',tau_lysis='day',sigma_res='mmHg')
for branch in ['H0','M2','M3_NO_MMC']:
 for b in ['S0','S1']:
  D=(ROOT/'revisions/BMMB_Discussion_Mechanistic_Revision_R2/results'/b) if branch=='H0' else (O/'results'/branch/b)
  for model in ['transient','static','ablation']:
   p=D/(model+('_full.nc' if branch=='H0' else '_FULL.nc'))
   if not p.exists():continue
   idat,f=load(p)
   for n in track:
    if n in idat.posterior:params.append(dict(branch=branch,boundary=b,model=model,parameter=n,unit=units[n],**stats(f(n))))
   if model!='transient':idat.close();continue
   r45=get_device_resistance('XEN45');r63=get_device_resistance('XEN63')
   for t in range(1,731):
    g=f('g_leak_xen')*np.exp(-t/f('tau_leak'));ratio=(r45/(1+r45*g))/(r63/(1+r63*g))
    rows.append(dict(row_type='effective_device_ratio_XEN45_XEN63',branch=branch,boundary=b,day=t,device='XEN45/XEN63',**stats(ratio)))
    for dev,gkey,offset,inj in [('XEN45','g_leak_xen','delta_r_XEN45',1),('XEN63','g_leak_xen','delta_r_XEN63',1),('PreserFlo','g_leak_pf','delta_r_PreserFlo',0)]:
     r=get_device_resistance(dev);g=f(gkey)*np.exp(-t/f('tau_leak'));lam=r*g;eff=r/(1+lam);slope=-4/(1+lam)
     logr=f('log_delta_r_ref')+f(offset)
     if branch=='H0':logr=logr-.2*f('gamma_r_mmc')+inj*f('eta_r_inj')
     rb=f('r_bleb_0')+np.exp(logr)*(1-np.exp(-np.exp(f('log_k_ref'))*t));rs=rb+eff
     below=2+2*rs<9;pressure=2+23*rs/(8+rs);deriv=23*8/(8+rs)**2*eff*slope
     if b=='S1':pressure=np.where(below,2+2*rs,pressure);deriv=np.where(below,2*eff*slope,deriv)
     for metric,v in [('Lambda',lam),('effective_device_resistance',eff),('device_log_diameter_elasticity',slope),('reference_bleb_resistance',rb),('reference_pressure',pressure),('reference_dP_dlog_diameter',deriv),('reference_log_pressure_diameter_elasticity',deriv/pressure)]:
      rows.append(dict(row_type=metric,branch=branch,boundary=b,day=t,device=dev,**stats(v)))
   idat.close()
pd.DataFrame(rows).to_csv(R/'POSTERIOR_MECHANISTIC_ROBUSTNESS.csv',index=False);pd.DataFrame(params).to_csv(R/'HYDRAULIC_PARAMETER_COMPARISON.csv',index=False)
z=pd.DataFrame(rows);print(z[(z.row_type=='effective_device_ratio_XEN45_XEN63') & z.day.isin([1,42])].to_string(index=False))
# Finite-difference physical witness independent of posterior, away from boundary kink.
errors=[]
for b in ['S0','S1']:
 for rb in [0.,1.,10.,30.]:
  for g in [0.,.1,1.,10.]:
   r=hp(70.,8.5);eff=r/(1+r*g);rs=rb+eff;dr=-4*eff/(1+r*g);an=2*dr if b=='S1' and 2+2*rs<9 else 23*8/(8+rs)**2*dr
   def pressure(d):
    r=hp(d,8.5);s=rb+r/(1+r*g)
    return 2+2*s if b=='S1' and 2+2*s<9 else 2+23*s/(8+s)
   e=1e-5;fd=(pressure(70*np.exp(e))-pressure(70*np.exp(-e)))/(2*e);errors.append(abs(fd-an))
assert max(errors)<1e-6
import json
(O/'results/MECHANICS_DERIVATIVE_VERIFICATION.json').write_text(json.dumps({'max_absolute_error':max(errors),'tolerance':1e-6,'reference_baseline':25,'rtm':8,'q':2,'p_sub':2,'H0_bleb_reference':'MMC0.4; source route-specific coefficient','M2_M3_bleb_reference':'population coefficients; no MMC terms; no study/arm effects','interval':'5th–95th joint posterior quantiles','time_days':[1,730]},indent=2))
