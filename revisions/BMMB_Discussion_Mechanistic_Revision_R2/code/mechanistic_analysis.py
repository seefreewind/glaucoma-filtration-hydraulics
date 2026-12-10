import os,sys,json
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
ROOT=Path.cwd();O=ROOT/'revisions/BMMB_Discussion_Mechanistic_Revision_R2';sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,arviz as az,jax,jax.numpy as jnp,matplotlib.pyplot as plt
from src.physics import hagen_poiseuille_resistance_clinical as hp
jax.config.update('jax_enable_x64',True)
# Only execute after P0 gate has explicitly allowed Phase C.
if not (O/'P0_GATE_DECISION.md').exists() or not any(x in (O/'P0_GATE_DECISION.md').read_text().splitlines()[:5] for x in ['PASS_PHYSICAL_CONSISTENCY','PASS_WITH_STRUCTURE_DEPENDENCE']):raise RuntimeError('P0 gate not passed; no formal Phase C propagation')
T=[1,7,14,21,30,42,90,180,365];rows=[];cross=[];ratios=[]
def stats(x):return {'median':float(np.median(x)),'lo90':float(np.quantile(x,.05)),'hi90':float(np.quantile(x,.95))}
# Analytic/autodiff/finite difference witnesses independent of posterior.
errors=[]
for g in [0.,.1,1.,10.]:
 for d in [35.,45.,63.,70.,90.]:
  r=hp(d,6.);lam=r*g;slope=-4/(1+lam)
  fn=lambda x:jnp.log(1/(jnp.exp(4*x)/(r*d**4)+g))
  ad=float(jax.grad(fn)(np.log(d)));eps=1e-5;fd=float((fn(np.log(d)+eps)-fn(np.log(d)-eps))/(2*eps));errors.extend([abs(ad-slope),abs(fd-slope)])
assert max(errors)<1e-7
for boundary in ['S0','S1']:
 p=az.from_netcdf(O/'results'/boundary/'transient_full.nc').posterior;S=p.sizes['chain']*p.sizes['draw'];f=lambda n:p[n].values.reshape(S)
 for name,d,L,gkey,inj,off in [('XEN45',45,6,'g_leak_xen',1,'delta_r_XEN45'),('XEN63',63,6,'g_leak_xen',1,'delta_r_XEN63'),('PreserFlo',70,8.5,'g_leak_pf',0,'delta_r_PreserFlo')]:
  r=hp(d,L);g0=f(gkey);tau=f('tau_leak');rawcross=tau*np.log(r*g0);m=rawcross>=0
  cross.append({'boundary':boundary,'device':name,'fraction_already_lumen_dominant_at_t0':float((~m).mean()),'fraction_nonnegative_crossing':float(m.mean()),**{k:(v if m.any() else None) for k,v in (stats(rawcross[m]).items() if m.any() else dict(median=None,lo90=None,hi90=None).items())}})
 for family,L,gkey,inj,off in [('XEN',6,'g_leak_xen',1,'delta_r_XEN45'),('PF',8.5,'g_leak_pf',0,'delta_r_PreserFlo'),('XEN63_specific',6,'g_leak_xen',1,'delta_r_XEN63')]:
  # Continuous diameter isolates geometry at the named fixed bleb parameter setting.
  for d in ([63] if family=='XEN63_specific' else np.arange(35,91)):
   for t in T:
    r=hp(float(d),L);g=f(gkey)*np.exp(-t/f('tau_leak'));lam=r*g;reff=r/(1+lam);slope=-4/(1+lam)
    rb=f('r_bleb_0')+np.exp(f('log_delta_r_ref')-.2*f('gamma_r_mmc')+inj*f('eta_r_inj')+f(off))*(1-np.exp(-np.exp(f('log_k_ref'))*t))
    rs=reff+rb;rt=8.;q=2.;pnative=25.;p0=2+(pnative-2)*rs/(rt+rs);below=2+q*rs<9
    dp=(pnative-2)*rt/(rt+rs)**2*reff*slope
    pressure=p0
    if boundary=='S1':dp=np.where(below,q*reff*slope,dp);pressure=np.where(below,2+q*rs,p0)
    rec={'boundary':boundary,'family':family,'diameter_um':int(d),'length_mm':L,'day':t,'bleb_setting':'MMC0.4; population coefficients; '+off+' fixed','baseline_iop':25,'net_flow':2,'rtm':8}
    for met,val in [('lambda',lam),('effective_resistance',reff),('normalized_resistance',1/(1+lam)),('geometry_log_slope',slope),('bleb_resistance',rb),('pressure',pressure),('dP_dlogd',dp)]:rec.update({met+'_'+k:v for k,v in stats(val).items()})
    rows.append(rec)
 for t in T:
  g=f('g_leak_xen')*np.exp(-t/f('tau_leak'));r45=hp(45,6);r63=hp(63,6);ratio=(r45/(1+r45*g))/(r63/(1+r63*g));ratios.append({'boundary':boundary,'day':t,**stats(ratio)})
frame=pd.DataFrame(rows);frame.to_csv(O/'POSTERIOR_GEOMETRIC_SENSITIVITY.csv',index=False);pd.DataFrame(cross).to_csv(O/'results/lambda_crossing_times.csv',index=False);pd.DataFrame(ratios).to_csv(O/'results/xen45_xen63_effective_resistance_ratio.csv',index=False)
# Physical whole-eye derivative check for both branches, away from kink.
whole_errors=[]
for rs_bleb in [0.,1.,10.,30.]:
 for g in [0.,.1,1.,10.]:
  r=hp(70,8.5);re=r/(1+r*g);lam=r*g;dr=-4*re/(1+lam)
  for b in ['S0','S1']:
   def pressure_d(d):
    rr=hp(float(d),8.5);eff=rr/(1+rr*g);rs=eff+rs_bleb;return (2+2*rs if b=='S1' and 2+2*rs<9 else 2+23*rs/(8+rs))
   rs=re+rs_bleb;an=(2*dr if b=='S1' and 2+2*rs<9 else 23*8/(8+rs)**2*dr);eps=1e-5;fd=(pressure_d(70*np.exp(eps))-pressure_d(70*np.exp(-eps)))/(2*eps);whole_errors.append(abs(an-fd))
   def jpressure(x):
    rr=r*jnp.exp(-4*(x-jnp.log(70.)));eff=rr/(1+rr*g);ss=eff+rs_bleb;p0=2+23*ss/(8+ss)
    return jnp.where(2+2*ss<9,2+2*ss,p0) if b=='S1' else p0
   whole_errors.append(abs(an-float(jax.grad(jpressure)(jnp.log(70.)))))
assert max(whole_errors)<1e-6
lam=np.logspace(-3,3,301);analytical=pd.DataFrame({'lambda':lam,'normalized_resistance':1/(1+lam),'geometry_log_slope':-4/(1+lam)});analytical.to_csv(O/'MECHANISTIC_SENSITIVITY_ANALYSIS.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
fig,axs=plt.subplots(2,2,figsize=(8.2,6.2));a,b,c,dax=axs.flat
a.semilogx(lam,1/(1+lam),color='#226E8B');a.set(xlabel='Dimensionless bypass conductance Λ',ylabel='Effective / lumen resistance',title='A  Analytical parallel network')
b.semilogx(lam,-4/(1+lam),color='#875692');b.set(xlabel='Dimensionless bypass conductance Λ',ylabel='∂ln R_eff / ∂ln d',title='B  Fixed-bypass geometric sensitivity')
for fam,diam,L,lab,col in [('XEN',45,6,'XEN45','#276EAD'),('XEN',63,6,'XEN63','#43A79F'),('PF',70,8.5,'PreserFlo','#CC7837')]:
 z=frame[(frame.boundary=='S1')&(frame.family==fam)&(frame.diameter_um==diam)].sort_values('day');c.plot(z.day,z.effective_resistance_median,label=lab,color=col);c.fill_between(z.day,z.effective_resistance_lo90,z.effective_resistance_hi90,color=col,alpha=.18)
c.set(xlabel='Postoperative day',ylabel='Effective device resistance\n(mmHg·min/μL)',title='C  S1 posterior, median and 90% interval',xscale='log');c.legend(frameon=False,fontsize=8)
gs=np.linspace(0,1.5,151);rbs=np.linspace(0,25,151);GG,RB=np.meshgrid(gs,rbs);r=hp(70,8.5);RR=r/(1+r*GG);RS=RR+RB;dp=-4*RR/(1+r*GG)*23*8/(8+RS)**2;dp=np.where(2+2*RS<9,-4*RR/(1+r*GG)*2,dp)
im=dax.pcolormesh(gs,rbs,abs(dp),shading='auto',cmap='viridis');dax.set(xlabel='Bypass G (μL/min/mmHg)',ylabel='Bleb resistance (mmHg·min/μL)',title='D  S1 scenario |∂P / ∂ln d|');fig.colorbar(im,ax=dax,label='mmHg')
pd.DataFrame({'bypass_G':GG.ravel(),'bleb_resistance':RB.ravel(),'dP_dlogd':dp.ravel()}).to_csv(O/'figures/mechanistic_panel_D_data.csv',index=False)
fig.tight_layout()
for ext in ['pdf','svg','tiff','png']:fig.savefig(O/'figures'/('FIGURE_MECHANISTIC_HYDRAULICS.'+ext),dpi=600 if ext=='tiff' else 180,bbox_inches='tight',**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}))
plt.close(fig)
(O/'results/mechanistic_test_results.json').write_text(json.dumps({'max_resistance_derivative_error':max(errors),'max_whole_eye_derivative_error':max(whole_errors),'posterior_draws_per_boundary':S,'full_joint_posterior_preserved':True},indent=2))
(O/'DIMENSIONLESS_HYDRAULIC_DERIVATION.md').write_text('''# Dimensionless hydraulics and whole-eye pressure\n\nEXECUTED with joint posterior propagation and independent derivative tests. Let R=C d⁻⁴, G=G0 exp(−t/τ), Λ=RG (dimensionless: resistance times conductance). Reff=R/(1+Λ), so Reff/R=1/(1+Λ). At fixed G, length and viscosity, dlnReff/dlnd=−4/(1+Λ). If G depends on d with local elasticity α=dlnG/dlnd, the derivative becomes −(4+Λα)/(1+Λ). Thus the fixed-G attenuation is not a general law when tunnel geometry also changes. These are standard parallel-network identities, not a new physical law.\n\nΛ≪1 gives lumen-dominated resistance and slope−4. Λ≫1 gives bypass-dominated resistance and a slope near0 for fixed G. As the bypass term decays, the network approaches ideal lumen sensitivity. For RG0≥1, crossing time t*=τ ln(RG0)≥0; RG0<1 means already lumen-dominated. It is a model crossover, not measured tissue sealing time.\n\nFor S0, q=Qin−Qu, r=RTM, s=Reff+Rbleb, Pnative=9+qr. P=pb+(Pnative−pb)s/(r+s). Holding the bleb and native path fixed, ∂P/∂ln d=[(Pnative−pb)r/(r+s)²] Reff[−4/(1+Λ)]. The tube slope, device slope and whole-eye pressure derivative are different quantities, with the last in mmHg rather than dimensionless. At Pnative>pb increasing Rbleb strictly reduces the magnitude of this S0 derivative at fixed R,G,r,q.\n\nFor S1 below9, P=pb+qs, so ∂P/∂ln d=q Reff[−4/(1+Λ)]. Here Rbleb has no local attenuation effect until the pressure crosses the boundary; the regime changes as bleb resistance increases. Above9, the S0 expression applies. Pressure is continuous, derivatives can differ at9; a universal smooth derivative there is not claimed. If q<0 the sign and physiological interpretation require separate qualification.\n\nPOSTERIOR_GEOMETRIC_SENSITIVITY.csv contains both boundaries, diameters35–90, two lengths/families, all nine requested times and joint-draw 90% equal-tail intervals. The continuous XEN sweep holds its XEN45 bleb offset fixed to isolate lumen geometry; it is not a claim that XEN63 has the same remodeling coefficient. PanelC only shows effective device resistance, which does not depend on that bleb offset. Whole-eye pressure examples condition on baseline25, RTM8, q2, MMC0.4, population coefficients without new study/arm effects. These are population-parameter scenarios, not a distribution of new patient outcomes. PanelsA/B are analytical; C is calibrated posterior inference; D is a parameter scenario. No panel depicts newly measured experimental data.\n''')
print('MECHANISTIC ANALYSIS COMPLETE',flush=True)
