import os,sys,inspect,json
os.environ['MPLBACKEND']='Agg';sys.path.insert(0,str(__import__('pathlib').Path.cwd()))
from pathlib import Path
import numpy as np,pandas as pd,arviz as az
from src import insilico_engine as ie
O=Path('revisions/BMMB_Discussion_Mechanistic_Revision_R2')
s=inspect.getsource(ie.simulate_trial_arm).replace('y = iop_phys + sig_meas',"if BOUNDARY == 'S1':\n        iop_phys = np.where(DEFAULT_P_SUB+q_net_post*r_surg_t<DEFAULT_P_EV, DEFAULT_P_SUB+q_net_post*r_surg_t,iop_phys)\n    y = iop_phys + sig_meas")
ns=dict(ie.__dict__);exec(s,ns)
cfg={'XEN45':dict(arm_type='shunt',is_injection=1.,proc_offset_key='XEN45',diameter_um=45.,length_mm=6.,leak_regime='xen'),'XEN63':dict(arm_type='shunt',is_injection=1.,proc_offset_key='XEN63',diameter_um=63.,length_mm=6.,leak_regime='xen'),'PF_leak':dict(arm_type='shunt',proc_offset_key='PreserFlo',leak_regime='pf'),'PF_ideal':dict(arm_type='shunt',proc_offset_key='PreserFlo',leak_regime='none'),'Trab':dict(arm_type='trab',proc_offset_key='Trab')}
for day in [14,21,30]:
 for seal in ['ideal','leak']:cfg[f'D{day}_{seal}']=dict(arm_type='smart_shunt',proc_offset_key='PreserFlo',smart_open_day=float(day),leak_regime='none' if seal=='ideal' else 'pf')
rows=[]
for b in ['S0','S1']:
 ns['BOUNDARY']=b;p=az.from_netcdf(O/'results'/b/'transient_full.nc').posterior;S=p.sizes['chain']*p.sizes['draw'];idx=np.sort(np.random.default_rng(202603).choice(S,200,replace=False));post={n:p[n].values.reshape(S)[idx] for n in ['r_bleb_0','log_delta_r_ref','log_k_ref','r_flap_inf','delta_r_suture','tau_lysis','g_leak_pf','g_leak_xen','tau_leak','gamma_r_mmc','eta_r_inj','delta_r_PreserFlo','delta_r_XEN45','delta_r_XEN63']};post['n_draws']=200
 var_all=json.loads((O/'results'/b/'variance_recalibration.json').read_text())
 for vkey in ['V2a_UnimodalLogNormal','V2b_EncapsulationMixture']:
  crn=ie.build_paired_cohort_crn(200,500,seed=20202);draws={}
  for name,kw in cfg.items():
   out=ns['simulate_trial_arm'](post,var_all[vkey],crn,mmc_conc=.4,return_draw_arrays=True,**kw);dr=out.pop('_draws');draws[name]=dr;rows.append(dict(boundary=b,variance=vkey,arm=name,**{k:float(v.mean()) for k,v in dr.items()}));(O/'results'/f'recal_canonical_{b}_{vkey}_{name}.json').write_text(json.dumps(out,indent=2))
  contrast=[]
  for day in [14,21,30]:
   for seal in ['ideal','leak']:
    a=f'D{day}_{seal}';r=f'PF_{seal}'
    for met in ['hyp_A','hyp_B','wga18_2y','wga14_2y']:
     d=draws[a][met]-draws[r][met];contrast.append({'arm':a,'matched_reference':r,'metric':met,'mean':float(d.mean()),'lo90':float(np.percentile(d,5)),'hi90':float(np.percentile(d,95))})
  pd.DataFrame(contrast).to_csv(O/'results'/f'recal_canonical_contrasts_{b}_{vkey}.csv',index=False)
pd.DataFrame(rows).to_csv(O/'results/recalibrated_canonical_summary.csv',index=False)
print('RECALIBRATED CANONICAL COMPLETE',flush=True)
