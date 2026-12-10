from pathlib import Path
import ast
p=Path('src/fix_variance_crn.py');s=p.read_text();tree=ast.parse(s)
s='\n\n'.join(ast.get_source_segment(s,n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['_build_crn_packs','_eval_pack_crn','_fit_crn_model'])
s=s.replace('iop_raw = iop_phys + sig_meas',"if BOUNDARY == 'S1':\n        iop_phys = np.where(DEFAULT_P_SUB+q_net_t*r_surg_t<DEFAULT_P_EV,DEFAULT_P_SUB+q_net_t*r_surg_t,iop_phys)\n    iop_raw = iop_phys + sig_meas")
s=s.replace('"params": {k: round(v, 4) for k, v in vp_best.items()},','"params": vp_best,\n        "optimizer_success": bool(best_res.success),\n        "optimizer_message": str(best_res.message),\n        "objective":float(best_res.fun),')
head='''from typing import Dict,Any,List
import os,sys,json,math,time
from pathlib import Path
import numpy as np,pandas as pd,arviz as az
from scipy.optimize import minimize
from scipy.stats import spearmanr
sys.path.insert(0,str(Path.cwd()))
from src.physics import DEFAULT_BETA_MED,DEFAULT_P_EV,DEFAULT_P_SUB,DEFAULT_Q_IN_0,DEFAULT_Q_U,compute_baseline_rtm,get_device_resistance
from src.prepare_gate2b_inputs import MMC_REF,prepare_gate2b_data
from src.virtual_patient_calibrator import _extract_mean_params
from src.virtual_patient_calibrator_v2 import _chi2_sd_loglik,anchor_sigma_log_rtm_exact
BOUNDARY='S0'
'''
tail='''
if __name__=='__main__':
 O=Path('revisions/BMMB_Discussion_Mechanistic_Revision_R2');D=prepare_gate2b_data()
 for boundary in ['S0','S1']:
  BOUNDARY=boundary;dest=O/'results'/boundary/'variance_recalibration.json'
  if dest.exists():continue
  p=az.from_netcdf(O/'results'/boundary/'transient_full.nc');mp=_extract_mean_params(p);packs=_build_crn_packs(mp,D,n_sim=2000)
  print('VARIANCE START',boundary,flush=True)
  v2a=_fit_crn_model(packs,mp,False,[np.array([.35,.7,.5,1.,1.,1.25]),np.array([.45,.9,.35,1.15,.85,1.35])])
  vec=np.array(list(v2a['params'].values()))
  v2b=_fit_crn_model(packs,mp,True,[np.r_[vec,[-3.,3.,5.5]],np.array([.38,.95,.28,1.15,1.05,1.28,-2.1,4.5,6.5])])
  result={'boundary':boundary,'mean_posterior':str(O/'results'/boundary/'transient_full.nc'),'n_sim_per_arm':2000,'V2a_UnimodalLogNormal':v2a,'V2b_EncapsulationMixture':v2b,'delta_aic_like':v2b['aic']-v2a['aic'],'delta_working_loglik':v2b['chi2_loglik']-v2a['chi2_loglik'],'uncertainty':'conditional plug-in variance parameters; not posterior propagation','caveat':'chi-square SD working likelihood does not identify longitudinal dependence or prove a mixture; V2b is not exactly nested under the retained positive mixture bounds'}
  dest.write_text(json.dumps(result,indent=2));print('VARIANCE DONE',boundary,result['delta_aic_like'],flush=True)
'''
Path('revisions/BMMB_Discussion_Mechanistic_Revision_R2/code/recalibrate_variance.py').write_text(head+s+tail)
