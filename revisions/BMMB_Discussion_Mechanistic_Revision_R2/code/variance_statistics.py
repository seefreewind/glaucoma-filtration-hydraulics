from pathlib import Path
import sys,json,numpy as np,pandas as pd,arviz as az,jax
jax.config.update('jax_enable_x64',True)
O=Path('revisions/BMMB_Discussion_Mechanistic_Revision_R2');sys.path.insert(0,str(Path(__file__).resolve().parent));import recalibrate_variance as v
D=v.prepare_gate2b_data();rows=[]
for b in ['S0','S1']:
 v.BOUNDARY=b;p=az.from_netcdf(O/'results'/b/'transient_full.nc');mp=v._extract_mean_params(p);packs=v._build_crn_packs(mp,D,2000);res=json.loads((O/'results'/b/'variance_recalibration.json').read_text())
 for key in ['V2a_UnimodalLogNormal','V2b_EncapsulationMixture']:
  rec=res[key];obs=[];pred=[];ns=[];neg=[]
  for pk in packs:
   pr,ne=v._eval_pack_crn(pk,mp,rec['params'],rec['use_encap_mixture']);obs.extend(pk['obs_sd']);pred.extend(pr);ns.extend(pk['n_at_t']);neg.append(ne)
  obs=np.array(obs);pred=np.array(pred);ll=v._chi2_sd_loglik(obs,pred,np.array(ns));slope,intercept=np.polyfit(obs,pred,1)
  rows.append(dict(boundary=b,model=key,working_loglik=ll,aic_like=2*rec['k_params']-2*ll,k_parameters=rec['k_params'],sd_rmse=float(np.sqrt(np.mean((pred-obs)**2))),sd_slope=slope,sd_intercept=intercept,negative_observed_pct=100*float(np.mean(neg)),optimizer_success=rec['optimizer_success'],boundary_hits=len(rec['boundary_hits'])))
f=pd.DataFrame(rows);f.to_csv(O/'results/variance_recalibration_unrounded_statistics.csv',index=False);print(f.to_string(index=False))
