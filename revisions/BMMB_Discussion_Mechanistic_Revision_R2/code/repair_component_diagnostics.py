"""After the primary job ends, repair every accepted fit failing the expanded parameter gate.
All previous accepted/attempt assets are preserved. Predictive summaries are recomputed.
"""
from pathlib import Path
import sys,json,shutil,hashlib
O=Path('revisions/BMMB_Discussion_Mechanistic_Revision_R2')
assert (O/'results/P0_COMPUTE_COMPLETED.json').exists(),'Never race the running primary job'
source=(O/'code/run_p0.py').read_text().split('full=prepare_gate2b_data();metrics=[]')[0]
source=source.replace("d=w.diagnostics(idat,names)","d=w.diagnostics(idat,[x for x in idat.posterior.data_vars if x!='mu_iop'])")
source=source.replace("[(samples,.97),(max(4000,samples*2),.99),(max(6000,samples*3),.995)]","[(max(4000,samples),.99),(max(6000,samples*2),.995),(max(10000,samples*3),.997)]")
exec(compile(source,'R2_repair_fit_definitions','exec'),globals())
import pandas as pd,numpy as np
fails=pd.read_csv(O/'results/ALL_ACCEPTED_FIT_DIAGNOSTICS.csv');fails=fails[~fails['pass']];repairs=[]
for _,row in fails.iterrows():
 b=row.boundary;tag=row['fit'];key='transient' if 'transient' in tag else ('static' if 'static' in tag else 'ablation');mm.BOUNDARY=b;w.O=O/'results'/b
 if tag.endswith('_full'):data=prepare_gate2b_data()
 elif tag.startswith('reloo_'):
  data=prepare_gate2b_data();data=w.subset_obs(data,np.arange(data['n_obs'])!=int(tag.rsplit('_',1)[1]))
 elif tag.startswith('loso_'):
  full=prepare_gate2b_data();data=prepare_gate2b_data(exclude_studies=[full['study_ids'][int(tag.rsplit('_',1)[1])]])
 else:raise ValueError(tag)
 old=json.loads((w.O/(tag+'.json')).read_text());seed=old['config']['seed']+17001
 idat,diag=fit(key,data,tag+'_component_repair',seed,warm=2000,samples=4000);del idat
 keep=O/'results/diagnostic_superseded'/b;keep.mkdir(exist_ok=True,parents=True)
 for ext in ['.nc','.json','_all_diagnostics.json','_all_components.csv']:
  p=w.O/(tag+ext)
  if p.exists():shutil.move(str(p),str(keep/p.name))
 for ext in ['.nc','.json']:shutil.copyfile(w.O/(tag+'_component_repair'+ext),w.O/(tag+ext))
 repairs.append({'boundary':b,'fit':tag,'previous':row.to_dict(),'repair_config':diag['config'],'pass_all_parameter_components':diag['converged']})
# Recompute every predictive summary against final accepted files, retaining the first pass.
full=prepare_gate2b_data();comp=pd.read_csv(O/'BOUNDARY_MODEL_COMPARISON.csv')
for b in ['S0','S1']:
 mm.BOUNDARY=b;w.O=O/'results'/b;keep=O/'results/diagnostic_superseded'/b;keep.mkdir(exist_ok=True,parents=True)
 for key in ['transient','static','ablation']:
  for tag in [f'loo_{key}',f'loso_{key}']:
   p=w.O/(tag+'.json')
   if p.exists():shutil.move(str(p),str(keep/(tag+'_before_all_component_audit.json')))
  idat=az.from_netcdf(w.O/(key+'_full.nc'));loo=w.precise_loo(key,idat,full);del idat;los=w.loso(key,full)
  ind=(comp.boundary==b)&(comp.model==key)
  for k,v in dict(corrected_elpd=loo['corrected_elpd'],loso_rmse=los['rmse'],loso_mae=los['mae'],loso_coverage90=los['coverage90']).items():comp.loc[ind,k]=v
comp.to_csv(O/'BOUNDARY_MODEL_COMPARISON.csv',index=False)
(O/'results/all_component_repairs.json').write_text(json.dumps(repairs,indent=2))
print('ALL COMPONENT REPAIRS AND PREDICTIVE REFRESH COMPLETE',len(repairs))
