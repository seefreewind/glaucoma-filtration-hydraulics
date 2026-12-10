import os,json,gc
os.environ['OMP_NUM_THREADS']='2'
from pathlib import Path
import arviz as az,numpy as np,pandas as pd
O=Path('revisions/BMMB_Discussion_Mechanistic_Revision_R2');rows=[]
for b in ['S0','S1']:
 for path in sorted((O/'results'/b).glob('*.nc')):
  if path.name.startswith('._') or '_attempt' in path.stem or '_component_repair' in path.stem:continue
  dest=path.with_name(path.stem+'_all_diagnostics.json')
  if dest.exists():rec=json.loads(dest.read_text())
  else:
   idat=az.from_netcdf(path);names=[x for x in idat.posterior.data_vars if x!='mu_iop'];s=az.summary(idat,var_names=names,round_to='none',hdi_prob=.9)
   bd=np.asarray(az.bfmi(idat));rec=dict(boundary=b,fit=path.stem,chains=int(idat.posterior.sizes['chain']),draws_per_chain=int(idat.posterior.sizes['draw']),max_rhat=float(s.r_hat.max()),min_bulk=float(s.ess_bulk.min()),min_tail=float(s.ess_tail.min()),divergences=int(idat.sample_stats.diverging.sum()),depth_hits=int((idat.sample_stats.n_steps>=4095).sum()),min_bfmi=float(bd.min()),finite=bool(np.isfinite(s[['r_hat','ess_bulk','ess_tail']]).all().all()),worst_rhat=s.r_hat.idxmax(),worst_bulk=s.ess_bulk.idxmin(),worst_tail=s.ess_tail.idxmin())
   rec['pass']=bool(rec['chains']==4 and rec['max_rhat']<=1.01 and min(rec['min_bulk'],rec['min_tail'])>=400 and rec['divergences']==0 and rec['depth_hits']==0 and rec['min_bfmi']>=.3 and rec['finite'])
   dest.write_text(json.dumps(rec,indent=2));s.to_csv(path.with_name(path.stem+'_all_components.csv'));del idat,s;gc.collect()
  rows.append(rec)
f=pd.DataFrame(rows);f.to_csv(O/'results/ALL_ACCEPTED_FIT_DIAGNOSTICS.csv',index=False)
print('Accepted fits checked',len(f),'failed',len(f[~f['pass']]))
print(f[~f['pass']].to_string(index=False))
