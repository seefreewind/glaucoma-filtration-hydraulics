"""Portable verification of frozen summaries. No model fitting, random sampling or new scientific scenario."""
from pathlib import Path
import hashlib,json,shutil,runpy
import numpy as np,pandas as pd
BASE=Path(__file__).resolve().parent
OUT=BASE/'reproduced';OUT.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((BASE/'CANDIDATE_SHA256.json').read_text());bad=[n for n,h in manifest.items()if not(BASE/n).is_file()or sha(BASE/n)!=h];assert not bad,bad
s=pd.read_csv(BASE/'Tables/Table_S6_scores.csv');q=pd.read_csv(BASE/'figures/data/Table2A_scores.csv');rows=[]
for r in q.itertuples():
 z=s[(s.branch==r.branch)&(s.boundary==r.boundary)];p=z.pivot(index='study',columns='model',values='joint_lpd');e=z.pivot(index='study',columns='model',values='MCSE');c=r.comparison.split('_minus_')[1];d=p.transient-p[c]
 v=[d.sum(),np.sqrt(len(d)*d.var(ddof=1)),np.sqrt((e.transient**2+e[c]**2).sum())];t=[r.delta_ELPD,r.study_SE,r.numerical_MCSE];assert np.allclose(v,t,rtol=0,atol=1e-10)
 rows.append({'branch':r.branch,'boundary':r.boundary,'comparison':r.comparison,'delta_ELPD':float(v[0]),'study_SE':float(v[1]),'numerical_error':float(v[2])})
pd.DataFrame(rows).to_csv(OUT/'eight_comparisons.csv',index=False)
obs=pd.read_csv(BASE/'figures/data/MMC_CORRECTED_LOSO_RESULTS.csv');m=pd.read_csv(BASE/'figures/data/Table2B_metrics.csv');m=m[m.stratum=='all']
for r in m.itertuples():
 z=obs[(obs.branch==r.branch)&(obs.boundary==r.boundary)&(obs.model==r.model)];err=z.predicted-z.observed
 assert np.allclose([np.sqrt((err**2).mean()),err.abs().mean(),z.covered.mean()],[r.RMSE,r.MAE,r.coverage90],atol=1e-12,rtol=0)
p=pd.read_csv(BASE/'Tables/Table_S12_full_posteriors.csv');nquant=0
for (branch,b,model),g in p.groupby(['branch','boundary','model']):
 with np.load(BASE/f'posterior_summaries/{branch}_{b}_{model}.npz')as ar:
  for r in g.itertuples():
   a=ar[r.parameter];a=a.reshape(a.shape[0]*a.shape[1],-1)[:,r.component];qq=np.quantile(a,[.05,.5,.95]);assert np.allclose(qq,[r.lo90,r.median,r.hi90],atol=1e-10,rtol=0);nquant+=1
# Run plotting code only in the reproduction output tree, preserving packaged exports.
fig=OUT/'figures';(fig/'code').mkdir(parents=True,exist_ok=True);shutil.copytree(BASE/'figures/data',fig/'data',dirs_exist_ok=True);shutil.copy2(BASE/'figures/code/plot_figures.py',fig/'code/plot_figures.py');runpy.run_path(str(fig/'code/plot_figures.py'),run_name='__main__')
r={'hashes_checked':len(manifest),'all_hashes_match':True,'independent_comparisons':len(rows),'pooled_predictive_metrics':len(m),'posterior_components_verified':nquant,'figures_regenerated':6,'new_MCMC':0,'new_scientific_simulation':0,'status':'PASS'}
(OUT/'REPRODUCTION_RESULT.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
