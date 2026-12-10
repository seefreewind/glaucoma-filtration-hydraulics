from pathlib import Path
import hashlib,json,subprocess,sys,time
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
start=time.time();hashes=json.loads((ROOT/'SHA256SUMS.json').read_text())
for n,h in hashes.items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h,n
m=pd.read_csv(ROOT/'data/real/rct_longitudinal_master.csv');base=m[m.time_day==0]
assert len(m)==117 and len(base)==17 and len(m[m.time_day>0])==100
assert m.study_id.nunique()==9 and len(base)==17 and int(base.sample_size_baseline.sum())==1648
p=pd.read_csv(ROOT/'specification/FIXED_PARAMETER_PROVENANCE.csv');assert len(p)==13
R=ROOT/'revisions/BMMB_Discussion_Mechanistic_Revision_R2'
d=pd.read_csv(R/'results/ALL_ACCEPTED_FIT_DIAGNOSTICS.csv');assert len(d)==85 and d['pass'].all()
assert (d.divergences==0).all() and (d.depth_hits==0).all() and (d.max_rhat<=1.01).all() and (d.min_bulk>=400).all() and (d.min_tail>=400).all() and (d.min_bfmi>=.3).all()
contrib=pd.read_csv(ROOT/'frozen_results/LOSO_STUDY_CONTRIBUTION_AUDIT.csv');assert len(contrib)==36 and (contrib.remaining_without_study>0).all()
c=pd.read_csv(R/'BOUNDARY_MODEL_COMPARISON.csv');assert len(c)==6
expected={('S0','transient'):1.826565627277207,('S1','transient'):1.832,('S0','static'):2.337151474262055,('S1','static'):2.334,('S0','ablation'):2.401,('S1','ablation'):2.406}
for (b,model),v in expected.items():assert abs(c[(c.boundary==b)&(c.model==model)].iloc[0].loso_rmse-v)<.00051
res=[128*.00075*(L*.001)/(np.pi*(d*1e-6)**4)*(1e-9/60)/133.322387415 for d,L in [(45,6),(63,6),(70,8.5)]]
assert np.allclose(res,[5.589439030507179,1.454976840511031,1.352364598833991],atol=1e-10)
for r in res:assert np.isclose((1/(1/r+.4))/r,1/(1+r*.4))
for script in ['core_figures.py','threshold_figure.py']:subprocess.run([sys.executable,str(ROOT/'plotting_closure'/script)],cwd=ROOT,check=True)
comparisons=[]
for n in ['Figure_01_Hydraulic_Architecture.csv','Figure_03_Geometric_Sensitivity.csv','Figure_03_panel_c.csv','Figure_03_panel_d.csv','Figure_04_Hydraulic_Benchmark.csv']:
 a=pd.read_csv(ROOT/'Figure_Data'/n);b=pd.read_csv(ROOT/'verification_output/Figure_Data'/n);assert list(a)==list(b) and a.shape==b.shape,n
 for k in a:
  if pd.api.types.is_numeric_dtype(a[k]):assert np.allclose(a[k],b[k],rtol=1e-10,atol=1e-10,equal_nan=True),(n,k)
  else:assert a[k].fillna('').astype(str).equals(b[k].fillna('').astype(str)),(n,k)
 comparisons.append(n)
r={'status':'PASS','hash_files':len(hashes),'clinical_records':117,'postoperative':100,'baseline_eyes':1648,'accepted_fits_checked':85,'model_summaries_checked':6,'regenerated_core_figures':[1,3,4,5],'plot_data_matches':comparisons,'seconds':time.time()-start,'full_inference_executed':False,'variance_recalibration_executed':False,'new_design_simulation_executed':False}
(ROOT/'verification_output/RESULTS.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
