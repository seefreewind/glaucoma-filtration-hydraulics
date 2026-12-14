from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd,xarray as xr
O=Path(__file__).resolve().parents[1];P=O.parent/'BMMB_MMC_Covariate_Provenance_and_Robustness';R1=O.parent/'BMMB_MMC_R1_Maheshwari_Joint_Score_Qualification';R2=O.parent/'BMMB_MMC_R2_Residual_Fold_Score_Qualification';sid='INN005_BAKER2021_PANARELLI2024'
scores=pd.read_csv(R2/'Reports/FINAL_M2_M3_LOSO_SCORES.csv');master=P/'data/H0_frozen_master.csv';data=pd.read_csv(master);dh=hashlib.sha256(master.read_bytes()).hexdigest();assert dh==json.loads((P/'SHA256_MANIFEST.json').read_text())['data/H0_frozen_master.csv']
expect=set()
for branch in ['M2','M3_NO_MMC']:
 studies=set(data.study_id)-({'SHEYBANI_2023_36972738'} if branch=='M3_NO_MMC' else set())
 for s in studies:
  for bd in ['S0','S1']:
   for k in ['transient','static','ablation']:expect.add((branch,bd,s,k))
assert set(zip(scores.branch,scores.boundary,scores.study,scores.model))==expect and len(scores)==len(expect)==102
old=pd.read_csv(R1/'Reports/OTHER_FOLD_RETAINED_SCORE_ERROR.csv');mah=pd.read_csv(R1/'Reports/MAHESHWARI_REFINED_JOINT_SCORES.csv');five=pd.read_csv(R2/'Reports/FIVE_UNIT_NUMERICAL_QUALIFICATION.csv');e=pd.read_csv(R2/'Reports/FIVE_UNIT_EXISTING_ENDPOINT_AUDIT.csv');links=pd.read_csv(R1/'Reports/SEGMENTED_BRIDGE_OVERLAP_DIAGNOSTICS.csv');rows=[]
for r in scores.itertuples():
 f=P/'results'/r.branch/r.boundary/(r.model+'_'+r.study+'.nc');d=json.loads(f.with_suffix('.json').read_text());fitok=bool(d['converged'] and d['finite'] and d['max_rhat']<=1.01 and min(d['min_bulk'],d['min_tail'])>=400 and d['min_bfmi']>=.3 and d['divergences']==d['depth_hits']==0)
 raw=data[~data.study_id.eq(r.study)&(~data.study_id.eq('SHEYBANI_2023_36972738') if r.branch=='M3_NO_MMC' else True)];nobs=int((raw.time_day>0).sum())
 with xr.open_dataset(f,group='posterior') as ds:
  assert ds.sizes['chain']==4 and ds.sizes['draw']==d['draws_per_chain'];assert ds.mu_iop.shape[-1]==nobs==d['n_obs'];assert ds.z_study_r.shape[-1]==raw.study_id.nunique();assert ds.z_arm_r.shape[-1]==raw[['study_id','arm_id']].drop_duplicates().shape[0];assert not any(n in ds for n in ['gamma_r_mmc','eta_r_inj'])
 if r.method=='R1_MAHESHWARI_SEGMENTED':
  x=mah[(mah.branch==r.branch)&(mah.boundary==r.boundary)&(mah.model==r.model)].iloc[0];l=links[(links.branch==r.branch)&(links.boundary==r.boundary)&(links.model==r.model)];assert len(l)==12
  ok=bool(x.qualified and x.MCSE<=.25 and x.chain_range<=1 and x.seed_range<=.5 and l.qualified.all() and min(l.bridge_ESS0.min(),l.bridge_ESS1.min())>=100 and max(l.max_chain_share0.max(),l.max_chain_share1.max())<=.6 and l.chain_range.max()<=1 and l.iterations.max()<200);score=x.log_score;mc=x.MCSE;basis='R1_SEGMENTED_BRIDGE_CELL_AND_LINK_GATES';source=R1/'Reports/MAHESHWARI_REFINED_JOINT_SCORES.csv';auditmc=mc
 elif r.method=='EXISTING_ENDPOINT_BRIDGE':
  x=five[(five.branch==r.branch)&(five.boundary==r.boundary)&(five.study==r.study)&(five.model==r.model)].iloc[0];g=e[e.unit_id==x.unit_id];assert len(g)==3
  ok=bool(x.qualified and x.MCSE<=.25 and x.chain_range<=1 and x.seed_range<=.5 and min(g.bridge_ESS0.min(),g.bridge_ESS1.min())>=100 and max(g.max_chain_share0.max(),g.max_chain_share1.max())<=.6 and g.fixed_iterations.max()<200 and g.solver_error.max()<1e-7);score=x.log_score;mc=x.MCSE;basis='R2_EXISTING_ENDPOINT_BRIDGE_GATES';source=R2/'Reports/FIVE_UNIT_NUMERICAL_QUALIFICATION.csv';auditmc=mc
 else:
  assert r.method=='RETAINED_ORIGINAL_R1_QUALIFIED';x=old[(old.branch==r.branch)&(old.boundary==r.boundary)&(old.study==r.study)&(old.model==r.model)].iloc[0];ok=bool(x.qualified and x.MCSE<=.25 and x.chain_range_max<=1 and x.seed_range<=.5 and abs(x.original_minus_audit)<=max(.5,3*x.MCSE));score=x.original_score;mc=x.retained_original_MCSE_estimate;basis='R1_SAVED_32_VECTOR_AUDIT_AND_ORIGINAL_CONSISTENCY';source=R1/'Reports/OTHER_FOLD_NUMERICAL_QUALIFICATION.csv';auditmc=x.MCSE
 assert abs(score-r.candidate_score)<1e-11 and abs(mc-r.MCSE)<1e-11 and bool(r.qualified)==ok
 rows.append(dict(branch=r.branch,boundary=r.boundary,study=r.study,model=r.model,score=r.joint_lpd,numerical_error_used_in_totals=mc,qualification_MCSE=auditmc,qualification_basis=basis,qualification_source=str(source),source_posterior=str(f),data_sha256=dh,original_sampler_qualified=fitok,existing_cell_qualified=ok,metadata_and_score_source_consistent=True,target_C1=(r.branch=='M2' and r.boundary=='S1' and r.study==sid and r.model=='ablation')))
 print('READ_ONLY',r.branch,r.boundary,r.model,r.study,flush=True)
pd.DataFrame(rows).to_csv(O/'Reports/EXISTING_102_SOURCE_AUDIT.csv',index=False)
assert all(r['original_sampler_qualified'] and r['existing_cell_qualified'] for r in rows)
(O/'results/READ_ONLY_102_AUDIT_FINISHED.json').write_text(json.dumps(dict(cells=102,M2=54,M3=48,all_sources_consistent=True,data_sha256=dh,new_integrations=0,new_fits=0),indent=2))
