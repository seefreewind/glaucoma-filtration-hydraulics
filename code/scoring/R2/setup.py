from pathlib import Path
import json,hashlib,shutil
import pandas as pd
O=Path(__file__).resolve().parents[1];ROOT=O.parents[1];P=O.parent/'BMMB_MMC_Covariate_Provenance_and_Robustness';R1=O.parent/'BMMB_MMC_R1_Maheshwari_Joint_Score_Qualification'
q=pd.read_csv(R1/'Reports/OTHER_FOLD_NUMERICAL_QUALIFICATION.csv');q=q[~q.qualified].copy();assert len(q)==5
proposal=(R1/'Reports/BOUNDED_REMAINING_SCORE_REMEDIATION_PROPOSAL.md').read_text()
for i,row in enumerate(q.itertuples(),1):
 assert f'| {row.branch} | {row.boundary} | {row.study} | {row.model} |' in proposal
q['unit_id']=['U'+str(i) for i in range(1,6)]
q['model_comparison']=q.model.map({'transient':'transient_minus_static;transient_minus_ablation','ablation':'transient_minus_ablation'})
q['existing_endpoint_posterior']=[str(P/'results'/r.branch/r.boundary/(r.model+'_'+r.study+'.nc')) for r in q.itertuples()]
q['full_endpoint_posterior']=[str(P/'results'/r.branch/r.boundary/(r.model+'_FULL.nc')) for r in q.itertuples()]
q['failure_reason']=[';'.join(([f'MCSE {r.MCSE:.8f}>0.25'] if r.MCSE>.25 else [])+([f'chain range {r.chain_range_max:.8f}>1'] if r.chain_range_max>1 else [])+([f'original score inconsistency {abs(r.original_minus_audit):.8f}>{max(.5,3*r.MCSE):.8f}'] if abs(r.original_minus_audit)>max(.5,3*r.MCSE) else [])) for r in q.itertuples()]
q['previous_qualification_threshold']='MCSE<=0.25;chain range<=1;seed range<=0.5;original difference<=max(0.5,3*MCSE)'
q['proposed_remediation']='Existing augmented endpoints first; only if bridge gates fail use fixed lambda 0.25/0.5/0.75'
q['maximum_additional_temperature_targets']=3
assert all(Path(f).is_file() for f in q.existing_endpoint_posterior)
q.to_csv(O/'Reports/FIVE_REMAINING_SCORE_UNITS.csv',index=False)
for n in ['bridge.py','tests.py','tests_tempered.py','seal.py']:
 shutil.copyfile(R1/'code'/n,O/'code'/n)
s=(R1/'code/history.py').read_text().replace("out=[]\n", "sets.append((O.parent/'BMMB_MMC_R1_Maheshwari_Joint_Score_Qualification',json.loads((O.parent/'BMMB_MMC_R1_Maheshwari_Joint_Score_Qualification/SHA256_MANIFEST.json').read_text())))\nout=[]\n")
(O/'code/history.py').write_text(s)
seals=[P/'Manifests/SHA256_MANIFEST.json',ROOT/'revisions/BMMB_Final_Reference_Audit_and_Correction/Manifests/OUTPUT_SHA256.json',P/'SHA256_MANIFEST.json',R1/'SHA256_MANIFEST.json']
(O/'Manifests/PROTECTED_SEALS.json').write_text(json.dumps({str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in seals},indent=2))
print(q[['unit_id','branch','boundary','study','model','failure_reason']].to_string(index=False))
