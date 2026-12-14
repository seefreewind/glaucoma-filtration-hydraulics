from pathlib import Path
import json,hashlib,sys
O=Path(__file__).resolve().parents[1];ROOT=O.parents[1];P=O.parent/'BMMB_MMC_Covariate_Provenance_and_Robustness'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
sets=[(ROOT,json.loads((P/'Manifests/SHA256_MANIFEST.json').read_text())),(ROOT/'revisions/BMMB_Final_Reference_Audit_and_Correction',json.loads((ROOT/'revisions/BMMB_Final_Reference_Audit_and_Correction/Manifests/OUTPUT_SHA256.json').read_text())),(P,json.loads((P/'SHA256_MANIFEST.json').read_text()))]
sets.append((O.parent/'BMMB_MMC_R1_Maheshwari_Joint_Score_Qualification',json.loads((O.parent/'BMMB_MMC_R1_Maheshwari_Joint_Score_Qualification/SHA256_MANIFEST.json').read_text())))
sets.append((O.parent/'BMMB_MMC_R2_Residual_Fold_Score_Qualification',json.loads((O.parent/'BMMB_MMC_R2_Residual_Fold_Score_Qualification/SHA256_MANIFEST.json').read_text())))
out=[]
for base,h in sets:
 bad=[n for n,v in h.items() if not (base/n).exists() or sha(base/n)!=v];out.append(dict(base=str(base),files=len(h),bad=bad,passed=not bad))
p=O/'HISTORY_VERIFICATION.json';d=json.loads(p.read_text()) if p.exists() else {};d[sys.argv[1]]=out;p.write_text(json.dumps(d,indent=2));assert all(x['passed'] for x in out);print(sys.argv[1],[(x['files'],x['passed']) for x in out],flush=True)
