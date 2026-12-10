from pathlib import Path
import json,hashlib
O=Path('revisions/BMMB_R4_1_Bounded_Mean_Drift_Remediation');R4=O.parent/'BMMB_Global_Finalization_R4'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
d=json.loads((R4/'Manifests/SHA256_MANIFEST.json').read_text());d.update({str(p):sha(p) for p in R4.rglob('*') if p.is_file() and not p.name.startswith('._') and '__pycache__' not in p.parts});(O/'SHA256_MANIFEST.json').write_text(json.dumps(d,ensure_ascii=False,indent=2));bad=[p for p,h in d.items() if sha(Path(p))!=h];(O/'HISTORY_VERIFICATION.json').write_text(json.dumps(dict(files_checked=len(d),passed=not bad,mismatches=bad),indent=2));print('Historical verification',len(d),not bad,flush=True)
