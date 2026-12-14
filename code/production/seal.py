from pathlib import Path
import json,hashlib
O=Path(__file__).resolve().parents[1]
assert (O/'Reports/FINAL_SCIENTIFIC_DECISION.md').exists() and (O/'Reports/FINAL_QA_REPORT.md').exists() and (O/'Release_Candidate/CANDIDATE_SHA256.json').exists()
hist=json.loads((O/'HISTORY_VERIFICATION.json').read_text());assert hist['start']['passed'] and hist['end']['passed'];assert json.loads((O/'results/POSTERIOR_SERIALIZATION_VALIDATED.json').read_text())['all_pass']
manifest=O/'SHA256_MANIFEST.json';files=sorted(p for p in O.rglob('*') if p.is_file() and p!=manifest and not any(part.startswith('._') for part in p.relative_to(O).parts));out={};total=0
for p in files:
 before=p.stat();h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 after=p.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'File changed while sealing: '+str(p)
 out[str(p.relative_to(O))]=h.hexdigest();total+=after.st_size
manifest.write_text(json.dumps(out,ensure_ascii=False,indent=2));print('Task sealed',len(out),'files',total,'bytes; rootmanifest excludes itself and filesystem AppleDouble metadata')
