from pathlib import Path
import json,hashlib,shutil
O=Path(__file__).resolve().parents[1];ROOT=O.parents[1];M=O/'Manifests';h=json.loads((M/'SHA256_MANIFEST.json').read_text());bad=[];missing=[]
for n,v in h.items():
 p=ROOT/n
 if not p.exists():missing.append(n);continue
 s=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):s.update(b)
 if s.hexdigest()!=v:bad.append(n)
d=json.loads((M/'HISTORY_VERIFICATION.json').read_text());d['end']={'files':len(h),'mismatches':bad,'missing':missing,'passed':not bad and not missing}
# Independent current raw-data equality and prefit code/contract freeze check.
d['raw_clinical_master_unchanged']=hashlib.sha256((ROOT/'data/real/rct_longitudinal_master.csv').read_bytes()).hexdigest()==hashlib.sha256((O/'data/H0_frozen_master.csv').read_bytes()).hexdigest()
frozen=json.loads((M/'COMPUTATION_FREEZE.json').read_text());d['prefit_freeze_unchanged']=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==s for p,s in frozen.items())
d['source_freeze_unchanged']=hashlib.sha256((O/'Reports/ALL_17_ARMS_MMC_PROVENANCE.csv').read_bytes()).hexdigest()==json.loads((M/'MMC_SOURCE_FREEZE.json').read_text())['sha256']
(M/'HISTORY_VERIFICATION.json').write_text(json.dumps(d,indent=2));shutil.copyfile(M/'HISTORY_VERIFICATION.json',O/'HISTORY_VERIFICATION.json');print(d,flush=True)
