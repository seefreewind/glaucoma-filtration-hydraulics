from pathlib import Path
import json,hashlib
O=Path(__file__).resolve().parents[1];ROOT=O.parents[1];M=O/'Manifests'
h=json.loads((M/'SHA256_MANIFEST.json').read_text());bad=[];missing=[]
for n,v in h.items():
 p=ROOT/n
 if not p.exists():missing.append(n);continue
 s=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):s.update(b)
 if s.hexdigest()!=v:bad.append(n)
d={};d['start']={'files':len(h),'mismatches':bad,'missing':missing,'passed':not bad and not missing};(M/'HISTORY_VERIFICATION.json').write_text(json.dumps(d,indent=2));print(d['start'],flush=True)
