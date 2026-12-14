from pathlib import Path
import json,hashlib,sys
O=Path(__file__).resolve().parents[1];P=O.parent/'BMMB_Final_Reference_Audit_and_Correction';manifest=P/'Manifests/OUTPUT_SHA256.json';h=json.loads(manifest.read_text());bad=[];missing=[]
for n,v in h.items():
 p=P/n
 if not p.exists():missing.append(n);continue
 digest=hashlib.sha256(p.read_bytes()).hexdigest()
 if digest!=v:bad.append(n)
p=O/'Manifests/PREDECESSOR_OUTPUT_VERIFICATION.json';d=json.loads(p.read_text()) if p.exists() else {};phase=sys.argv[1] if len(sys.argv)>1 else 'initial_supplementary_check';d[phase]={'files':len(h),'mismatches':bad,'missing':missing,'passed':not bad and not missing,'reference':str(manifest),'scope':'Additional preceding-reference-audit outputs beyond the8606historical manifest; this initial supplementary check occurred during full-fit phase, not before first fit.'};p.write_text(json.dumps(d,indent=2));print(phase,len(h),'mismatches',len(bad),'missing',len(missing))
