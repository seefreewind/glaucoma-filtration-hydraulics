from pathlib import Path
import hashlib,json
O=Path(__file__).resolve().parents[1]
def included(p):
 return p.is_file() and p.name!='.DS_Store' and not any(x.startswith('._') for x in p.relative_to(O).parts) and p!=O/'SHA256_MANIFEST.json'
paths=sorted(p for p in O.rglob('*') if included(p))
out={};total=0
for p in paths:
 before=p.stat();h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 after=p.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),str(p)
 out[str(p.relative_to(O))]=h.hexdigest();total+=after.st_size
assert set(out)=={str(p.relative_to(O)) for p in O.rglob('*') if included(p)}
(O/'SHA256_MANIFEST.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'sealed_files':len(out),'bytes':total,'manifest_sha256':hashlib.sha256((O/'SHA256_MANIFEST.json').read_bytes()).hexdigest()}))
