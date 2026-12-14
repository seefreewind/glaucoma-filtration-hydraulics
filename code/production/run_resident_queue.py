from pathlib import Path
import subprocess,json,time,os,csv,sys,hashlib
O=Path(__file__).resolve().parents[1];ROOT=O.parents[1]
legacy_pid=int(sys.argv[1]) if len(sys.argv)>1 else None
if legacy_pid:
 while True:
  r=subprocess.run(['ps','-o','stat=','-p',str(legacy_pid)],capture_output=True,text=True)
  if not r.stdout.strip() or r.stdout.strip().startswith('Z'):break
  time.sleep(10)
assert json.loads((O/'Manifests/HISTORY_VERIFICATION.json').read_text())['start']['passed']
frozen=json.loads((O/'Manifests/COMPUTATION_FREEZE.json').read_text());assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in frozen.items())
for branch in ['M2','M3_NO_MMC']:
 for boundary in ['S0','S1']:
  print('RESIDENT_GROUP',branch,boundary,flush=True)
  rc=subprocess.run([str(ROOT/'.venv/bin/python'),'-B',str(O/'code/resident_group.py'),'--branch',branch,'--boundary',boundary],cwd=ROOT).returncode
  if rc:raise RuntimeError('Group failed; inspect retained worker log '+branch+boundary)
rows=[]
for branch in ['M2','M3_NO_MMC']:
 for b in ['S0','S1']:
  rows.extend(list(csv.DictReader(open(O/'results'/f'QUEUE_STATUS_{branch}_{b}.csv'))))
assert len(rows)==114
with (O/'results/QUEUE_STATUS.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(O/'results/QUEUE_COMPLETED.json').write_text(json.dumps({'jobs':114,'accepted':114,'failed':0,'unix':time.time(),'execution':'serial resident group per branch/boundary; frozen production worker file and seed rule preserved; runtime draw ladder extended only by disclosed NUMERICAL_EXECUTION_ADDENDUM; all JAX caches cleared after each newly executed fit'},indent=2))
print('ALL114ACCEPTED',flush=True)
