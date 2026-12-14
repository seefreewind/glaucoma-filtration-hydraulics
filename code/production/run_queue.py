from pathlib import Path
import subprocess,json,time,csv,hashlib,sys
O=Path(__file__).resolve().parents[1];ROOT=O.parents[1];hist=json.loads((O/'Manifests/HISTORY_VERIFICATION.json').read_text());assert hist['start']['passed'] and hist['start']['files']==8606
c=json.loads((O/'Manifests/CONTRACT_FREEZE.json').read_text());assert hashlib.sha256(Path(c['file']).read_bytes()).hexdigest()==c['sha256']
rows=list(csv.DictReader(open(O/'data/H0_frozen_master.csv')));studies=sorted(set(r['study_id'] for r in rows));jobs=[]
for branch in ['M2','M3_NO_MMC']:
 for boundary in ['S0','S1']:
  for key in ['transient','static','ablation']:jobs.append((branch,boundary,key,'FULL'))
for branch in ['M2','M3_NO_MMC']:
 for boundary in ['S0','S1']:
  for key in ['transient','static','ablation']:
   for sid in studies:
    if branch=='M3_NO_MMC' and sid=='SHEYBANI_2023_36972738':continue
    jobs.append((branch,boundary,key,sid))
assert len(jobs)==114
files=[O/'code/fit_worker.py',O/'code/mmc_models.py',O/'code/held_predictions.py',O/'data/H0_frozen_master.csv',O/'Reports/MMC_REMEDIATION_ANALYSIS_CONTRACT.md']
(O/'Manifests/COMPUTATION_FREEZE.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
state=[]
for i,(branch,boundary,key,held) in enumerate(jobs):
 D=O/'results'/branch/boundary;D.mkdir(parents=True,exist_ok=True);base=D/(key+'_'+held);log=base.with_suffix('.log');jp=base.with_suffix('.json');pred=D/(key+'_'+held+('_training.json' if held=='FULL' else '_prediction.json'))
 if jp.exists() and pred.exists() and json.loads(jp.read_text()).get('converged'):rc=0;status='ACCEPTED_RESUMED'
 else:
  print('QUEUE',i+1,len(jobs),branch,boundary,key,held,flush=True)
  with log.open('a') as f:rc=subprocess.run([str(ROOT/'.venv/bin/python'),'-B',str(O/'code/fit_worker.py'),'--branch',branch,'--boundary',boundary,'--key',key,'--held',held],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT).returncode
  status='ACCEPTED' if rc==0 else 'FAILED'
 state.append(dict(order=i+1,branch=branch,boundary=boundary,model=key,held=held,status=status,exit_code=rc))
 with (O/'results/QUEUE_STATUS.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(state[0]));w.writeheader();w.writerows(state)
 print(status,i+1,len(jobs),flush=True)
 # Full-model failure blocks same branch formal predictive inference. Keep other work; never qualify failed output.
 if held=='FULL' and rc!=0:
  (D/(key+'_FULL_FAILURE.json')).write_text(json.dumps({'status':'STOPPED_FOR_DIAGNOSIS','log':str(log)}));sys.exit(rc)
(O/'results/QUEUE_COMPLETED.json').write_text(json.dumps({'jobs':len(jobs),'accepted':sum(r['exit_code']==0 for r in state),'failed':sum(r['exit_code']!=0 for r in state),'unix':time.time()},indent=2))
