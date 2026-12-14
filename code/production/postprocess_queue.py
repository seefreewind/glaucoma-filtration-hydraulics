from pathlib import Path
import subprocess,time,sys,json
O=Path(__file__).resolve().parents[1];ROOT=O.parents[1]
while not (O/'results/QUEUE_COMPLETED.json').exists():
 failures=list((O/'results').rglob('*_FULL_FAILURE.json'));failures=[p for p in failures if not p.name.startswith('._')]
 if failures:raise RuntimeError('Full-model qualification failure requires diagnosis: '+str(failures))
 time.sleep(30)
q=json.loads((O/'results/QUEUE_COMPLETED.json').read_text());assert q['accepted']==114 and q['failed']==0
for name in ['aggregate.py','validate_outputs.py','mechanics.py','predictive_mc_qa.py','report_results.py']:
 print('START',name,flush=True)
 with (O/'results'/('POST_'+name+'.log')).open('w') as f:
  rc=subprocess.run([str(ROOT/'.venv/bin/python'),'-B',str(O/'code'/name)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
 if rc:raise RuntimeError('Postprocessing failed: '+name)
 print('DONE',name,flush=True)
(O/'results/POSTPROCESSING_COMPLETED.json').write_text(json.dumps({'status':'AWAITING_MANUAL_SCIENTIFIC_DECISION','unix':time.time()},indent=2))
