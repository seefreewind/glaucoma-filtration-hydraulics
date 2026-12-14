from pathlib import Path
import argparse,sys,runpy,json,gc,time,csv,contextlib
O=Path(__file__).resolve().parents[1];p=argparse.ArgumentParser();p.add_argument('--branch');p.add_argument('--boundary');a=p.parse_args();branch=a.branch;boundary=a.boundary
rows=list(csv.DictReader(open(O/'data/H0_frozen_master.csv')));studies=sorted(set(r['study_id'] for r in rows));studies=[s for s in studies if not(branch=='M3_NO_MMC' and s=='SHEYBANI_2023_36972738')]
jobs=[(k,'FULL') for k in ['transient','static','ablation']]+[(k,s) for k in ['transient','static','ablation'] for s in studies];states=[]
for key,held in jobs:
 D=O/'results'/branch/boundary;base=D/(key+'_'+held);jp=base.with_suffix('.json');pred=D/(key+'_'+held+('_training.json' if held=='FULL' else '_prediction.json'))
 if jp.exists() and pred.exists() and json.loads(jp.read_text()).get('converged'):status='ACCEPTED_RESUMED'
 else:
  print('RESIDENT_START',branch,boundary,key,held,flush=True)
  sys.argv=[str(O/'code/fit_worker.py'),'--branch',branch,'--boundary',boundary,'--key',key,'--held',held]
  # The production worker code and seed are unchanged. Boundary is constant in this process.
  with base.with_suffix('.log').open('a') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
   ns=runpy.run_path(str(O/'code/extended_worker.py'),run_name='__main__')
   if 'idat' in ns:ns['idat'].close()
   del ns
  # Release all JAX compilations/arrays between independent fits; no compiled boundary/data is reused.
  if 'jax' in sys.modules:sys.modules['jax'].clear_caches()
  gc.collect();status='ACCEPTED'
 states.append(dict(branch=branch,boundary=boundary,model=key,held=held,status=status))
 with (O/'results'/f'QUEUE_STATUS_{branch}_{boundary}.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(states[0]));w.writeheader();w.writerows(states)
 print(status,branch,boundary,key,held,flush=True)
