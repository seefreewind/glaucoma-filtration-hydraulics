from pathlib import Path
import subprocess,json,time,sys
from segmented import score
O=Path(__file__).resolve().parents[1];ROOT=O.parents[1]
# Reuse all direct augmented endpoints; wait until its immutable outputs are complete.
while not (O/'results/SCORING_COMPLETE.json').exists():time.sleep(15)
order=[('M2','S1','transient')]+[(b,s,k) for b in ['M2','M3_NO_MMC'] for s in ['S0','S1'] for k in ['transient','static','ablation'] if (b,s,k)!=('M2','S1','transient')];count=0;out=[]
for b,bd,k in order:
 for lam in [.25,.5,.75]:
  D=O/'results/tempered'/b/bd/k;D.mkdir(parents=True,exist_ok=True)
  with (D/(str(lam)+'.log')).open('w') as f:
   try:rc=subprocess.run([str(ROOT/'.venv/bin/python'),'-B',str(O/'code/tempered_fit.py'),'--branch',b,'--boundary',bd,'--model',k,'--lam',str(lam)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=1800).returncode
   except subprocess.TimeoutExpired:rc=124
  count+=1
  if rc or not json.loads((D/(str(lam)+'.json')).read_text())['qualified']:
   (O/'results/TEMPERED_FINISHED.json').write_text(json.dumps({'qualified':False,'new_fits_attempted':count,'stop':'intermediate sampling/diagnostics failed','cell':[b,bd,k],'lambda':lam,'returncode':rc},indent=2));sys.exit(0)
  print('FIT',b,bd,k,lam,flush=True)
 passed,r=score(b,bd,k);out.append(r);print('SCORE',r,flush=True)
 if not passed:
  (O/'results/TEMPERED_FINISHED.json').write_text(json.dumps({'qualified':False,'new_fits_attempted':count,'stop':'segmented score precision gate failed','result':r},indent=2));sys.exit(0)
(O/'results/TEMPERED_FINISHED.json').write_text(json.dumps({'qualified':True,'new_fits_attempted':count,'cells':out},indent=2))
