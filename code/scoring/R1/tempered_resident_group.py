from pathlib import Path
import sys,json,runpy,contextlib,gc,signal
O=Path(__file__).resolve().parents[1];b,bd=sys.argv[1:3];D=O/'results/tempered'/b/bd
for key in ['transient','static','ablation']:
 for lam in [.25,.5,.75]:
  out=D/key;out.mkdir(parents=True,exist_ok=True);jp=out/(str(lam)+'.json')
  if not jp.exists():
   print('START',b,bd,key,lam,flush=True)
   sys.argv=[str(O/'code/tempered_fit.py'),'--branch',b,'--boundary',bd,'--model',key,'--lam',str(lam)]
   def timeout(sig,frame):raise TimeoutError('Fixed30minute sampling cap')
   signal.signal(signal.SIGALRM,timeout);signal.alarm(1800)
   with (out/(str(lam)+'.log')).open('a') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
    ns=runpy.run_path(str(O/'code/tempered_fit.py'),run_name='__main__');ns['idat'].close();del ns
   signal.alarm(0)
   import jax
   jax.clear_caches();gc.collect()
  d=json.loads(jp.read_text());print('CHECK',b,bd,key,lam,d['qualified'],flush=True)
  if not d['qualified']:raise RuntimeError('Intermediate MCMC gate failed: '+str(jp))
 path=out/'SEGMENTED_RESULT.json'
 if path.exists():r=json.loads(path.read_text());passed=r['qualified']
 else:
  from segmented import score
  passed,r=score(b,bd,key)
 print('SEGMENTED',r,flush=True)
 if not passed:raise RuntimeError('Segmented score gate failed: '+str(path))
