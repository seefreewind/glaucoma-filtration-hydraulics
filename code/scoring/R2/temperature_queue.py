from pathlib import Path
import subprocess,sys,json,time,csv,datetime,hashlib
O=Path(__file__).resolve().parents[1]
u=list(csv.DictReader((O/'Reports/FIVE_REMAINING_SCORE_UNITS.csv').open()));q=list(csv.DictReader((O/'Reports/FIVE_UNIT_ZERO_FIT_QUALIFICATION.csv').open()));eligible={r['unit_id'] for r in q if r['status']=='ADDITIONAL_TEMPERATURE_REQUIRED'}
assert len(q)==5 and len(eligible)<=5
runs=[];cells=[]
for r in u:
 unit=r['unit_id']
 if unit not in eligible:continue
 failed=False
 for lam in [.25,.5,.75]:
  target=f'{unit}_lambda_{lam}';base=O/'results/tempered'/unit;base.mkdir(parents=True,exist_ok=True);out=base/(str(lam)+'.json');assert not out.exists()
  start=datetime.datetime.now(datetime.timezone.utc).isoformat();t=time.monotonic();print('START',target,flush=True)
  with (base/(str(lam)+'.log')).open('w') as log:
   try:
    proc=subprocess.run([sys.executable,'-B',str(O/'code/tempered_fit.py'),'--unit',unit,'--study',r['study'],'--branch',r['branch'],'--boundary',r['boundary'],'--model',r['model'],'--lam',str(lam)],stdout=log,stderr=subprocess.STDOUT,timeout=1800);code=proc.returncode
   except subprocess.TimeoutExpired:code='TIMEOUT'
  saved=out.exists();diag=json.loads(out.read_text()) if saved else {};ok=code==0 and saved and diag['qualified'];runs.append(dict(target_id=target,unit_id=unit,study=r['study'],branch=r['branch'],boundary=r['boundary'],model=r['model'],temperature=lam,seed=6100000+int(hashlib.sha256((unit+r['branch']+r['boundary']+r['study']+r['model']+str(lam)).encode()).hexdigest()[:7],16)%1000000,start_utc=start,end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seconds=time.monotonic()-t,sampling_calls=1,returncode=code,saved_posterior=(base/(str(lam)+'.nc')).exists(),diagnostic_saved=saved,passed=ok,**{k:diag.get(k) for k in ['max_rhat','min_bulk','min_tail','min_bfmi','divergences','depth_hits','log_joint_scaling_error']}))
  import pandas as pd
  pd.DataFrame(runs).to_csv(O/'Reports/FIVE_UNIT_INTERMEDIATE_TEMPERATURE_RUNS.csv',index=False);print('CHECK',target,ok,flush=True)
  if not ok:failed=True;break
 if not failed:
  from segmented import score
  ok,result=score(unit);cells.append(result);print('SEGMENTED',result,flush=True)
 else:cells.append(dict(unit_id=unit,qualified=False,reason='Intermediate target failed; no retry'))
(O/'results/TEMPERATURE_FINISHED.json').write_text(json.dumps({'eligible_units':sorted(eligible),'sampling_invocations':len(runs),'unique_targets':len(runs),'technical_restarts':0,'cells':cells},indent=2))
