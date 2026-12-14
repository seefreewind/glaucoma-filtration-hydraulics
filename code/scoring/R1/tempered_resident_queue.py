from pathlib import Path
import subprocess,time,json,sys,hashlib
O=Path(__file__).resolve().parents[1];ROOT=O.parents[1];pid=int(sys.argv[1])
while True:
 r=subprocess.run(['ps','-o','stat=','-p',str(pid)],capture_output=True,text=True)
 if not r.stdout.strip() or r.stdout.strip().startswith('Z'):break
 time.sleep(10)
for n,h in json.loads((O/'Manifests/TEMPERED_EXECUTION_FREEZE.json').read_text()).items():assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
for b,bd in [('M2','S0'),('M2','S1'),('M3_NO_MMC','S0'),('M3_NO_MMC','S1')]:
 print('GROUP',b,bd,flush=True)
 rc=subprocess.call([str(ROOT/'.venv/bin/python'),'-B',str(O/'code/tempered_resident_group.py'),b,bd],cwd=ROOT)
 fits=[p for p in (O/'results/tempered').rglob('*.json') if p.name in ['0.25.json','0.5.json','0.75.json']];assert len(fits)<=36
 if rc:
  (O/'results/TEMPERED_FINISHED.json').write_text(json.dumps({'qualified':False,'new_fits_attempted':len(fits),'stop':'resident group halted at fixed MCMC/score gate; inspect retained logs','cell':[b,bd],'returncode':rc},indent=2));sys.exit(0)
results=[json.loads(p.read_text()) for p in (O/'results/tempered').rglob('SEGMENTED_RESULT.json') if not p.name.startswith('._')];assert len(results)==12 and all(r['qualified'] for r in results)
(O/'results/TEMPERED_FINISHED.json').write_text(json.dumps({'qualified':True,'new_fits_attempted':36,'cells':results},indent=2));print('ALL36TEMPEREDFITSAND12SCORESQUALIFIED',flush=True)
