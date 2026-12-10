import time,subprocess,sys
from pathlib import Path
O=Path('revisions/BMMB_Discussion_Mechanistic_Revision_R2');marker=O/'results/P0_COMPUTE_COMPLETED.json';start=time.time()
while not marker.exists():
 if time.time()-start>3600:raise TimeoutError('Primary CV not completed within monitoring window')
 time.sleep(20)
for script in ['audit_all_fits.py','repair_component_diagnostics.py','audit_all_fits.py','write_boundary_report.py']:
 print('AUDIT STEP',script,flush=True);subprocess.run([sys.executable,str(O/'code'/script)],check=True)
(O/'results/P0_AUDIT_READY_FOR_REVIEW.json').write_text('{"status":"all fits and predictive summaries audited; manual scientific gate review pending"}')
print('P0 AUDIT READY FOR SCIENTIFIC REVIEW',flush=True)
