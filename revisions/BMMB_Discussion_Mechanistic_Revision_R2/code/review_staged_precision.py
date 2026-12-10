import sys,json
from pathlib import Path
import numpy as np,pandas as pd
O=Path('revisions/BMMB_Discussion_Mechanistic_Revision_R2');sys.path.insert(0,str(Path(__file__).resolve().parent));import staged_engine as e
assert (O/'results/STAGED_DESIGN_COMPLETED.json').exists()
VK='V2b_EncapsulationMixture';rows=[];summary=[]
def run(S):
 out=[]
 for b in ['S0','S1']:
  v=json.loads((O/'results'/b/'variance_recalibration.json').read_text())[VK]
  for j,seed in enumerate([880031,880032,880033]):
   p=e.load_post(O/'results'/b/'transient_full.nc',S,202603+j);c=e.cohort(p,v,500,seed)
   for seal,scale in [('ideal',0.),('posterior_pf',1.)]:
    ref=e.metrics(c,1,1,scale,boundary=b)
    for day in [21,30]:
     m=e.metrics(c,5.589439,day,scale,boundary=b)
     for k in ['P_AB_18','P_B_18','hyp_B','low','high18']:
      dv=m[k]-ref[k];lo,hi=np.percentile(dv,[5,95]);out.append(dict(boundary=b,seal=seal,release_day=day,metric=k,posterior_draws=S,eyes_per_draw=500,posterior_selection_seed=202603+j,eye_seed=seed,mean=float(dv.mean()),lo90=float(lo),hi90=float(hi)))
 return out
for S in [200,800]:
 part=run(S);rows+=part;df=pd.DataFrame(part);level=[]
 for key,z in df.groupby(['boundary','seal','release_day','metric']):
  rng=float(z['mean'].max()-z['mean'].min());rec=dict(zip(['boundary','seal','release_day','metric'],key))|dict(posterior_draws=S,eyes_per_draw=500,replicate_sd=float(z['mean'].std(ddof=1)),range=rng,same_sign=bool((z['mean']>=0).all() or (z['mean']<=0).all()),percentage_point_threshold_applies=key[-1] in ['P_AB_18','P_B_18','hyp_B']);level.append(rec)
 summary+=level;needs=any(x['percentage_point_threshold_applies'] and x['range']>.5 for x in level)
 pd.DataFrame(rows).to_csv(O/'results/staged_joint_monte_carlo_repeats.csv',index=False);pd.DataFrame(summary).to_csv(O/'results/staged_joint_monte_carlo_stability.csv',index=False)
 print('JOINT MC PRECISION',S,'needs_finer',needs,flush=True)
 if not needs:break
(O/'results/STAGED_PRECISION_REVIEW.json').write_text(json.dumps({'status':'PASS' if not needs else 'QUALIFY_SMALL_ORDERING_DIFFERENCES','largest_precision_level':S,'percentage_point_range_threshold':.5,'variance_parameter_uncertainty':'not propagated','posterior_selections_and_eye_cohorts_varied':True},indent=2))
