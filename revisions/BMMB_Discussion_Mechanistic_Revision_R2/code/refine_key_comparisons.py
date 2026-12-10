import sys,json
from pathlib import Path
import pandas as pd,numpy as np
O=Path('revisions/BMMB_Discussion_Mechanistic_Revision_R2');sys.path.insert(0,str(Path(__file__).resolve().parent));import staged_engine as e
status=json.loads((O/'results/STAGED_PRECISION_REVIEW.json').read_text());S=status['largest_precision_level'];dest=O/'results/KEY_COMPARISONS_REFINED.csv'
if dest.exists():print('Existing refined key cells retained');sys.exit(0)
VK='V2b_EncapsulationMixture';rows=[];joint=[]
for b in ['S0','S1']:
 p=e.load_post(O/'results'/b/'transient_full.nc',S,202603);v=json.loads((O/'results'/b/'variance_recalibration.json').read_text())[VK];c=e.cohort(p,v,500,880031)
 for seal,scale in [('ideal',0.),('posterior_pf',1.)]:
  ref=e.metrics(c,1,1,scale,boundary=b)
  for day in [1,21,30]:
   met=e.metrics(c,5.589439,day,scale,boundary=b);rec=dict(boundary=b,variance=VK,seal=seal,release_day=day,R_early_ref075=5.589439,posterior_draws=S,eyes_per_draw=500,seed=880031)
   for k,val in met.items():rec.update({k+'_'+q:x for q,x in e.summarize(val).items()})
   for k in ['hyp_B','P_AB_18','P_B_18','low','high18','high21']:rec.update({'paired_vs_fixed_'+k+'_'+q:x for q,x in e.summarize(met[k]-ref[k]).items()})
   rows.append(rec);np.savez_compressed(O/'results/staged_draws'/f'REFINED_{b}_{seal}_D{day}_S{S}.npz',**met)
   for cutoff in [18,14]:
    j={k:rec[k] for k in ['boundary','variance','seal','release_day','R_early_ref075','posterior_draws','eyes_per_draw','seed']};j['cutoff']=cutoff
    for k in ['P_A',f'P_B_{cutoff}',f'P_AB_{cutoff}',f'P_ABc_{cutoff}',f'P_AcB_{cutoff}',f'P_AcBc_{cutoff}']:j.update({k+'_'+q:x for q,x in e.summarize(met[k]).items()})
    joint.append(j)
f=pd.DataFrame(rows);f.to_csv(dest,index=False)
p=O/'COMPOSITE_ENDPOINT_DECOMPOSITION.csv';pd.concat([pd.read_csv(p),pd.DataFrame(joint)],ignore_index=True).to_csv(p,index=False)
p=O/'EARLY_PRESSURE_BURDEN.csv';old=pd.read_csv(p);pd.concat([old,f[list(old.columns)]],ignore_index=True).to_csv(p,index=False)
(O/'results/STAGED_KEY_REFINED.json').write_text(json.dumps({'status':'executed under frozen Monte Carlo refinement rule','posterior_draws':S,'eyes_per_draw':500,'key_cells':len(f),'original_128_anchor_cells_retained_separately':True},indent=2))
print('KEY REFINEMENT COMPLETE',S,len(f));print(f[f.seal=='posterior_pf'][['boundary','release_day','hyp_B_mean','P_B_18_mean','P_AB_18_mean','paired_vs_fixed_P_AB_18_mean','low_mean','high18_mean']].to_string(index=False))
