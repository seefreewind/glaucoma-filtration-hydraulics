import os,sys,json,time,itertools,hashlib
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
O=Path('revisions/BMMB_Discussion_Mechanistic_Revision_R2');sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np,pandas as pd
import staged_engine as e
if not (O/'P0_GATE_DECISION.md').exists() or not any(x in (O/'P0_GATE_DECISION.md').read_text().splitlines()[:5] for x in ['PASS_PHYSICAL_CONSISTENCY','PASS_WITH_STRUCTURE_DEPENDENCE']):raise RuntimeError('P0 not passed')
assert json.loads((O/'results/staged_engine_synthetic_tests.json').read_text())['status']=='PASS'
contract=O/'STAGED_RELEASE_ANALYSIS_CONTRACT.md';ch=hashlib.sha256(contract.read_bytes()).hexdigest();hp=O/'work/staged_contract_hash.json'
if hp.exists():assert json.loads(hp.read_text())['sha256']==ch,'Contract changed after grid freeze'
else:hp.write_text(json.dumps({'sha256':ch,'stage':'before_any_formal_grid','code_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (O/'code').glob('*.py') if not p.name.startswith('._')}}))
SEALS={'ideal':0.,'posterior_pf':1.,'lower_bypass':.5,'higher_bypass':2.};KEYS=['V2a_UnimodalLogNormal','V2b_EncapsulationMixture']
rows=[];latechecks=[];drawdir=O/'results/staged_draws';drawdir.mkdir(exist_ok=True)
def evaluate_grid(boundary,vkey,var,scenario='primary',mu=.75,scar=1.,rho=0.,floor=True,seals=SEALS):
 dest=O/'results'/f'grid_{boundary}_{vkey}_{scenario}.csv'
 if dest.exists():return pd.read_csv(dest).to_dict('records')
 post=e.load_post(O/'results'/boundary/'transient_full.nc',64);c=e.cohort(post,var,N=256,seed=880031,rho=rho);grid=[]
 for sealname,scale in seals.items():
  control,raw=e.metrics(c,1.,1.,scale,mu,scar,boundary,floor,raw=True)
  for r,day in [(1.,1.)]+list(itertools.product(e.R_EARLY,e.RELEASE_DAYS)):
   met,rr=e.metrics(c,r,day,scale,mu,scar,boundary,floor,raw=True);rec=dict(boundary=boundary,variance=vkey,scenario=scenario,seal=sealname,R_early_ref075=r,release_day=day,fixed_control=day==1,mu=mu,scar_multiplier=scar,rho=rho,net_flow_floor=floor,posterior_draws=64,eyes_per_draw=256,seed=880031,postflow_floor_pct=c['floored_post_pct'],baselineflow_floor_pct=c['floored_baseline_pct'])
   for k,v in met.items():rec.update({k+'_'+q:x for q,x in e.summarize(v).items()})
   for k in ['hyp_B','P_AB_18','P_B_18','low','high18','high21']:rec.update({'paired_vs_fixed_'+k+'_'+q:x for q,x in e.summarize(met[k]-control[k]).items()})
   late=e.VISITS>=90;rec['late_latent_max_abs_difference']=float(np.max(abs(rr['latent'][:,:,late]-raw['latent'][:,:,late])));rec['late_observed_max_abs_difference']=float(np.max(abs(rr['observed'][:,:,late]-raw['observed'][:,:,late])));assert rec['late_latent_max_abs_difference']==0.;assert rec['late_observed_max_abs_difference']==0.;assert np.array_equal(met['P_B_18'],control['P_B_18'])
   grid.append(rec)
 frame=pd.DataFrame(grid);frame['pareto_nondominated']=False
 for _,ind in frame.groupby('seal').groups.items():frame.loc[ind,'pareto_nondominated']=e.pareto(frame.loc[ind])
 frame.to_csv(dest,index=False);print('GRID DONE',boundary,vkey,scenario,len(frame),flush=True);return frame.to_dict('records')
for b in ['S0','S1']:
 vars=json.loads((O/'results'/b/'variance_recalibration.json').read_text())
 for vkey in KEYS:rows+=evaluate_grid(b,vkey,vars[vkey])
pd.DataFrame(rows).to_csv(O/'STAGED_RELEASE_DESIGN_ATLAS.csv',index=False)
# Precision follow-up of every non-dominated coarse design under primary V2b settings.
pareto_fine=[]
for b in ['S0','S1']:
 post=e.load_post(O/'results'/b/'transient_full.nc',200);var=json.loads((O/'results'/b/'variance_recalibration.json').read_text())[KEYS[1]];c=e.cohort(post,var,N=500,seed=880031)
 subset=pd.DataFrame(rows);subset=subset[(subset.boundary==b)&(subset.variance==KEYS[1])&(subset.pareto_nondominated==True)]
 for sealname,scale in SEALS.items():
  ref=e.metrics(c,1.,1.,scale,boundary=b)
  for _,r in subset[subset.seal==sealname].iterrows():
   met=e.metrics(c,float(r.R_early_ref075),float(r.release_day),scale,boundary=b);rec=dict(boundary=b,variance=KEYS[1],seal=sealname,R_early_ref075=float(r.R_early_ref075),release_day=float(r.release_day),posterior_draws=200,eyes_per_draw=500,selection='all coarse Pareto designs, predeclared refinement rule')
   for k,v in met.items():rec.update({k+'_'+q:x for q,x in e.summarize(v).items()})
   pareto_fine.append(rec)
  print('PARETO PRECISION',b,sealname,flush=True)
frame=pd.DataFrame(pareto_fine);frame['pareto_within_refined_set']=False
for _,ind in frame.groupby(['boundary','seal']).groups.items():frame.loc[ind,'pareto_within_refined_set']=e.pareto(frame.loc[ind])
frame.to_csv(O/'results/staged_pareto_precision.csv',index=False)

# Formal precision for ALL prespecified release days at the historical R anchor, all seal/variance/structure settings.
fine=[];decomp=[];draws_by={}
for b in ['S0','S1']:
 post=e.load_post(O/'results'/b/'transient_full.nc',200);vars=json.loads((O/'results'/b/'variance_recalibration.json').read_text())
 for vkey in KEYS:
  c=e.cohort(post,vars[vkey],N=500,seed=880031)
  for sealname,scale in SEALS.items():
   ref=e.metrics(c,1.,1.,scale,boundary=b)
   for day in [1]+e.RELEASE_DAYS:
    met=e.metrics(c,5.589439,day,scale,boundary=b);tag=f'{b}_{vkey}_{sealname}_D{day}';np.savez_compressed(drawdir/(tag+'.npz'),**met)
    rec={'boundary':b,'variance':vkey,'seal':sealname,'release_day':day,'R_early_ref075':5.589439,'posterior_draws':200,'eyes_per_draw':500,'seed':880031}
    for k,val in met.items():rec.update({k+'_'+q:v for q,v in e.summarize(val).items()})
    for k in ['hyp_B','P_AB_18','P_B_18','low','high18','high21']:rec.update({'paired_vs_fixed_'+k+'_'+q:v for q,v in e.summarize(met[k]-ref[k]).items()})
    fine.append(rec)
    for cutoff in [18,14]:
     d={k:rec[k] for k in ['boundary','variance','seal','release_day','R_early_ref075','posterior_draws','eyes_per_draw','seed']};d['cutoff']=cutoff
     for k in ['P_A',f'P_B_{cutoff}',f'P_AB_{cutoff}',f'P_ABc_{cutoff}',f'P_AcB_{cutoff}',f'P_AcBc_{cutoff}']:d.update({k+'_'+q:v for q,v in e.summarize(met[k]).items()})
     decomp.append(d)
  print('PRECISION DONE',b,vkey,flush=True)
pd.DataFrame(fine).to_csv(O/'results/staged_precision_anchor.csv',index=False);pd.DataFrame(decomp).to_csv(O/'COMPOSITE_ENDPOINT_DECOMPOSITION.csv',index=False)
cols=['boundary','variance','seal','release_day','R_early_ref075','posterior_draws','eyes_per_draw','seed']+[k for k in fine[0] if any(k.startswith(p) for p in ['low_','high18_','high21_','time_high','prerelease','release_jump'])]
pd.DataFrame(fine)[list(dict.fromkeys(cols))].to_csv(O/'EARLY_PRESSURE_BURDEN.csv',index=False)
# Prespecified structural sensitivities: each scans the full R×day grid in matched posterior-PF seal.
robust=[]
for b in ['S0','S1']:
 var=json.loads((O/'results'/b/'variance_recalibration.json').read_text())[KEYS[1]]
 for sc,kw in [('mu072',dict(mu=.72)),('scar075',dict(scar=.75)),('scar150',dict(scar=1.5)),('rho05',dict(rho=.5)),('rho09',dict(rho=.9)),('signed_net_flow',dict(floor=False))]:robust+=evaluate_grid(b,KEYS[1],var,scenario=sc,seals={'posterior_pf':1.},**kw)
 historical=json.loads(Path('outputs/gate3b/variance_engine_locked.json').read_text())[KEYS[1]];robust+=evaluate_grid(b,KEYS[1],historical,scenario='historical_variance_fixed',seals={'posterior_pf':1.})
pd.DataFrame(robust).to_csv(O/'results/staged_robustness_grid.csv',index=False)
# Repeated-eye Monte Carlo precision, same posterior draws and paired cohorts per repeat.
rep=[]
for b in ['S0','S1']:
 post=e.load_post(O/'results'/b/'transient_full.nc',200);var=json.loads((O/'results'/b/'variance_recalibration.json').read_text())[KEYS[1]]
 for seed in [880031,880032,880033]:
  c=e.cohort(post,var,500,seed)
  for sealname,scale in [('ideal',0.),('posterior_pf',1.)]:
   control=e.metrics(c,1.,1.,scale,boundary=b)
   for day in [21,30]:
    met=e.metrics(c,5.589439,day,scale,boundary=b)
    for k in ['P_AB_18','P_B_18','hyp_B','low','high18']:
     rep.append({'boundary':b,'seal':sealname,'release_day':day,'seed':seed,'metric':k,'staged_mean':float(met[k].mean()),'paired_difference':float((met[k]-control[k]).mean())})
pd.DataFrame(rep).to_csv(O/'results/staged_monte_carlo_repeats.csv',index=False)
reps=pd.DataFrame(rep);stability=[]
for key,z in reps.groupby(['boundary','seal','release_day','metric']):stability.append(dict(zip(['boundary','seal','release_day','metric'],key))|{'replicate_sd':float(z.paired_difference.std(ddof=1)),'max_minus_min':float(z.paired_difference.max()-z.paired_difference.min()),'same_sign':bool(np.all(z.paired_difference>=0) or np.all(z.paired_difference<=0))})
pd.DataFrame(stability).to_csv(O/'results/staged_monte_carlo_stability.csv',index=False)
(O/'results/STAGED_DESIGN_COMPLETED.json').write_text(json.dumps({'primary_cells':len(rows),'precision_anchor_cells':len(fine),'robustness_cells':len(robust),'monte_carlo_replicates':3,'status':'executed; precision review still required','heterogeneity_parameter_uncertainty':'not propagated; conditional intervals','flow_feedback':'NOT_EXECUTED: unconstrained release-to-remodeling transfer not identified'}))
print('STAGED DESIGN COMPUTE COMPLETE',flush=True)
