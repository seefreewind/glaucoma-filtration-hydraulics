from pathlib import Path
import ast,shutil
O=Path(__file__).resolve().parents[1]
s=Path('revisions/BMMB_Discussion_Mechanistic_Revision_R2/code/matched_models.py').read_text()
s=s.replace('gamma_r_mmc = numpyro.sample("gamma_r_mmc", dist.Normal(0.0, 2.5))','gamma_r_mmc = 0.0 # MMC term removed; no sampled coefficient')
s=s.replace('eta_r_inj = numpyro.sample("eta_r_inj", dist.Normal(0.0, 0.8))','eta_r_inj = 0.0 # route term removed; no sampled coefficient')
(O/'code/mmc_models.py').write_text(s)
s=Path('src/word_validation_run.py').read_text();tree=ast.parse(s);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='held_study_predictions');held=ast.get_source_segment(s,node)
held=held.replace("mu=(q*rt*rs+DEFAULT_P_EV*rs+full['p_sub']*rt)/(rt+rs)","mu=(q*rt*rs+DEFAULT_P_EV*rs+full['p_sub']*rt)/(rt+rs)\n  if BOUNDARY=='S1':mu=np.where(full['p_sub']+q*rs<9.,full['p_sub']+q*rs,mu)")
(O/'code/held_predictions.py').write_text('import numpy as np\nfrom scipy.special import logsumexp\nfrom scipy.stats import norm\nfrom src.physics import DEFAULT_P_EV,DEFAULT_Q_IN_0,DEFAULT_Q_U,get_device_resistance\nBOUNDARY="S0"\n'+held+'\n')
shutil.copyfile('data/real/rct_longitudinal_master.csv',O/'data/H0_frozen_master.csv')
# Explicit missingness for current no-MMC data candidate. Excluded from design matrix, never zero-imputed.
import csv
rs=list(csv.DictReader(open(O/'data/H0_frozen_master.csv')));fields=list(rs[0])+['mmc_concentration_model_included','mmc_route_model_included','source_MMC_provenance_file']
for r in rs:r['mmc_conc_mg_ml']='';r['mmc_route']='NOT_MODELED_SOURCE_AUDIT';r['mmc_concentration_model_included']='False';r['mmc_route_model_included']='False';r['source_MMC_provenance_file']='Reports/ALL_17_ARMS_MMC_PROVENANCE.csv'
with (O/'data/M2_no_MMC_candidate.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rs)

# Candidate-only legacy metadata labels; no fit consumes these candidate files.
rs=list(csv.DictReader(open(O/'data/M2_no_MMC_candidate.csv')));fields=list(rs[0])+['unmodeled_MMC_metadata_status']
for r in rs:r['unmodeled_MMC_metadata_status']='Legacy dose/duration and source notes retained for traceability; current reported MMC categories and unresolved mapping in MMC provenance CSV; not model inputs'
for name,rr in [('M2_no_MMC_candidate.csv',rs),('M3_NO_MMC_candidate.csv',[r for r in rs if r['study_id']!='SHEYBANI_2023_36972738'])]:
 with (O/'data'/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)
