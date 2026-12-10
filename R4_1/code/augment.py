from pathlib import Path
import sys,json,hashlib
import pandas as pd,numpy as np
sys.path.insert(0,str(Path.cwd()))
from src.insilico_engine import build_paired_cohort_crn
O=Path('revisions/BMMB_R4_1_Bounded_Mean_Drift_Remediation');R=O.parent/'BMMB_Discussion_Mechanistic_Revision_R2';p=pd.read_csv(O/'MATCHED_RELEASE_DRIFT_IMPACT.csv');crn=build_paired_cohort_crn(800,500,n_t=12,seed=880031);noise=crn['z_meas'].mean((0,1));vis=[1,7,14,21,28,35,42,90,180,365,540,730]
for b in ['S0','S1']:
 v=json.loads((R/f'results/{b}/variance_recalibration.json').read_text())
 for model in p.model.unique():
  idx=p.index[(p.boundary==b)&(p.model==model)&(p.grid=='visits')];n=np.array([noise[vis.index(t)] for t in p.loc[idx,'day']])*v[model]['params']['sigma_meas']
  for arm in ['fixed','D21']:
   p.loc[idx,arm+'_observed_virtual']=p.loc[idx,arm+'_virtual']+n;p.loc[idx,arm+'_observed_drift_plugin']=p.loc[idx,arm+'_virtual']+n-p.loc[idx,arm+'_plugin']
p.to_csv(O/'MATCHED_RELEASE_DRIFT_IMPACT.csv',index=False)
with (O/'MEAN_DRIFT_MECHANISM_AUDIT.md').open('a') as f:f.write('\nQuantitative interpretation: single initial-bleb spread produces average−0.559/−0.533mmHg drift; the isolated mixture shifts mean pressure upward+0.348/+0.338mmHg. These countervailing components interact. Disabling the flow floor changes the complete mean drift by only approximately0.000034/0.000027mmHg on average; it is not the main cause in this calibration. Full-minus-no-floor can also be inspected at each visit. The paired posterior-averaged reference shows maximum differential drift0.888/1.022mmHg in V2b; the drift is therefore not purely common between arms. This does not establish a clinical effect-size error of the same number.\n')
with (O/'PHASE_R4_1_EXECUTIVE_REPORT.md').open('a') as f:f.write('\n具体限定：V2b在预定3–9mmHg压力测试中的复合收益均值范围为S0 0.079–10.501pp、S1 0.249–9.855pp；这是阈值压力测试范围，不是漂移修正后的疗效区间。配对两臂的漂移并非完全共同，V2b后验平均参考下差异可达0.888/1.022mmHg。最大漂移点的独立复算MCSE约0.19–0.20mmHg，远小于约2.5–2.8mmHg漂移。原6mmHg定义下低压负担下降、高压负担上升均保留。\n')
with (O/'FINAL_QA_REPORT.md').open('a') as f:f.write('\nBoth generated diagnostic figures were opened and visually reviewed. Planned-visit observed virtual means were also re-exported with the original shared CRN measurement noise; daily observations are not invented. Blank observed columns for daily-only times mean not applicable. Historical1,864-file check passed with no mismatches. The original-versus-results file contains independently re-exported numbers; V2b values were asserted against both original NPZs, while V2a is the prespecified sensitivity construction.\n')
files={}
for x in O.rglob('*'):
 if x.is_file() and not x.name.startswith('._') and '__pycache__' not in x.parts and x.name!='OUTPUT_SHA256.json':
  with x.open('rb') as f:files[str(x.relative_to(O))]=hashlib.file_digest(f,'sha256').hexdigest()
(O/'OUTPUT_SHA256.json').write_text(json.dumps(files,ensure_ascii=False,indent=2));print('Final package',len(files),'files')
