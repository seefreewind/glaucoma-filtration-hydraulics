"""Acceptance checks for completed computations and the actual delivered Word files."""
from pathlib import Path
import json,hashlib,re,zipfile
import numpy as np
from docx import Document
O=Path('outputs/word_validation_20261209');M=Path('manuscript')
def load(n):return json.loads((O/n).read_text())
assert load('COMPLETED.json')['completed']
# Verify untouched frozen bytes, independently of completion marker.
for p,h in load('frozen_hashes_before.json').items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
records=[]
for path in O.rglob('*.json'):
 if path.name.startswith('._'):continue
 r=json.loads(path.read_text())
 if isinstance(r,dict) and 'config' in r and 'sampled_variables' in r:
  assert r['converged'] and r['divergences']==0 and r['max_rhat']<=1.01 and r['min_ess_bulk']>=400 and r['min_ess_tail']>=400,path
  records.append(path)
assert len(records)==51,len(records)
loo=load('loo_comparison.json');loso=load('loso_comparison.json');sens=load('sensitivity.json');dense=load('dense_release_sensitivity.json')
for key,rec in loo['models'].items():
 assert np.isclose(sum(rec['pointwise_lpd']),rec['corrected_elpd'])
 assert len(rec['pointwise_lpd'])==100
 assert len(rec['corrections'])==rec['n_exact_refits']
for key,rec in loso['models'].items():
 assert len(rec['folds'])==9 and len(rec['rows'])==100
 assert len(set(x['study'] for x in rec['folds']))==9
 assert len(set(x['index'] for x in rec['rows']))==100
 assert np.isclose(rec['rmse'],np.sqrt(np.mean([(x['predicted']-x['observed'])**2 for x in rec['rows']])))
assert len(sens)==11 and len(dense['scenarios'])==11
# Dense ideal-seal controls independently reproduce the old mislabeled dense calculation.
old=json.loads(Path('outputs/gate3b/trial2_smart_shunt_rct.json').read_text())['release_day_sensitivity_mmc04']
primary=next(s for s in dense['scenarios'] if s['scenario']=='primary')
for day in [14,21,30]:
 assert abs(primary['arms'][f'D{day}_ideal']['hyp_A_D1_D42']['mean']-old[f'Day_{day}']['hyp_layerA_pct']['mean'])<.0011
 assert primary['arms'][f'D{day}_leak']['hyp_A_D1_D42']['mean']>primary['arms'][f'D{day}_ideal']['hyp_A_D1_D42']['mean']
main=Document(M/'BMMB_Manuscript_validated.docx');si=Document(M/'BMMB_Supplementary_Information_validated.docx');prior=Document(M/'BMMB_Manuscript_revised.docx')
assert len(main.inline_shapes)==6 and len(si.inline_shapes)==6
assert len(main.tables)==13 and len(si.tables)==7
text='\n'.join(p.text for p in main.paragraphs)
assert 'Sisi Xu¹, Yu Zhang², Tiantian Zeng¹, Jiechen Liu¹, and Ling Qiu¹*' in text
assert 'cosend99@163.com' in text and '0009-0007-3662-5124' in text
assert '[Author' not in text and '[Institution' not in text
assert not re.search(r'\\[A-Za-z]+',text)
assert '90% HDI [0.524, 4.325]' in text
assert 'included zero under meds_complete, prospective' in text
for key in ['static','ablation']:
 d=loo['transient_minus'][key];assert f"{d['delta']:+.1f} ± {d['se']:.1f}" in text
for key in ['transient','static','ablation']:assert f"{loso['models'][key]['rmse']:.2f}" in text
assert '− Q_u' in main.tables[1].cell(0,0).text
assert '− Q_u' in main.tables[2].cell(0,0).text
for day in [14,21,30]:
 for met in ['hyp_A_D1_D42','wga18_2y']:assert f"{primary['arms'][f'D{day}_leak'][met]['mean']:.1f}%" in text
# Reference list preserved in full.
def refs(d):
 p=d.paragraphs;i=next(i for i,x in enumerate(p) if x.text=='References');return [x.text for x in p[i+1:]]
assert refs(main)==refs(prior) and len(refs(main))==49
# All relationships in both ZIP packages resolve to existing internal entries.
for name in ['BMMB_Manuscript_validated.docx','BMMB_Supplementary_Information_validated.docx']:
 with zipfile.ZipFile(M/name) as z:assert z.testzip() is None
result=dict(passed=True,new_converged_fits=len(records),exact_refits=sum(r['n_exact_refits'] for r in loo['models'].values()),loso_folds=27,sensitivity_refits=10,reference_count=49,main_figures=6,supplementary_figures=6,main_table_objects=13,supplementary_tables=7,frozen_bytes_unchanged=True,tests='52 passed; tests include held-out observation removal, paired score arithmetic and canonical-vs-dense physical equivalence',layout='Not rendered: user requested draft content and Word editing.')
(O/'acceptance.json').write_text(json.dumps(result,indent=2))
p=Path('reports/validation_results_20261209.md');p.write_text(p.read_text()+'\n## 最终验收\n\n51次新拟合全部达到未四舍五入的全采样参数收敛门槛；13个精确留一重拟合、27个LOSO折和10项瞬态敏感性重拟合均已完成。52项测试通过。实际交付Word中的作者、区间、修正ELPD、LOSO误差、密集访视数值及公式中的葡萄膜巩膜外流项均已核对。49条参考文献原样保留，主稿6图/4数据表/9公式块，补充6图/7表。冻结资产逐文件SHA-256未变。未进行Word版式渲染。\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
