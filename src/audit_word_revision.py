"""Independent checks of retained data, posterior and Word revision."""
from pathlib import Path
import json,re,hashlib
import numpy as np,pandas as pd,arviz as az
from docx import Document
from src.build_manuscript_metrics import build_metrics
from src.prepare_gate2b_inputs import prepare_gate2b_data
from src.build_bmmb_docx_package import _build_table_data,_load_refs
M=Path('manuscript');main=Document(M/'BMMB_Manuscript_revised.docx');si=Document(M/'BMMB_Supplementary_Information_revised.docx')
def settext(p,t):
 if p.runs:
  p.runs[0].text=t
  for r in p.runs[1:]:r.text=''
 else:p.add_run(t)
for p in main.paragraphs:
 t=p.text
 t=t.replace('Higher MMC concentration strongly suppressed','Higher MMC concentration was associated with a lower fitted').replace('90% HDI [1.66, 3.31]','90% HDI [0.524, 4.325]')
 t=t.replace('All core parameter inferences remained stable across the 5-axis sensitivity suite','Sensitivity analyses of the static ceiling model are shown').replace('are shown (Supplementary Fig. S2).','are shown (Supplementary Fig. S2); this does not establish sensitivity of every transient-model parameter.')
 t=t.replace('full-rank separation of procedure, MMC concentration (0.20–0.40 mg/mL), and delivery route (sponge versus subconjunctival injection)','recorded variation in procedure, MMC concentration (0.20–0.50 mg/mL), and delivery route (sponge versus subconjunctival injection); these covariates do not establish causal separation')
 for old,new in [('by -6.5%','by 6.5 percentage points'),('and -13.7%','and 13.7 percentage points'),('by -13.7%','by 13.7 percentage points'),('by +12.9%','by 12.9 percentage points'),('by -33.2%','by 33.2 percentage points'),('by -17.5%','by 17.5 percentage points'),('by +11.9%','by 11.9 percentage points'),('by +18.2%','by 18.2 percentage points'),('gain of +7.2%','gain of 7.2 percentage points')]:t=t.replace(old,new)
 t=t.replace('ΔAIC = -168.55','ΔAIC-like = -168.55').replace('WGA complete success','WGA-inspired simulated complete success')
 if t!=p.text:settext(p,t)
# Label static sensitivity source correctly.
for p in si.paragraphs:
 if p.text.startswith('Figure S2.'):
  settext(p,p.text.replace('Specified 5-axis sensitivity forest plot','Five-axis sensitivity forest plot for the static ceiling model')+' These analyses do not constitute transient-model-specific sensitivity refits.')
# Resolve mixed fits in Table 2 to the paired refit used for ΔELPD.
comp=json.load(open('outputs/gate3a/transient_model_comparison.json'));abl=comp['models']['Ablation_EqualMIGS']
r=main.tables[10].rows[3]
for c,v in zip(r.cells,['Equal MIGS (paired refit; exploratory)',f"{abl['elpd_loo']:.1f} ± {abl['elpd_loo_se']:.1f}",'-30.6 ± 10.9',f"{abl['rmse_all']:.2f}",f"{abl['rmse_early_le30d']:.2f}",f"{abl['rmse_late_ge180d']:.2f}",'—','—']):settext(c.paragraphs[0],v)
settext(main.tables[11].rows[0].cells[3].paragraphs[0],'Posterior Mean [90% HDI] / penalized estimate')
for doc in (main,si):
 for table in doc.tables:
  for row in table.rows:
   for cell in row.cells:
    for p in cell.paragraphs:
     if 'MLE' in p.text:settext(p,p.text.replace('MLE','penalized estimate'))
main.save(M/'BMMB_Manuscript_revised.docx');si.save(M/'BMMB_Supplementary_Information_revised.docx')
# Recompute main-model checks directly from posterior, without rerunning MCMC.
data=prepare_gate2b_data(meds_mode='postop_zero_anchor');idat=az.from_netcdf('outputs/gate3a/best_gate3a_idata.nc')
y=np.asarray(data['obs_iop']);mu=idat.posterior.mu_iop.values.reshape(-1,len(y)).mean(axis=0)
rmse=float(np.sqrt(np.mean((mu-y)**2)))
post=az.summary(idat,var_names=['gamma_r_mmc'],hdi_prob=.90)
master=pd.read_csv('data/real/rct_longitudinal_master.csv')
counts=(master.study_id.nunique(),master.arm_id.nunique(),len(master))
metrics,macros=build_metrics();frozen=json.load(open(M/'manuscript_metrics.json'))
assert metrics==frozen
assert counts==(9,17,117)
assert abs(rmse-comp['models']['M1c_TransientMech']['rmse_all'])<.001
assert len(main.inline_shapes)==6 and len(si.inline_shapes)==6
assert len(main.tables)==13 and len(si.tables)==2
text='\n'.join(p.text for p in main.paragraphs)
assert '90% HDI [0.524, 4.325]' in text
assert '[Author' not in text and '[Institution' not in text
assert not re.search(r'\\[A-Za-z]+',text)
# Retained reference list and embedded figure bytes are unchanged.
old=Document(M/'BMMB_Manuscript.docx')
def reftext(d):
 ps=d.paragraphs;i=next(i for i,p in enumerate(ps) if p.text=='References');return [p.text for p in ps[i+1:]]
assert reftext(old)==reftext(main)
assert [x.image.blob for x in old.part.package.image_parts]==[x.image.blob for x in main.part.package.image_parts]
# Tables generated from source data: check all unmodified numeric cells, explicitly exempting corrected labels/refit row.
expected=_build_table_data(_load_refs());matched=0
for key,idx in [('table1',9),('table2',10),('table3',11),('table4',12)]:
 cap,headers,rows=expected[key]
 actual=main.tables[idx]
 for ri,values in enumerate(rows,1):
  if key=='table2' and ri==3:continue
  for ci,value in enumerate(values):
   if value=='' or 'MLE' in value:continue
   assert actual.rows[ri].cells[ci].text==value,(key,ri,ci)
   matched+=1
# Structure diagnosis on the current Word, no structural rewrite.
def section_words(d,a,b):
 ps=d.paragraphs;st=next(i for i,p in enumerate(ps) if p.text==a);en=next(i for i,p in enumerate(ps) if p.text==b)
 return len(re.findall(r"\b[\w]+(?:[’'-][\w]+)*\b",' '.join(p.text for p in ps[st+1:en] if not p.style.name.startswith('Heading'))))
intro=section_words(main,'1. Introduction','2. Methods');disc=section_words(main,'4. Discussion','5. Conclusions')
report=f'''# Word 稿件接手核查与修订记录\n\n日期：2026-12-09。Word 为当前编辑主版本；LaTeX 未改。\n\n## 4. 方法复现信息\n\n已在主稿及补充 Methods 中补充最终模型先验、逐模型采样设置、随机种子、NUTS 参数、方差优化器及正则项、软件版本、事件定义和区间构建方式。软件版本为当前可验证环境，不声称每次历史运行均有锁定环境记录。\n\n## 5. 科学表述\n\n- 恢复转换程序误删百分号后文字的 12 段内容，修复生成程序的注释识别。\n- 五年 INN-005 为训练母队列延长随访，且预测使用五年用药数；改称条件时间外推。\n- MMC 系数正文区间原为 [1.66, 3.31]，输出及 Table 3 为 [0.524, 4.325]；已更正。\n- 持续低眼压定义按代码更正；成功从 Month 3 开始，包含 5.5 mmHg 下限及相对基线降幅要求。\n- 补充披露 PSIS-LOO 警告：最终模型 3 个 k>0.7，最大 0.850；消融重拟合 R̂=1.02、ESS=345/264，未达全部标准。Table 2 统一使用配对重拟合的消融估计。\n- 原 SFig2 来自静态模型敏感性，已更正其适用范围。\n- 方差拟合含正则项；原 MLE 标签改为 penalized estimate，AIC 改称 AIC-like。χ² SD 似然对混合分布是工作近似。\n- 明确固定方差参数的不确定性边界，删除充分可辨识、全不确定性传播和排序完全不变等过强说法。\n- 绝对风险差改用百分点，保持原数值。\n\n## 6. 独立验收\n\n- 原有测试重新运行：49/49 通过，12.80 秒。部分测试读取历史审计 JSON，因此其通过不等于科学结论已独立认证。\n- 训练数据直接计数：{counts[0]} 研究、{counts[1]} 臂、{counts[2]} 行。\n- 从冻结后验的逐观察预测均值直接重算训练 RMSE：{rmse:.6f} mmHg，与输出一致；未重新拟合模型。\n- 重新从 Gate 2–3 输出构建的指标字典与冻结 manuscript_metrics.json 完全一致。\n- 检查 {matched} 个未修改表格单元格与源数据生成结果一致；消融行按其实际配对重拟合输出单独修正。\n- 图像二进制与原稿相同，主稿 6 图、13 表对象（9 公式块+4 数据表），补充 6 图、2 表，参考文献表原样保留，无 LaTeX 命令残留。\n- Word 当前结构：Introduction {intro} 词，Discussion {disc} 词，比例 {disc/intro:.2f}；49 条参考文献。此前源码审计统计引言/讨论为12/41篇；本轮保留文献分布，没有为凑数删引用。\n\n## 尚未完成与证据边界\n\n1. 尚未对每篇参考文献的全文逐句做支持性核验，也未重新进行全部原始图形取数。引用 API 成功不能证明每句话获得支持。\n2. 未重跑 MCMC、完整虚拟试验或对高 Pareto-k 点做精确 LOO 重拟合；消融收敛与 PSIS 警告仍为实质待办。\n3. 未重做最终瞬态模型的五轴敏感性，也未量化方差参数估计不确定性或改造重复测量 SD 似然。\n4. 六张主图内嵌文字尚未逐图视觉审核；图注已说明边界，但图内旧表述可能仍需调整。本轮按草稿内容修订范围不渲染、不导出 PDF。\n5. 资金信息仍待提供；CRediT 依据作者顺序起草，须作者核对。未公开仓库、未投稿。\n6. 历史生成脚本仍以旧 TeX 为输入，不可用其覆盖修订 Word；后续应直接维护 revised.docx。\n'''
Path('reports/word_revision_audit_20261209.md').write_text(report)
print(report)
