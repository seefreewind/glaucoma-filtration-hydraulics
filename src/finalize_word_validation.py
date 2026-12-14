"""Consume completed validation outputs and produce Word-only editorial updates."""
from pathlib import Path
import json,re,copy
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from docx import Document
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph
from docx.shared import Pt
O=Path('outputs/word_validation_20261209');M=Path('manuscript')
def load(n):return json.loads((O/n).read_text())
def replace(p,t):
 if p.runs:
  p.runs[0].text=t
  for r in p.runs[1:]:r.text=''
 else:p.add_run(t)
def after(p,text):
 el=OxmlElement('w:p');p._p.addnext(el);q=Paragraph(el,p._parent);q.style=p.style;q.add_run(text);return q
def find(d,prefix):
 ps=[p for p in d.paragraphs if p.text.startswith(prefix)];assert len(ps)==1,(prefix,len(ps));return ps[0]
def image_replace(doc,idx,png):
 sh=doc.inline_shapes[idx];rid=sh._inline.graphic.graphicData.pic.blipFill.blip.embed
 doc.part.related_parts[rid]._blob=Path(png).read_bytes()
def table(d,headers,rows):
 t=d.add_table(rows=1,cols=len(headers));t.style='Table Grid'
 for c,s in zip(t.rows[0].cells,headers):c.text=str(s)
 for row in rows:
  for c,s in zip(t.add_row().cells,row):c.text=str(s)
 for r in t.rows:
  for c in r.cells:
   for p in c.paragraphs:
    for rr in p.runs:rr.font.size=Pt(8)
 return t

def ranking_text(sc):
 groups={}
 for name in sc['trial']['ranking18']:groups.setdefault(sc['trial']['arms'][name]['wga18_2y_pct']['mean'],[]).append(name)
 return ' > '.join(' = '.join(v) for v in groups.values())

def main():
 assert load('COMPLETED.json')['completed']
 dense=load('dense_release_sensitivity.json');dense_primary=next(x for x in dense['scenarios'] if x['scenario']=='primary')
 loo=load('loo_comparison.json');loso=load('loso_comparison.json');sens=load('sensitivity.json');abl=load('ablation_full.json')
 assert all(x['converged'] for x in sens)
 d=Document(M/'BMMB_Manuscript_revised.docx');si=Document(M/'BMMB_Supplementary_Information_revised.docx')
 dl=loo['transient_minus'];ll=loso['models'];a=dl['static'];b=dl['ablation']
 # Align Word equations with the implemented constant uveoscleral outflow.
 for p in d.paragraphs:
  t=p.text.replace('between net aqueous inflow Q_in(t) and two parallel outflow pathways','between net aqueous inflow Q_in(t) − Q_u and two parallel pressure-dependent outflow pathways')
  t=t.replace('with physiological baseline inflow Q_0 = 2.5 µL/min and medication efficacy coefficient','with aqueous production Q_0 = 2.5 µL/min, constant pressure-independent uveoscleral outflow Q_u = 0.5 µL/min, and medication efficacy coefficient')
  if t!=p.text:replace(p,t)
 for idx in [1,2]:
  for row in d.tables[idx].rows:
   for c in row.cells:
    for p in c.paragraphs:
     t=p.text
     if idx==1:t=t.replace('Q_0 · exp(−β_med · N_med,j(0))]', 'Q_0 · exp(−β_med · N_med,j(0)) − Q_u]')
     else:t=t.replace('[Q_in,j(t) + P_ev', '[Q_in,j(t) − Q_u + P_ev')
     if t!=p.text:replace(p,t)
 from src.plot_word_network import build_fig1_schematic_and_early_fit
 build_fig1_schematic_and_early_fit();image_replace(d,0,O/'Fig1_biophysical_network_and_early_fit.png')
 p=find(d,'Figure 1.');replace(p,p.text+' The pressure-dependent branches receive net inflow Q_in − Q_u after the fixed 0.5 µL/min uveoscleral outflow is deducted.')
 # Abstract and primary Results now use corrected observation-level LOO.
 p=find(d,'Subconjunctival glaucoma filtration');t=p.text
 t=t.replace('ΔELPD_LOO = +46.0 ± 11.2',f"corrected ΔELPD_LOO = {a['delta']:+.1f} ± {a['se']:.1f}").replace('+30.6 ± 10.9',f"{b['delta']:+.1f} ± {b['se']:.1f}")
 t=t.replace('improved out-of-sample predictive accuracy by','yielded estimated leave-one-observation-out predictive differences of')
 t=t.replace('a zero-leakage 5-year extrapolation MAE','a held-out within-trial 5-year extrapolation MAE')
 replace(p,t)
 p=find(d,'The locked M1c_TransientMech fit had')
 t=p.text;start=t.index('The refitted equal-resistance ablation');end=t.index('Among the four static-device')
 t=t[:start]+f"The new equal-resistance ablation fit also met convergence criteria across all sampled scalar and vector components: zero divergences, maximum R̂ = {abl['max_rhat']:.4f}, and minimum bulk/tail ESS = {abl['min_ess_bulk']:.0f}/{abl['min_ess_tail']:.0f}. "+t[end:];t+=' The small raw ELPD differences among the static fibrosis specifications were not treated as decisive evidence for a unique MMC mechanism; rate-only and other contextual comparisons were not subjected to the new exact-refit procedure.'
 replace(p,t)
 p=find(d,'However, under static rigid-tube mechanics')
 # Keep mechanical fit description but make PSIS and corrected results explicit.
 t=p.text
 t=re.sub(r'surpassing static M1c_CeilingOnly by ΔELPD_LOO = \+46\.0 ± 11\.2 and surpassing the non-physical ablation by \+30\.6 ± 10\.9',f"with corrected ΔELPD_LOO = {a['delta']:+.1f} ± {a['se']:.1f} versus static M1c_CeilingOnly and {b['delta']:+.1f} ± {b['se']:.1f} versus the newly converged ablation",t)
 t=re.sub(r'In 9-fold LOSO cross-validation across unseen studies,.*$',f"In new matched nine-fold LOSO evaluation, integrating new-study and new-arm random effects gave RMSE = {ll['transient']['rmse']:.2f} mmHg, MAE = {ll['transient']['mae']:.2f} mmHg, and {100*ll['transient']['coverage90']:.1f}% coverage of 90% predictive intervals. Static and equal-resistance models had RMSEs of {ll['static']['rmse']:.2f} and {ll['ablation']['rmse']:.2f} mmHg, respectively. These point predictions marginalize random effects and differ from the historical fixed-effect-only calculation.",t)
 replace(p,t)
 after(p,f"High Pareto-k observations were evaluated by exact leave-one-observation-out refits ({loo['models']['transient']['n_exact_refits']} transient, {loo['models']['static']['n_exact_refits']} static, and {loo['models']['ablation']['n_exact_refits']} ablation refits). Remaining observations retained PSIS estimates. Corrected ELPD was {loo['models']['transient']['corrected_elpd']:.2f}, {loo['models']['static']['corrected_elpd']:.2f}, and {loo['models']['ablation']['corrected_elpd']:.2f}, respectively. Differences are paired across observations, and standard errors describe observation-level variability. Study-level predictive comparisons and all refit diagnostics are provided in Supplementary Information.")
 p=find(d,'Posterior estimates of M1c_TransientMech')
 replace(p,p.text.replace('Sensitivity analyses of the static ceiling model are shown (Supplementary Fig. S2); this does not establish sensitivity of every transient-model parameter.','Ten new sensitivity refits of the final transient model are summarized in Supplementary Fig. S2 and Table S4.'))
 # Corrected numerical comparison figure, preserving original image object size.
 fg,ax=plt.subplots(1,2,figsize=(12,12*d.inline_shapes[1].height/d.inline_shapes[1].width),layout='constrained')
 order=['transient','static','ablation'];labels=['Transient','Static ceiling','Equal-resistance ablation']
 means=[loo['models'][k]['corrected_elpd'] for k in order];err=[loo['models'][k]['corrected_se'] for k in order]
 ax[0].errorbar(means,np.arange(3),xerr=err,fmt='o',capsize=4,color='#246383');ax[0].set_yticks(np.arange(3),labels);ax[0].invert_yaxis();ax[0].set_xlabel('Corrected LOO ELPD ± SE');ax[0].set_title('A  Flagged observations refitted')
 m60=json.loads(Path('outputs/gate3a/panarelli_m60_transient_comparison.json').read_text())['M1c_TransientMech']['arms']
 ax[1].scatter([x['obs_m60_iop'] for x in m60],[x['pred_m60_mean'] for x in m60],s=65,color='#246383');ax[1].plot([9,16],[9,16],':',color='gray');ax[1].set(xlabel='Observed mean IOP (mmHg)',ylabel='Predicted mean IOP (mmHg)',title='B  Held-out INN-005 Month 60')
 for x in m60:ax[1].annotate(x['procedure'],(x['obs_m60_iop'],x['pred_m60_mean']),xytext=(4,6),textcoords='offset points',fontsize=9)
 png=O/'Fig2_corrected_validation.png';fg.savefig(png,dpi=300);plt.close(fg);image_replace(d,1,png)
 replace(find(d,'Figure 2.'),'Figure 2. Updated predictive validation. A: Corrected leave-one-observation-out ELPD ± SE for the three principal models, replacing flagged PSIS contributions with converged exact refits. B: Conditional temporal extrapolation to Month 60 in the INN-005 parent trial, using the reported follow-up medication counts. This is not independent-population validation.')
 # Replace the mislabeled historical dense analysis with actual peri-stent leakage.
 days=[14,21,30];da=[dense_primary['arms'][f'D{x}_leak'] for x in days]
 hyp=[r['hyp_A_D1_D42']['mean'] for r in da];succ=[r['wga18_2y']['mean'] for r in da]
 replace(find(d,'Dense-grid release-window sensitivity'),f"Recomputed dense-grid analysis explicitly included ab-externo peri-stent leakage. With Days 1–42 monitoring, any IOP <6 mmHg occurred in {hyp[0]:.1f}%, {hyp[1]:.1f}%, and {hyp[2]:.1f}% for release on Days 14, 21, and 30, respectively; corresponding two-year ≤18 mmHg success was {succ[0]:.1f}%, {succ[1]:.1f}%, and {succ[2]:.1f}%. These weekly-monitoring endpoints differ from canonical Trial 2: Layer A includes Days 1–42 and Layer B requires two adjacent weekly readings <6 mmHg between Days 7 and 42. Comparisons are valid within each definition and grid. The historical dense analysis omitted the leakage term despite its label and has been replaced. Timing remains a candidate design variable rather than an established clinical optimum.")
 dense_rd=dense_primary['contrasts_vs_PreserFlo']['D21_leak']['wga18_2y']
 dp=find(d,'Recomputed dense-grid analysis')
 replace(dp,dp.text+f" Under the same dense definitions, Day 21 release versus fixed PreserFlo gave a two-year success difference of {dense_rd['mean']:.1f} percentage points [90% conditional interval {dense_rd['lo90']:.1f}, {dense_rd['hi90']:.1f}].")
 for p in d.paragraphs:
  if p.text.startswith('• Trial 2'):
   replace(p,p.text+' The dense-grid extension used separate Days 1–42/weekly-pair hypotony definitions and was recomputed with explicit peri-stent leakage; it is not directly comparable to the main trial event rates.')
 # Update Part C of native Table 4 while retaining absolute/paired canonical results.
 t4=d.tables[12]
 replace(t4.rows[0].cells[5].paragraphs[0],'IOP (mmHg; 2y in A, first post-release in C)')
 marker=next(i for i,r in enumerate(t4.rows) if 'Part C:' in r.cells[0].text)
 for j,day in enumerate(days):
  rec=da[j];row=t4.rows[marker+1+j]
  def fmt(v):return f"{v['mean']:.1f} [{v['lo90']:.1f}, {v['hi90']:.1f}]"
  vals=[f'Day {day} (dense; explicit PF leak)',fmt(rec['hyp_A_D1_D42']),fmt(rec['hyp_B_weekly_pairs']),fmt(rec['wga18_2y']),fmt(rec['wga14_2y']),f"{rec['first_post_release_iop']['mean']:.2f} (first scheduled after release)"]
  for c,v in zip(row.cells,vals):replace(c.paragraphs[0],v)
 replace(find(d,'Table 4.'),'Table 4. Canonical Trial 2 outcomes and paired contrasts at MMC 0.4 mg/mL (Parts A/B). Part B contains absolute risk differences in percentage points. Part C is a separate, corrected dense-grid analysis with explicit peri-stent leakage: Layer A is any IOP<6 mmHg on Days 1–42; Layer B is any adjacent weekly pair <6 mmHg from Days 7–42. These event rates use different monitoring definitions from Parts A/B and should not be compared directly.')
 # Refresh Figure 5 so no historical dense inset remains embedded in Word.
 primary=json.loads(Path('outputs/gate3b/trial2_smart_shunt_rct.json').read_text())['strata']['MMC_04']
 g5,axs=plt.subplots(2,2,figsize=(12,12*d.inline_shapes[4].height/d.inline_shapes[4].width),layout='constrained')
 armids=['Arm1_XEN45','Arm2_XEN63','Arm3_PreserFlo70','Arm4_Trab','Arm5_SmartShunt_D21_Ideal','Arm5b_SmartShunt_D21_PFLeak']
 short=['XEN45','XEN63','PreserFlo','Trab','D21 ideal','D21 leak']
 for aid,label in zip(armids,short):
  rec=primary['arms'][aid]
  axs[0,0].plot(rec['traj_days'],rec['traj_iop_mean'],label=label)
  axs[0,1].plot(rec['km_days'],rec['km_wga18_mean'],label=label)
 axs[0,0].set(xlabel='Post-operative day',ylabel='Mean IOP (mmHg)',title='A  Canonical trial trajectories');axs[0,0].legend(fontsize=6,ncol=2)
 axs[0,1].set(xlabel='Post-operative day',ylabel='Simulated success (%)',title='B  Canonical ≤18 mmHg success')
 contrasts=primary['paired_comparisons']['Arm5_SmartShunt_D21_Ideal'];rds=[contrasts[f'vs_{k}']['wga18_2y_rd'] for k in armids[:4]]
 center=np.array([r['rd_mean_pct'] for r in rds]);low=np.array([r['cri5_pct'] for r in rds]);high=np.array([r['cri95_pct'] for r in rds])
 axs[1,0].errorbar(center,np.arange(4),xerr=[center-low,high-center],fmt='o',capsize=3);axs[1,0].axvline(0,color='gray',linestyle=':');axs[1,0].set_yticks(np.arange(4),short[:4]);axs[1,0].set(xlabel='Paired success difference (percentage points)',title='C  D21 ideal versus fixed comparators')
 axs[1,1].plot(days,hyp,'o-',label='Any IOP<6, D1–42');axs[1,1].plot(days,succ,'s-',label='Two-year success ≤18');axs[1,1].set(xlabel='Release day',ylabel='Simulated proportion (%)',title='D  Corrected dense grid: explicit PF leak');axs[1,1].legend(fontsize=7)
 p5=O/'Fig5_corrected_dense_release.png';g5.savefig(p5,dpi=300);plt.close(g5);image_replace(d,4,p5)
 replace(find(d,'Figure 5.'),'Figure 5. Canonical Trial 2 results at MMC 0.4 mg/mL (A–C) and corrected dense release analysis (D). A: Mean IOP trajectories. B: Cumulative simulated ≤18 mmHg success. C: Paired two-year success differences for Day 21 ideal seal, with 90% conditional intervals. D: Explicit ab-externo leak with Days 1–42 monitoring; endpoint definitions differ from A–C as described in Methods and Table 4.')
 # Old timing figures are no longer used to support Discussion.
 p=find(d,'From a fluid-mechanics standpoint')
 t=p.text
 start=t.find('Our dense-grid release-window analysis')
 end=t.find('Across patient phenotypes',start)
 if start>=0 and end>start:t=t[:start]+f"The corrected dense-grid analysis with explicit leakage gave early hypotony proportions of {hyp[0]:.1f}%, {hyp[1]:.1f}%, and {hyp[2]:.1f}% at release Days 14, 21, and 30. These projections depend on the monitoring schedule and hypotony definition and provide candidates for protocol testing, without identifying a clinical optimum. "+t[end:]
 replace(p,t)
 # Table 2 is explicitly historical/raw PSIS except new ablation; corrected comparison above and figure.
 replace(find(d,'Table 2.'),'Table 2. Raw PSIS-LOO summaries of the seven model specifications. The equal-resistance row uses the new converged fit. Corrected exact-refit comparisons for the three principal models are reported in Results and Fig. 2; raw and corrected ELPD should not be mixed. Historical static-model summaries are retained for context.')
 from src.prepare_gate2b_inputs import prepare_gate2b_data
 import arviz as az
 ap=az.from_netcdf(O/'ablation_full.nc').posterior.mu_iop.values.reshape(-1,100).mean(axis=0)
 new_ablation_rmse=float(np.sqrt(np.mean((ap-np.asarray(prepare_gate2b_data()['obs_iop']))**2)))
 row=d.tables[10].rows[3];raw=loo['models']['ablation']['original_psis_elpd'];raw_t=loo['models']['transient']['original_psis_elpd']
 vals=['Equal MIGS (new converged fit)',f'{raw:.1f} (raw PSIS)',f'{raw-raw_t:+.1f}',f"{new_ablation_rmse:.2f}",'—','—',f"{ll['ablation']['rmse']:.2f}",'—']
 for c,v in zip(row.cells,vals):replace(c.paragraphs[0],v)
 # Fill matched LOSO for principal models and remove legacy unequal estimands.
 for ri,key in [(1,'transient'),(4,'static')]:replace(d.tables[10].rows[ri].cells[6].paragraphs[0],f"{ll[key]['rmse']:.2f}")
 # Robustness summarizes observed ranges, without declaring identical rankings.
 contrasts=[s['trial']['contrasts']['D21_ideal']['PreserFlo']['wga18_2y'] for s in sens]
 lo=min(v['mean'] for v in contrasts);hi=max(v['mean'] for v in contrasts);npos=sum(v['lo90']>0 for v in contrasts)
 para=(f"Across ten transient-model sensitivity refits, plus the locked primary reference, all fits met the sampled-parameter convergence gate. Conditional Day 21 ideal-seal versus PreserFlo differences in simulated two-year ≤18 mmHg success ranged from {lo:.1f} to {hi:.1f} percentage points; {npos} of {len(sens)} intervals excluded zero in favor of delayed opening. These simulations used the locked variance engine without recalibration. Changes in rankings and timing were retained as sensitivity findings rather than treated as failures. Full parameter intervals, arm outcomes, and contrasts appear in Supplementary Information.")
 dense_rds=[sc['contrasts_vs_PreserFlo']['D21_leak']['wga18_2y'] for sc in dense['scenarios']]
 para+=f" With explicit leakage and the separate dense-grid definitions, Day 21 versus fixed PreserFlo success differences ranged from {min(v['mean'] for v in dense_rds):.1f} to {max(v['mean'] for v in dense_rds):.1f} percentage points; {sum(v['lo90']>0 for v in dense_rds)} of {len(dense_rds)} conditional intervals excluded zero."
 unstable=[s['id'] for s in sens if next(v for v in s['parameters'] if v['parameter']=='gamma_r_mmc')['hdi_5%']<=0]
 if unstable:para+=' The MMC coefficient interval included zero under '+', '.join(unstable)+', so evidence for its dose association was less stable in those restricted analyses.'
 after(find(d,'Stratifying virtual patients'),para)
 # Replace obsolete limitation phrases and large historical claims of exact uncertainty.
 for p in d.paragraphs:
  t=p.text
  t=t.replace('PSIS-LOO warnings and the incompletely converged ablation limit the precision of model-comparison claims.','Flagged PSIS contributions were replaced by exact refits, and the ablation was rerun to convergence; residual Monte Carlo error and the small number of independent studies still limit model-comparison precision.')
  t=t.replace('full epistemic uncertainty propagation','conditional mean-model posterior propagation')
  t=t.replace('On the independent 3-year registry cohort lacking MMC concentration metadata, dose-marginalized predictions achieved MAE = 2.15 mmHg','For context, the historical static-model assessment of the separate 3-year registry cohort lacking MMC concentration metadata achieved dose-marginalized MAE = 2.15 mmHg')
  t=t.replace('(Ablation_EqualMIGS, ELPD_LOO = -182.5)',f"(Ablation_EqualMIGS, new raw ELPD_LOO = {loo['models']['ablation']['original_psis_elpd']:.1f})")
  t=t.replace('by +46.0 points over static M1c and by +30.6 points over the non-physical ablation',f"by {a['delta']:+.1f} points over static M1c and {b['delta']:+.1f} points over the converged ablation after exact-refit correction")
  if t.startswith('Several limitations define'):t+=' The timing comparison does not impose a modeled damage penalty for elevated IOP before Month 3 or allow delayed opening to change fibrosis through flow-dependent wound healing. Apparent benefits of later release are conditional on these structural and endpoint assumptions.'
  if t!=p.text:replace(p,t)
 # Methods: real recorded settings and no unverified convergence prose.
 p=find(d,'Posterior inference used four parallel')
 after(p,'Additional validation used a new four-chain equal-resistance ablation fit and exact refits for observations above the draw-dependent Pareto-k threshold min(0.7, 1 − 1/log10 S), where S is the posterior sample count. Convergence was checked using unrounded rank-normalized R̂ and bulk/tail ESS for every sampled parameter component, including non-centered latent effects. Fits were retried with more iterations and higher target acceptance when necessary. Matched LOSO evaluation integrated a shared new-study effect and new-arm effects rather than using only population fixed effects. Supplementary Information records all seeds and actual run settings.')
 # Transient sensitivity plot replaces static sensitivity image in SI.
 g,axes=plt.subplots(1,3,figsize=(13,13*si.inline_shapes[1].height/si.inline_shapes[1].width),layout='constrained');params=['gamma_r_mmc','g_leak_xen','tau_leak'];names=[s['id'] for s in sens]
 for ax,param in zip(axes,params):
  rec=[next(v for v in s['parameters'] if v['parameter']==param) for s in sens]
  mean=np.array([r['mean'] for r in rec]);low=np.array([r['hdi_5%'] for r in rec]);high=np.array([r['hdi_95%'] for r in rec])
  ax.errorbar(mean,np.arange(len(sens)),xerr=[mean-low,high-mean],fmt='o',capsize=2,color='#246383');ax.set_yticks(np.arange(len(sens)),names if ax is axes[0] else []);ax.invert_yaxis();ax.set_title(param);ax.set_xlabel('Posterior mean and 90% HDI')
 png=O/'SFig2_transient_sensitivity.png';g.savefig(png,dpi=300);plt.close(g);image_replace(si,1,png)
 replace(find(si,'Figure S2.'),'Figure S2. New sensitivity analyses of the final transient model across physiological anchors, medication handling, and cohort restrictions. Points show posterior means and horizontal bars 90% HDIs. The primary row uses the locked posterior. All ten refits passed the convergence gate across sampled parameter components. Other tracked parameters and conditional trial outcomes appear in Tables S3–S5.')
 from src.plot_word_posterior_checks import make
 make(si.inline_shapes[0].height/si.inline_shapes[0].width,si.inline_shapes[2].height/si.inline_shapes[2].width)
 image_replace(si,0,O/'SFig1_final_transient_ppc.png');image_replace(si,2,O/'SFig3_locked_variance_sd.png')
 replace(find(si,'Figure S1.'),'Figure S1. Posterior predictive checks from the locked final M1c_TransientMech model across all 17 training arms. Orange points and bars are observed post-operative means ± SE; blue lines are posterior means; bands are 90% posterior predictive intervals including sampling SE and residual variation. Baseline observations anchor resistance and are not part of the 100 post-operative likelihood observations.')
 replace(find(si,'Figure S3.'),'Figure S3. Replayed SD calibration for the locked V2a unimodal and V2b encapsulation-mixture engines using the same final mean-model posterior summaries, 2,000 fixed-random-number eyes per arm and 100 observed follow-up SDs. The dashed line denotes identity. These are calibration checks on SD data used in fitting, not independent validation.')
 replace(find(si,'Figure S4.'),'Figure S4. Historical stratified hypotony comparisons for the pre-lock Gate 3A-Patch variance engine. This retained development-stage diagnostic is not a validation of the final locked Gate 3B V2b engine. Definitions and populations differ across source studies, and some arms share studies with training.')
 replace(find(si,'Figure S5.'),'Figure S5. Historical illustrative individual trajectories from the pre-lock Gate 3A-Patch variance engine. These depict development-stage heterogeneity and are not draws from the final locked V2b engine. Current locked-engine results are reported in the main virtual trials and new sensitivity analyses.')
 si.add_heading('S5. New validation calculations',level=2)
 si.add_paragraph('The implemented pressure balance deducts a constant uveoscleral outflow Q_u = 0.5 µL/min from medication-adjusted aqueous production Q_0 exp(−βN). Both the baseline resistance denominator and post-operative pressure numerator now show this term explicitly in Word Equations 2 and 3; the computations already used it.')
 si.add_paragraph('New analyses are stored separately in outputs/word_validation_20261209. Frozen clinical data, the primary posterior, variance parameters and original metric dictionary were unchanged. High Pareto-k observations were withheld one at a time; arm/study metadata and baseline anchors were retained, while the target IOP observation was removed from the likelihood. Predictive log density was evaluated by log-mean-exp over the refit posterior. Nine-fold LOSO excluded the entire held-out study from fitting and simulated shared new-study and arm effects for prediction. Predictions condition on baseline and follow-up medication covariates; they are not fully prospective medication-free forecasts. Joint study scores integrate these effects by posterior Monte Carlo and may have additional Monte Carlo variability.')
 si.add_paragraph('All new fits used four parallel CPU chains, maximum tree depth 12, and initial values from 25 prior median draws. The iteration/target-acceptance retry schedule increased retained samples from 2,000 to 4,000 to 6,000 as needed; the ablation began at 4,000 and could increase to 8,000 or 12,000. Actual seeds, warmup, retained iterations and diagnostics are listed in the supplementary run tables and saved per-fit JSON. No prior distributions were changed.')
 si.add_paragraph(para)
 si.add_paragraph('For reproducibility of individual-eye simulations, net inflow was floored at 0.15 µL/min for baseline generation and 0.05 µL/min post-operatively; these are flow safeguards, not IOP clipping. The fixed log-SD for fibrosis rate was 0.40 and for leak-sealing time 0.35. Suture-relaxation time used log-SD 0.65 times the fitted suture dispersion, and asymptotic flap resistance used 0.35 times the fitted initial-bleb dispersion. The encapsulated component used the multiplier and log-SD 0.35 specified in the locked engine. These structural assumptions were retained across the new sensitivity projections.')
 si.add_paragraph('The historical dense-grid timing calculation omitted peri-stent leakage despite being labeled as an ab-externo leakage analysis. It was recomputed using explicit leakage under all sensitivity posteriors. Dense Layer A includes any IOP<6 mmHg from Days 1–42; dense Layer B includes any adjacent weekly pair below 6 mmHg from Days 7–42. Canonical trial definitions and results remain separate. On the canonical grid, Days 21 and 30 cannot be distinguished at unobserved intervening visits; dense-grid evaluation is required for timing comparisons.')
 si.add_paragraph('Table S3. Matched nine-fold LOSO results and corrected observation-level LOO. Coverage refers to 90% predictive intervals. The independent units for LOSO are nine studies; its joint-score uncertainty is distinct from observation-level LOO uncertainty.')
 table(si,['Model','Corrected LOO ELPD','Exact refits','LOSO RMSE','LOSO MAE','Coverage (%)'],[[k,f"{loo['models'][k]['corrected_elpd']:.2f}",loo['models'][k]['n_exact_refits'],f"{ll[k]['rmse']:.3f}",f"{ll[k]['mae']:.3f}",f"{ll[k]['coverage90']*100:.1f}"] for k in ['transient','static','ablation']])
 si.add_paragraph('Table S4. Transient sensitivity fits and conditional delayed-opening success differences. RD is Day 21 ideal seal minus PreserFlo two-year ≤18 mmHg success in percentage points. Variance parameters were fixed.')
 table(si,['Scenario','Studies/arms/visits','Max R̂','Min bulk/tail ESS','RD [90% interval]'],[[s['id'],f"{s['n_studies']}/{s['n_arms']}/{s['n_obs']}",f"{s['max_rhat']:.4f}",f"{s['min_ess_bulk']:.0f}/{s['min_ess_tail']:.0f}",f"{v['mean']:.1f} [{v['lo90']:.1f}, {v['hi90']:.1f}]"] for s,v in zip(sens,contrasts)])
 si.add_paragraph('Table S5. Tracked transient-model parameters across sensitivity fits. Values are posterior means [90% HDI].')
 tracked=['gamma_r_mmc','g_leak_pf','g_leak_xen','tau_leak','delta_r_suture','tau_lysis']
 table(si,['Scenario']+tracked,[[s['id']]+[f"{r['mean']:.2f} [{r['hdi_5%']:.2f}, {r['hdi_95%']:.2f}]" for p in tracked for r in s['parameters'] if r['parameter']==p] for s in sens])
 si.add_paragraph('Table S6. Actual accepted settings and sampled-parameter diagnostics for all new fits. All fit attempts, including unsuccessful earlier attempts, are preserved in per-fit JSON files.')
 records=[]
 for path in sorted(O.rglob('*.json')):
  if path.name.startswith('._'):continue
  rec=json.loads(path.read_text())
  if isinstance(rec,dict) and 'config' in rec and 'sampled_variables' in rec:
   c=rec['config'];records.append([path.stem,c['seed'],f"{c['warmup']}/{c['samples']}",c['target_accept'],f"{rec['max_rhat']:.4f}",f"{rec['min_ess_bulk']:.0f}/{rec['min_ess_tail']:.0f}",rec['divergences']])
 table(si,['Fit','Seed','Warmup/samples per chain','Target accept','Max R̂','Min ESS bulk/tail','Divergences'],records)
 si.add_paragraph('Table S7. Dense-grid release timing across transient-model sensitivity fits, with explicit PF leakage. All rows use the same Days 1–42 and adjacent-weekly-pair definitions. Values are conditional means; full intervals and ideal-seal controls are saved in the separate dense validation JSON.')
 table(si,['Scenario','Release day','Any IOP<6 D1–42 (%)','Weekly-pair hypotony (%)','Two-year success ≤18 (%)','Two-year success ≤14 (%)'],[[sc['scenario'],day]+[f"{sc['arms'][f'D{day}_leak'][met]['mean']:.1f}" for met in ['hyp_A_D1_D42','hyp_B_weekly_pairs','wga18_2y','wga14_2y']] for sc in dense['scenarios'] for day in [14,21,30]])
 for p in si.paragraphs:
  t=p.text.replace('its final diagnostics did not meet all thresholds','its historical diagnostics did not meet all thresholds; the new replacement fit is documented in S5').replace('Static ceiling model','static ceiling model')
  if t!=p.text:replace(p,t)
 d.save(M/'BMMB_Manuscript_validated.docx');si.save(M/'BMMB_Supplementary_Information_validated.docx')
 # Produce one narrative record with results and clear scope limits.
 lines=['# 三项模型验证结果与 Word 更新','', '## 消融模型重拟合',f"新拟合全部采样参数：R̂最大 {abl['max_rhat']:.5f}，bulk/tail ESS最低 {abl['min_ess_bulk']:.1f}/{abl['min_ess_tail']:.1f}，发散 {abl['divergences']}。",'', '## 精确留一与跨研究验证']
 for k in ['static','ablation']:lines.append(f"瞬态模型相对 {k}：修正 ΔELPD={dl[k]['delta']:.3f}，SE={dl[k]['se']:.3f}。")
 for k,v in ll.items():lines.append(f"{k}：LOSO RMSE={v['rmse']:.3f} mmHg，MAE={v['mae']:.3f}，90%覆盖率={100*v['coverage90']:.1f}%。")
 para_cn=f'完成十项最终瞬态模型敏感性重拟合，并以冻结主模型为参考。理想密封条件下，Day 21相对PreserFlo的两年≤18 mmHg成功率差为{lo:.1f}–{hi:.1f}个百分点，{npos}/{len(sens)}个情景的90%条件区间高于零。显式加入管周渗漏并采用密集访视终点后，差值为{min(v["mean"] for v in dense_rds):.1f}–{max(v["mean"] for v in dense_rds):.1f}个百分点。所有预测固定原方差参数。完整用药数据子集和仅前瞻性/RCT子集中的MMC系数区间包含零。'
 lines+=['','## 瞬态模型敏感性',para_cn,'']
 for s,v in zip(sens,contrasts):lines.append(f"- {s['id']}：{s['n_obs']}观察，RD={v['mean']:.2f} [{v['lo90']:.2f}, {v['hi90']:.2f}]个百分点；≤18排序 {ranking_text(s)}。")
 lines+=['','## 密集访视实现修正','Word公式2/3与示意图同时补明代码中原已存在的0.5 µL/min葡萄膜巩膜外流；数值模型未改变。',f'旧密集访视代码遗漏了标注中的渗漏项，已按真实管周渗漏重算。主参考情景 Day14/21/30 的D1–42低眼压率为 {hyp[0]:.1f}%/{hyp[1]:.1f}%/{hyp[2]:.1f}%，两年≤18成功率为 {succ[0]:.1f}%/{succ[1]:.1f}%/{succ[2]:.1f}%。密集终点与主试验定义不同，不可直接比较。','', '## 保留的限制','- LOO为高k点精确重拟合、其余点PSIS的混合估计，仍有MCMC误差；LOSO只有九个研究。','- 敏感性虚拟试验固定原方差引擎，未重估方差参数；主试验与密集访视使用不同终点定义，且只评估有限开放日，不能据此宣布最佳临床开放日。','- 补充图S1已重画为最终瞬态模型PPC，S3已用锁定V2a/V2b重放SD校准；S4/S5明确标为锁定前的历史诊断，未冒充当前引擎外验。', '- 既往三年注册队列MAE=2.15来自静态模型，本轮未重新计算该外验；Word中已明确其来源。', '- 未做台架或临床试验，也未逐篇重新审读引用全文。原主模型与静态模型先验并非完全相同，模型差异不能全部归因于单个物理机制。','- 本轮按内容修订范围未渲染Word或导出PDF；新增图表内容与数字经程序检查，排版仍需后续检查。','- 作者贡献待作者核对，基金信息仍未提供。']
 Path('reports/validation_results_20261209.md').write_text('\n'.join(lines)+'\n')
 hand=Path('PROJECT_HANDOFF.md');hand.write_text(hand.read_text()+'\n\n## 三项验证完成后的当前 Word 版本\n\n- 主稿：`manuscript/BMMB_Manuscript_validated.docx`。\n- 补充材料：`manuscript/BMMB_Supplementary_Information_validated.docx`。\n- 验证记录：`reports/validation_results_20261209.md`。\n- 计算目录：`outputs/word_validation_20261209/`，原冻结资产哈希未变。\n- LaTeX仍未同步，不得据其覆盖Word。\n')
 check=M/'MANUSCRIPT_CHECKLIST.md'
 check.write_text(check.read_text()+'\n## 验证后 Word 主版本\n当前使用 BMMB_Manuscript_validated.docx 与 BMMB_Supplementary_Information_validated.docx；精确LOO、匹配LOSO及瞬态敏感性结果以 validation_results_20261209.md 和独立计算目录为准。LaTeX未同步。\n')
 print('Word validation outputs saved.')
if __name__=='__main__':main()
