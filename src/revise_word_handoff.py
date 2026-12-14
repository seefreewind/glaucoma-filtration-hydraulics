"""Word-only revision and source/output audit; leaves TeX and frozen assets unchanged."""
from pathlib import Path
import re, json, hashlib, copy, importlib.metadata, sys
from docx import Document
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph
from src import build_bmmb_docx_package as b
ROOT=Path.cwd(); M=ROOT/'manuscript'
if (M/'BMMB_Manuscript_revised.docx').exists():
 raise SystemExit('Revised Word already exists; edit it directly rather than rebuilding from legacy sources.')
AUTH='Sisi Xu¹, Yu Zhang², Tiantian Zeng¹, Jiechen Liu¹, and Ling Qiu¹*'
AFF='¹ The First Affiliated Hospital of Wenzhou Medical University, Wenzhou, Zhejiang, China.\n² The Second Affiliated Hospital of Wenzhou Medical University, Wenzhou, Zhejiang, China.\n*Correspondence: Ling Qiu, cosend99@163.com. ORCID: https://orcid.org/0009-0007-3662-5124'
# Repair only affected paragraphs in retained Word, preserving all drawing/table objects.
source=Path(b.__file__).read_text()
old_extract=b._extract_paragraphs
fixed_source=source.replace('s = re.sub(r"%.*", "", s)', 's = re.sub(r"(?<!\\\\)%.*", "", s)')
assert fixed_source!=source or '(?<!\\\\)%.*' in source
if fixed_source!=source:
 Path(b.__file__).write_text(fixed_source)
 ns=dict(b.__dict__); exec(fixed_source[fixed_source.index('def _extract_paragraphs('):fixed_source.index('\ndef build_main_manuscript_docx')],ns)
 new_extract=ns['_extract_paragraphs']
else: new_extract=old_extract
mac=b._load_macros(); refs=b._load_refs(); tex=(M/'main.tex').read_text()
recovery={}
for chunk in re.split(r'\\(?:subsection|section\*?)\{[^}]*\}',tex):
 old=old_extract(chunk,mac,refs); new=new_extract(chunk,mac,refs)
 if len(old)==len(new):
  recovery.update({a:c for a,c in zip(old,new) if a!=c})
changes=[]
def settext(p,t):
 if p.text==t:return
 # Retain existing run properties, paragraph properties and styles.
 runs=p.runs
 if runs:
  runs[0].text=t
  for r in runs[1:]: r.text=''
 else:p.add_run(t)
def insert_after(p,text):
 el=OxmlElement('w:p');p._p.addnext(el);q=Paragraph(el,p._parent);q.style=p.style
 r=q.add_run(text)
 if p.runs and p.runs[0]._r.rPr is not None:r._r.insert(0,copy.deepcopy(p.runs[0]._r.rPr))
 return q
main=Document(M/'BMMB_Manuscript.docx')
pre_text='\n'.join(p.text for p in main.paragraphs)
for p in main.paragraphs:
 if p.text in recovery:
  changes.append('恢复被百分号截断的段落：'+p.text[:70]);settext(p,recovery[p.text])
settext(main.paragraphs[1],AUTH);settext(main.paragraphs[2],AFF)
# Scope corrections apply only to body and captions, never the reference entries.
for p in main.paragraphs[:102]:
 t=p.text
 replacements={
 'pre-registered':'specified', 'Pre-registered':'Specified',
 'independent 5-year external validation cohort':'held-out 5-year follow-up of the INN-005 training cohort',
 'independent 5-year and registry datasets':'held-out 5-year INN-005 follow-up and a separate registry dataset',
 'Independent Zero-Leakage 5-Year Extrapolation and External Validation':'Held-Out 5-Year Extrapolation and Registry Validation',
 'independent INN-005 extension cohort':'INN-005 extension cohort, which shares its parent study with training data',
 'independent 5-year surgical IOP outcomes':'held-out 5-year mean IOP outcomes from the INN-005 extension',
 'independent zero-leakage external validation cohorts':'held-out temporal follow-up and additional validation datasets',
 'zero-leakage 5-year external validation':'held-out 5-year temporal validation',
 'full epistemic uncertainty propagation':'mean-model posterior uncertainty propagation conditional on fixed variance parameters',
 'propagating full posterior uncertainty':'propagating mean-model posterior uncertainty conditional on fixed variance parameters',
 'All virtual trials propagated full epistemic and aleatory uncertainty':'Virtual trials propagated mean-model posterior uncertainty and simulated inter-eye variability conditional on locked variance parameters',
 'Posterior estimates of M1c_TransientMech were biophysically well-identified':'Posterior estimates of M1c_TransientMech were estimable under the specified model and priors',
 'confirmed complete preservation of Trial 2 surgical rankings':'showed strong concordance of Trial 2 surgical rankings',
 'surgical rankings and delayed-opening risk differences remained invariant':'surgical rankings were strongly concordant',
 'zero-hallucination data provenance':'documented data provenance',
 'All nine variance parameters converged strictly inside their physical bounds':'All nine variance parameter estimates lay strictly inside their specified bounds',
 ' / MLE':' / penalized estimate',
 }
 for a,c in replacements.items():t=t.replace(a,c)
 # Percentage-point differences are absolute differences, not relative percentages.
 t=t.replace('reduces 2-year complete success (≤ 14 mmHg) by -13.7%', 'reduces simulated 2-year complete success (≤ 14 mmHg) by 13.7 percentage points')
 t=t.replace('cutting persistent hypotony by -17.5%','reducing simulated persistent hypotony by 17.5 percentage points')
 if t!=p.text:settext(p,t)
# Paragraph replacement by stable prefixes after restoration.
def edit(prefix,new):
 ps=[p for p in main.paragraphs if p.text.startswith(prefix)]
 assert len(ps)==1,(prefix,len(ps));settext(ps[0],new);return ps[0]
p=edit('Three independent external datasets', 'Three validation sources were withheld from the mean-model MCMC likelihood: (i) Month 60 INN-005 extension outcomes (198 PreserFlo and 58 trabeculectomy eyes), representing temporal extrapolation within a parent cohort already represented in training; (ii) a separate registry cohort (308 XEN 45 and 393 trabeculectomy eyes at 12, 24, and 36 months), with MMC dose marginalized because it was unreported; and (iii) a 24-arm clinical endpoint archive, including an independent three-arm cohort. Exclusion from the likelihood does not establish participant-level independence. Comparisons involving shared studies are distinguished from validation in new cohorts.')
for p in main.paragraphs:
 if p.text.startswith('We assembled a frozen primary'):
  settext(p,p.text.replace('Studies were restricted to adult standalone filtration cohorts','The primary dataset comprised adult filtration cohorts').replace('9 adult open-angle glaucoma surgical studies','9 adult glaucoma surgical studies'))
 if p.text.startswith('Posterior inference was performed'):
  settext(p,'Posterior inference used four parallel NUTS chains with 64-bit JAX arithmetic and maximum tree depth 12. The final M1c_TransientMech and M1c_SutureLysis fits each used 2,000 warmup and 2,000 retained iterations per chain, target acceptance 0.96, and seeds 6002 and 6001, respectively. The static models used 1,500 warmup and 1,500 retained iterations per chain. Nine-fold LOSO refits used 1,000 warmup and 1,000 retained iterations per chain, with seed 8000 + 37s for zero-based fold s. Diagnostics and model-specific settings are provided in Supplementary Methods. PSIS-LOO comparisons were treated as approximate where Pareto-k warnings occurred. The sensitivity suite evaluated physiological anchors, medication imputation, exclusion of mixed angle-closure arms, exclusion of partially combined cataract-surgery arms, and restriction to prospective/RCT cohorts.')
 if p.text.startswith('All seven hierarchical Bayesian models converged'):
  settext(p,p.text.replace('All seven hierarchical Bayesian models converged cleanly with 0 divergent transitions, R̂ ≤ 1.01, and Bulk/Tail ESS ≥ 400 (Table 2).','The locked M1c_TransientMech fit had zero divergences, maximum R̂ = 1.00, minimum bulk ESS = 1,158, and minimum tail ESS = 2,878. The refitted equal-resistance ablation did not meet all convergence thresholds (maximum R̂ = 1.02; minimum bulk/tail ESS = 345/264); comparisons with this refit are exploratory (Table 2).'))
 if p.text.startswith('Table 2.'):
  settext(p,'Table 2. Model comparisons across 100 post-operative arm-level observations. PSIS-LOO estimates require caution: the transient model had three observations with Pareto k > 0.7 (maximum 0.850). The paired equal-resistance refit had maximum R̂ = 1.02 and bulk/tail ESS minima 345/264; its comparison is exploratory. Static and paired-refit ablation estimates come from different fits (−182.5 and −182.3 ELPD, respectively).')
 if p.text.startswith('Under fixed Common Random Numbers optimization'):
  settext(p,p.text.replace('decisively outperformed','had a higher working SD log-likelihood than').replace('confirming that multiplicative resistance dispersion naturally respects the physical subconjunctival pressure floor without artificial truncation','with additive measurement noise permitting occasional observations below the physical pressure floor'))
 if p.text.startswith('All virtual trials') or p.text.startswith('Virtual trials propagated'):
  settext(p,'Virtual trials used 200 sampled mean-model posterior vectors and 500 paired virtual eyes per vector (100,000 trajectories per arm), conditional on fixed variance-engine estimates. The standardized baseline unmedicated IOP was 25.0 ± 4.5 mmHg. Layer A hypotony was any IOP <6 mmHg on Days 1, 7, 14, or 30. The implemented Layer B event was either IOP <6 mmHg on both Days 7 and 14, or IOP <4.5 mmHg on Day 1 followed by <6 mmHg on Day 7; this operational composite is not a direct measure of clinical hypotony. Simulated cumulative complete success required no Layer B event and IOP between 5.5 mmHg and the upper threshold (18 or 14 mmHg), together with ≥20% reduction from each eye’s baseline, at every scheduled visit from Month 3 through the endpoint. Post-operative medications were set to zero. Intervals are 5th–95th percentiles across the 200 draw-specific event rates; they do not include uncertainty in variance calibration or model structure. NNT/NNH were reported only when paired risk-difference intervals excluded zero.')
 if p.text.startswith('Author Contributions.'):
  settext(p,'Author Contributions. Sisi Xu: Conceptualization, Data curation, Formal analysis, Methodology, Software, Visualization, Writing—original draft. Yu Zhang: Methodology, Validation, Writing—review & editing. Tiantian Zeng: Data curation, Investigation, Writing—review & editing. Jiechen Liu: Data curation, Visualization, Writing—review & editing. Ling Qiu: Conceptualization, Supervision, Project administration, Resources, Writing—review & editing.')
# Keep existing literature markers while weakening unsupported mechanistic interpretations.
for p in main.paragraphs:
 t=p.text
 if t.startswith('Conjunctival wound healing'):
  t=t.replace('provides quantitative evidence that escalating MMC concentration','suggests, within the fitted model, that increasing MMC concentration').replace('revealed that a unimodal log-normal bleb distribution cannot reproduce observed right-skewed post-operative dispersion','favored the tested two-component model over the tested unimodal model').replace('provides a mechanistic explanation for why higher MMC doses simultaneously lower mean chronic IOP and tighten upper-tail pressure variability across randomized cohorts','is a model-based interpretation of dispersion and does not establish a biological mechanism from aggregate SDs')
  t+=' The log-likelihood and AIC-like differences were evaluated at regularized parameter estimates; they are descriptive fit criteria rather than conventional maximum-likelihood AIC evidence. Aggregate SDs do not identify an individual-level distribution’s skewness or bimodality.'
 if t.startswith('We developed and validated a hierarchical'):
  t=t.replace('MMC acts primarily by lowering','the preferred fitted model associates MMC with a lower').replace('and reducing severe bleb encapsulation probability rather than merely slowing fibrosis kinetics','and models a dose-associated change in encapsulation probability').replace('can simultaneously preserve','may improve')
 if t.startswith('Several limitations define'):
  t+=' The five-year assessment shares its parent trial with training and conditions on follow-up medication counts, so it tests temporal extrapolation rather than independent-population or fully prospective prediction. PSIS-LOO warnings and the incompletely converged ablation limit the precision of model-comparison claims. The SD likelihood uses a normal-sampling approximation despite mixture-distributed simulated eyes, and repeated summaries from the same eyes were treated as conditionally independent. Variance-parameter uncertainty, cross-visit correlations, and alternative mixture structures were not fully propagated; trajectory-level event rates therefore remain conditional projections.'
 if t.startswith('Because aqueous humor') or t.startswith('This parallel formulation'):
  t=t.replace('and below pre-operative baseline IOP as R_bleb → ∞','and approaches the native-pathway pressure under the contemporaneous medication state as R_bleb → ∞')
 if t!=p.text:settext(p,t)
# No full restructure requested; retain original sections/citation distribution.
main.save(M/'BMMB_Manuscript_revised.docx')
si=Document(M/'BMMB_Supplementary_Information.docx')
settext(si.paragraphs[1],AUTH+'\n'+AFF)
for p in si.paragraphs:
 settext(p,p.text.replace('Pre-registered','Specified').replace('Layer B (persistent/clinical hypotony)','Layer B (the operational hypotony composite defined in Methods)').replace('illustrating physiological pressure bounds and bimodal bleb encapsulation heterogeneity','illustrating simulated heterogeneity; additive measurement noise can cross physical pressure bounds'))
# Supplementary methods appended in native Word paragraphs, no new tables/figures.
si.add_heading('Supplementary Methods',level=1)
si.add_heading('S1. Priors and estimation settings',level=2)
si.add_paragraph('For the final transient model, LogNormal(m, s) denotes a normal distribution with mean m and SD s on the log scale. Priors were R_bleb,0 ~ LogNormal(log 1, 0.5); log ΔR_ref ~ Normal(log 6, 0.7); log k_ref ~ Normal(log 0.02, 1.0); R_flap,∞ ~ LogNormal(log 1.5, 0.6); ΔR_suture ~ LogNormal(log 4, 0.7); τ_lysis ~ LogNormal(log 10, 0.6); G_leak,PF and G_leak,XEN ~ HalfNormal(0.6); τ_leak ~ LogNormal(log 14, 0.6). The MMC coefficient had Normal(0, 2.5), the injection and three procedure offsets Normal(0, 0.8), study/arm ceiling scales HalfNormal(0.45), arm rate scale HalfNormal(0.5), and residual SD HalfNormal(1.5) priors. Non-centered latent random effects were standard normal. MMC was centered at 0.2 mg/mL. Resistance units were mmHg·min/µL, time days, and conductance µL/(min·mmHg).')
si.add_paragraph('Static M1a, M1b, and M1c fits used seed 2026; M2 used seed 2029. The NUTS acceptance schedule was 0.95, 0.98, 0.99, with seed increased by 17 on each retry. Recorded accepted targets were 0.95 (M1a/M1b) and 0.98 (M1c/M2). The paired ablation refit used seed 2035, 1,500 warmup and 1,500 retained iterations per chain, and acceptance schedule 0.96, 0.99; its final diagnostics did not meet all thresholds. Both transient fits used 2,000/2,000 iterations, four chains and acceptance schedule 0.96, 0.98, 0.99; both accepted at 0.96. LOSO refits used four chains, 1,000/1,000 iterations and acceptance schedule 0.96, 0.99.')
si.add_heading('S2. Recorded model diagnostics',level=2)
comp=json.loads(Path('outputs/gate3a/transient_model_comparison.json').read_text())
for name,d in comp['models'].items():
 si.add_paragraph(f"{name}: divergences {d['divergences']}; maximum R̂ {d['max_rhat']:.2f}; minimum bulk/tail ESS {d['min_ess_bulk']:.0f}/{d['min_ess_tail']:.0f}; observations with Pareto k >0.7: {d['pareto_k_gt_07']}; maximum Pareto k {d['pareto_k_max']:.3f}.")
si.add_heading('S3. Variance fitting and conditional simulations',level=2)
si.add_paragraph('Variance fitting held the mean-model parameters at posterior summaries and used 2,000 simulated eyes per arm with fixed random numbers (seed 50000 + 101j for zero-based arm j). Two initializations per candidate were optimized using bounded Powell minimization, maximum 800 iterations and ftol 10⁻⁴. The objective combined a working χ² SD log-likelihood with regularization; estimates are penalized point estimates, not unpenalized MLEs. The χ² sampling distribution is exact for independent normal observations, while its use for mixture-generated IOP is an approximation. SD observations across visits were combined without estimating their repeated-measures covariance.')
v=json.loads(Path('outputs/gate3b/variance_engine_locked.json').read_text())['V2b_EncapsulationMixture']
for k,val in v['params'].items():
 if k in v['bounds']:si.add_paragraph(f'{k}: estimate {val}; bounds {v["bounds"][k]}.')
si.add_paragraph('Regularization terms were Gaussian penalties on σ_meas (center 1.25, scale 0.16), log σ_logQ (log 0.32, 0.45), log σ_logR0 (log 0.75, 0.55), log σ_logRmax (log 0.35, 0.55), log σ_logSuture (log 1.00, 0.50), and log σ_logLeak (log 0.95, 0.15). Mixture penalties used logit p_encap (−2.0, 1.2), β_encap,MMC (3.5, 2.5), and log M_encap (log 6.0, 0.55). Reported AIC-like values equal 2k − 2 log L evaluated at these penalized estimates; conventional maximum-likelihood AIC assumptions are not established.')
si.add_paragraph('The virtual-trial engine sampled 200 posterior vectors without replacement (seed 202603) and generated paired latent cohorts (default seed 7777). The canonical visit schedule was Days 1, 7, 14, 30, 90, 180, 365, 540, 730, and 1095. Individual latent effects were shared across visits; measurement noise varied by visit. Variance-engine parameters were fixed. The implemented event definitions and interval construction are specified in main Methods; no clinical endpoint adjudication was performed.')
si.add_heading('S4. Software and validation boundary',level=2)
versions={k:importlib.metadata.version(k) for k in ['numpy','scipy','pandas','jax','jaxlib','numpyro','arviz','python-docx']}
si.add_paragraph('Verified project environment: Python '+sys.version.split()[0]+'; '+ '; '.join(f'{k} {v}' for k,v in versions.items())+'. Bayesian inference used CPU, four host chains and 64-bit JAX. These versions describe the available project environment; an immutable environment snapshot from every original run was not available.')
si.add_paragraph('The five-year INN-005 extension shares its parent trial with the training data; its outcomes were withheld, but baseline and earlier trial information were available. Prediction also used the reported Month 60 medication count. It is a conditional temporal extrapolation assessment. The registry provides a separate cohort assessment. Clinical endpoint archive comparisons must be interpreted study by study because not every archived arm is independent of training. Absence from the mean-model likelihood alone does not prove independence from all model-development choices.')
si.save(M/'BMMB_Supplementary_Information_revised.docx')
# Update cover identity only; do not add unverified declarations or submission date.
cl=Document(M/'BMMB_Cover_Letter.docx')
for p in cl.paragraphs:
 t=p.text.replace('[Corresponding Author Name]','Ling Qiu').replace('[corresponding.author@institution.edu]','cosend99@163.com').replace('[Institution]','The First Affiliated Hospital of Wenzhou Medical University, Wenzhou, Zhejiang, China.')
 t=t.replace('independent 5-year','held-out 5-year').replace('independent five-year','held-out five-year')
 settext(p,t)
cl.save(M/'BMMB_Cover_Letter_revised.docx')
# Update project rule file so future edits retain Word as primary.
check=M/'MANUSCRIPT_CHECKLIST.md'
s=check.read_text();note='\n## Word revision 2026-12-09\n- Word revised files are the current editorial versions; do not overwrite them by regenerating from unchanged TeX.\n- Keep original frozen data, posterior, variance JSON and metric dictionary unchanged.\n- Report the five-year extension as conditional temporal validation; disclose PSIS warnings, the ablation diagnostic failure, fixed variance parameters and working SD likelihood.\n- Authors and affiliations supplied by the user; contributions drafted from author order and require author review. Funding remains unresolved.\n'
if '## Word revision 2026-12-09' not in s:check.write_text(s+note)
print('restored paragraphs',len(changes));print('\n'.join(changes));print('saved Word revised files')
