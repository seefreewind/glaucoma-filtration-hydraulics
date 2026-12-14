from pathlib import Path
import csv,json,hashlib
O=Path(__file__).resolve().parents[1];R=O/'Reports';registry=list(csv.DictReader(open(R/'GPS_MMC_REGISTRY_EXTRACTION.csv')))
def count(group,outcome,cat):return int(next(r['inferred_count'] for r in registry if r['group']==group and int(r['outcome_number_1based'])==outcome and r['category']==cat))
rows=[]
for group,n in [('XEN-45 Gel Stent',95),('Trabeculectomy',44)]:
 exposed=count(group,22,'Use');c4=count(group,26,'0.4');v2=count(group,25,'0.2');d40=count(group,27,'40')
 for pop,N in [('full_surgical_cohort',n),('MMC_users_if_same_exposed_population',exposed)]:
  overlap=max(0,c4+v2-N);outside=N-d40
  rows.append(dict(group=group,population_assumption=pop,N=N,C04_count=c4,V02_count=v2,minimum_overlap_C04_V02=overlap,product_if_final_concentration_and_injected_volume_ug=80,reported_category40_count=d40,maximum_outside_category40=outside,minimum_unexplained_discrepancy=max(0,overlap-outside),conditional_incompatibility=overlap>outside,interpretation='Conditional consistency test only; not a recovered joint table or proof which field is erroneous'))
with (R/'GPS_MARGINAL_MASS_BALANCE_BOUNDS.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(R/'GPS_MARGINAL_MASS_BALANCE_AUDIT.md').write_text('''# Conditional mass-balance feasibility of GPS marginals

This additional source-consistency calculation was completed during the refitting phase, after the prefit source CSV and model-choice contract were frozen. It does not change those frozen counts, the chosen M2primary/M3_NO_MMCsecondary routes, priors or any fitted input. It strengthens the already recorded SOURCE_CONFLICT and explains why the recovered registry categories cannot be promoted to validated final injection exposure. No core IOP discrepancy is identified.

Assume, solely for a consistency test, that concentration means final administeredmg/mL,volume means the corresponding injectedmL,and the absolute-dose category40 means40µg(total),as the paper's predominant dose wording suggests. These assumptions are NOT established: the registry dose description literally saysµg/mL, and sponge volume need not equal an absorbed dose. Under these assumptions,D=1000CV. Concentration0.4andvolume0.2would give80µg,not40µg.

For any two marginal setsA,B inNsubjects, overlap≥max(0,nA+nB−N). This is a Fréchet/pigeonhole bound, without independence or a fabricated joint allocation.

XEN has61in category0.4and45in category0.2mL. Among94MMCusers the necessary overlap is≥12; even across all95subjects it is≥11. Registry reports93in dose category40 and1inOtherdose; at most1exposed subject (or2of the fullcohort) is outside category40. Therefore the three marginals cannot all describe the same undiluted final-concentration/injected-volume/total-dose quantities. Using the full95denominator still leaves at least9subjects incompatible with those simultaneous assumptions. The original paper's93×40µgand1×20µg also cannot resolve that by assigning a singleOtherdose.

Trab has25in concentration0.4and25involume0.2mL. Necessary overlap is≥7among43MMCusers (≥6among44subjects),while only2MMCusers (3fullcohort) lie outside the41reported dose40category. This conditional interpretation also fails. Mixed sponge/injection routes further undermine equating every reportedvolume with injectedvolume or absorbed dose.

Possible explanations include stock-versus-final concentration, dilution/combined volume, heterogeneous form-field definitions, dose-field unit labeling or data entry. No explanation is identified as fact. Do not silently choose a dilution factor, reinterpret a patient's values or replace source entries. Recovering the true exposure would require clarifying sponsor/CRF or individual-level information. The official public categories remain valid as reported registry values, with this unresolved physical-mapping limitation.

The conditional known-category means0.329787/0.321951are arithmetic summaries of reported categories only, not validated final injection concentration or tissue exposure. This is a reason to retain the MMC-independent hydraulic route, not evidence that the eye-pressure outcomes themselves are false. Raw registryJSON, extracted CSV and frozen17armsource table remain byte-identical. See GPS_MARGINAL_MASS_BALANCE_BOUNDS.csv for all four explicit bounds.
''')
marker='\n## Additional conditional mass-balance check\n'
for name in ['GPS_DENOMINATOR_AND_UNIT_AUDIT.md','GPS_CONCENTRATION_ROUTE_MAPPING.md','MMC_CONCENTRATION_COMPARABILITY_AUDIT.md']:
 p=R/name;s=p.read_text().split(marker)[0];p.write_text(s+marker+'\nThe recovered concentration/volume/dose marginals are not jointly compatible if all are interpreted as final injected concentration, corresponding injected volume and totalµgdose. A marginal-overlap bound demonstrates this without assuming independence; see GPS_MARGINAL_MASS_BALANCE_AUDIT.md. Stock/final/dilution/field-definition ambiguity remains unresolved. Registered0.2/0.4categories and their conditional means must not be labeled validated final injection exposure. This supplementary check occurred during fitting and did not change the prefit chosen MMC-independent routes or source values.\n')
(O/'Manifests/MASS_BALANCE_AUDIT_ADDENDUM.json').write_text(json.dumps({'prefit_contract_changed':False,'frozen_source_CSV_changed':False,'fit_input_changed':False,'source_issue':'Conditional physical mapping of registered marginal quantities inconsistent; unresolved exposure definition','core_IOP_issue_identified':False,'audit_sha256':hashlib.sha256((R/'GPS_MARGINAL_MASS_BALANCE_AUDIT.md').read_bytes()).hexdigest()},indent=2))
print(rows)
