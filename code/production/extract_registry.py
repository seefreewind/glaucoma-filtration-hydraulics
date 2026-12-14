import json,csv
from pathlib import Path
O=Path(__file__).resolve().parents[1];d=json.loads((O/'work/GPS_OFFICIAL.json').read_text());rows=[]
for i,o in enumerate(d['resultsSection']['outcomeMeasuresModule']['outcomeMeasures'],1):
 if i not in range(22,28):continue
 ns={x['groupId']:int(x['value']) for den in o['denoms'] for x in den['counts']}; gs={x['id']:x['title'] for x in o['groups']}
 for cl in o['classes']:
  for cat in cl['categories']:
   for x in cat['measurements']:
    n=ns[x['groupId']];p=float(x['value']);possible=[k for k in range(n+1) if abs(k/n*100-p)<.05000001]
    rows.append(dict(outcome_number_1based=i,title=o['title'],definition=o['description'],analysis_set=o['populationDescription'],group=gs[x['groupId']],denominator=n,category=cl.get('title','Use'),reported_percent=p,integer_candidates=str(possible),inferred_count=possible[0] if len(possible)==1 else 'UNKNOWN',reported_unit=o['unitOfMeasure'],submission_date='2022-05-10',last_QC_submission='2022-06-27',first_posted='2022-07-21',source='https://clinicaltrials.gov/api/v2/studies/NCT03654885'))
with (O/'Reports/GPS_MMC_REGISTRY_EXTRACTION.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('rows',len(rows),'all unique',all(len(eval(x['integer_candidates']))==1 for x in rows))
