from pathlib import Path
import numpy as np,json
from scipy.stats import norm
from bridge import root
O=Path(__file__).resolve().parents[1];rng=np.random.default_rng(22012);y=3.7;v=.4;lams=np.linspace(0,1,5);samples=[]
for lam in lams:
 var=1/(1+lam/v);mu=var*lam*y/v;x=rng.normal(mu,np.sqrt(var),300000);samples.append(norm.logpdf(y,x,np.sqrt(v)))
ratios=[root(.25*a,.25*b) for a,b in zip(samples[:-1],samples[1:])];truth=norm.logpdf(y,0,np.sqrt(v+1));error=abs(sum(ratios)-truth);assert error<.04
(O/'results/TEMPERED_SYNTHETIC_TEST.json').write_text(json.dumps({'analytic_logZ1_minus_logZ0':float(truth),'sum_log_ratios':float(sum(ratios)),'link_ratios':ratios,'error':float(error),'passed':True},indent=2));print(error)
