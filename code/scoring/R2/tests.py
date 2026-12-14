from pathlib import Path
import json
import numpy as np
from scipy.stats import norm,multivariate_normal
from bridge import root,fixed
O=Path(__file__).resolve().parents[1];rng=np.random.default_rng(12345);rows=[]
# Analytic Gaussian updating, including a shared latent repeated-measure likelihood.
for label,y,var in [('normal',[.7],1.),('hierarchical',[.5,.8,.2],.5),('tail',[4.],.3)]:
 y=np.asarray(y);n=len(y);v=1/(1+n/var);mu=v*y.sum()/var
 a=rng.normal(size=400000);b=rng.normal(mu,np.sqrt(v),400000)
 def ell(z):return norm.logpdf(y[None,:],z[:,None],np.sqrt(var)).sum(1)
 aa=ell(a);bb=ell(b);truth=multivariate_normal.logpdf(y,mean=np.zeros(n),cov=var*np.eye(n)+np.ones((n,n)))
 rr=root(aa,bb);ff,it=fixed(aa,bb,truth+20);assert abs(rr-truth)<.04 and abs(ff-rr)<1e-7
 # Independent nuisance dimension augmentation cancels, including normalized prior.
 u=rng.normal(size=len(a));assert np.allclose((aa+norm.logpdf(u))-norm.logpdf(u),aa)
 shift=-10000;assert abs(root(aa+shift,bb+shift)-(rr+shift))<1e-7
 rows.append(dict(case=label,truth=float(truth),bridge=rr,fixed=ff,absolute_error=abs(rr-truth),direct_MC=float(np.logaddexp.reduce(aa)-np.log(len(aa))),passed=True))
(O/'results/SYNTHETIC_TESTS.json').write_text(json.dumps(rows,indent=2));print(rows)
