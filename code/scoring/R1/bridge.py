import numpy as np
from scipy.special import expit,logsumexp
from scipy.optimize import brentq

def root(a,b):
 a=np.asarray(a);b=np.asarray(b)
 def f(r):return expit(a-r).mean()-expit(r-b).mean()
 r=brentq(f,min(a.min(),b.min())-100,max(a.max(),b.max())+100,xtol=1e-10)
 return float(r)
def fixed(a,b,start):
 r=start
 for n in range(200):
  x=np.logaddexp(0,a-r);y=np.logaddexp(0,b-r)
  v=(logsumexp(a-x)-np.log(a.size))-(logsumexp(-y)-np.log(b.size))
  if abs(v-r)<1e-9:return float(v),n+1
  r=v
 return float(r),200
