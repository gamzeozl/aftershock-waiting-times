"""Censored duration likelihood on the minute scale. Run scripts from the package root."""
import numpy as np,pandas as pd
from scipy.special import expit,logit,gammaln,gammainc,gammaincc,ndtr,log_ndtr
from scipy.optimize import minimize
from pathlib import Path
from scipy.optimize._numdiff import approx_derivative
from multiprocessing import Pool
import warnings
warnings.filterwarnings("ignore",category=RuntimeWarning)
np.seterr(all='ignore')
O=Path('revision/out'); O.mkdir(exist_ok=True,parents=True)
ev=pd.read_csv('data/afad_2023_11il_m25.csv',parse_dates=['eventDate'])
term=pd.read_csv('tables/terminal_right_censoring.csv')
old=pd.read_csv('tables/adaptive_nested_model_fits.csv').query("analysis=='terminal_right_censored'")
end=pd.Timestamp('2024-02-06 01:17:32');start=end-pd.DateOffset(years=1)
base=['LB','GSLB','PLB','PGLB','FPGLB']
ids={'LB':[0,1],'GSLB':[0,1,2],'PLB':[0,1,3],'PGLB':[0,1,2,3],'FPGLB':list(range(5)),'ELB':[0,1,5],'EB':[0,5]}
bounds=[(-4,5),(-9,9),(-4,4),(-4,3.3),(-4,3),(-4,4)]
def data(prov='All',cut=2.5,a=0,b=None):
 lo=start+pd.Timedelta(days=a);hi=end if b is None else start+pd.Timedelta(days=b)
 g=ev[(ev.eventDate>=lo)&(ev.eventDate<hi)&(ev.magnitude>=cut)&ev.analysisProvince.isin(term.province)]
 if prov!='All':g=g[g.analysisProvince==prov]
 X=[];C=[]
 for _,h in g.groupby('analysisProvince'):
  ts=h.eventDate.sort_values();dt=ts.diff().dt.total_seconds().dropna().to_numpy()/60
  X.extend(dt);C.append((hi-ts.iloc[-1]).total_seconds()/60)
 return np.array(X),np.array(C)
def natural(q,m):
 z=np.zeros(6);z[ids[m]]=q
 return (np.exp(z[0]),0 if m=='EB' else expit(z[1]),np.exp(z[2]),1+np.exp(z[3]),np.exp(z[4]),np.exp(z[5]))
import ctypes
_lib=ctypes.CDLL(str(Path(__file__).with_name('exact.so').resolve()))
_fast=_lib.exact
_fast.restype=ctypes.c_double
_fast.argtypes=[ctypes.c_int,np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')]+[ctypes.c_double]*5
def obs(x,c,m,u=1,interval=False,minsec=1.00000001,fast=True):
 # Equal reported times imply [0,1] s; adjacent seconds imply [0,2] s.
 short=x<=minsec/60
 hi,counts=np.unique((x[short]+1/60) if interval else [],return_counts=True)
 xx=x[~short];cc,ccount=np.unique(c,return_counts=True)
 ly=np.log1p(xx/u); lw=np.log(ly);jac=-np.log(u+xx)
 lc=np.log(np.log1p(cc/u));lh=np.log(np.log1p(hi/u))
 const=(jac-lw).sum()
 def point(q,each=False):
  s,d,k,v,t,g=natural(q,m)
  if fast and m not in ('ELB','EB') and not each:
   val=_fast(len(lw),lw,s,d,k,v,t)+const
   if len(lc):
    zc=np.exp(v*(lc-np.log(s)))
    val+=np.log(np.maximum((1-d)*gammaincc(k,zc)+d*gammaincc(k+t,zc),1e-300))@ccount
   if len(lh):
    zh=np.exp(v*(lh-np.log(s)))
    val+=np.log(np.maximum((1-d)*gammainc(k,zh)+d*gammainc(k+t,zh),1e-300))@counts
   return val
  zz=v*(lw-np.log(s));z=np.exp(zz)
  l0=np.log1p(-d)-gammaln(k);l1=np.log(d)-gammaln(k+t)
  a=k*zz-z+np.logaddexp(l0,l1+t*zz)+np.log(v)-lw+jac
  if m in ('ELB','EB'):
   F=(1-d)*gammainc(k,z)+d*gammainc(k+t,z);a+=np.log(g)+(g-1)*np.log(np.maximum(F,1e-300))
  zc=np.exp(v*(lc-np.log(s)));S=(1-d)*gammaincc(k,zc)+d*gammaincc(k+t,zc)
  ls=np.log(np.maximum(S,1e-300))
  if g!=1:ls=np.where(S<1e-12,np.log(g)+ls,np.log(-np.expm1(g*np.log1p(-S))))
  zh=np.exp(v*(lh-np.log(s)));li=g*np.log(np.maximum((1-d)*gammainc(k,zh)+d*gammainc(k+t,zh),1e-300))
  if each:return np.r_[a,np.repeat(ls,ccount),np.repeat(li,counts)]
  return a.sum()+ls@ccount+li@counts
 return point
def initial(m,prov):
 row=old[(old.model==m)&(old.province==('Region (pooled)' if prov=='All' else prov))]
 if row.empty:return np.array([1.3,0,0,0,0,0])[ids[m]]
 r=row.iloc[0];return np.array([-np.log(r.alpha)/r.nu,logit(r.delta),np.log(r.kappa),np.log(r.nu-1),np.log(r.tau),0])[ids[m]]
def fit(f,m,ini=None,nstart=3):
 bd=[bounds[i] for i in ids[m]];ini=initial(m,'none') if ini is None else ini
 starts=[ini,np.array([1.1,-1,-.2,.6,.7,.3])[ids[m]],np.array([1.55,1,.4,.1,-.4,-.3])[ids[m]]]
 def obj(q):
  v=-f(q);return v if np.isfinite(v) else 1e50
 res=[minimize(obj,s,method='L-BFGS-B',bounds=bd,options={'ftol':1e-12,'gtol':1e-5,'maxiter':500,'maxls':40}) for s in starts[:nstart]]
 return min(res,key=lambda r:r.fun),res
def ic(x,c,m):

 def calc(q):
  if m in ('gamma','weibull','ggamma'): k,s=np.exp(q[:2])
  if m=='gamma':a=(k-1)*np.log(x)-x/s-gammaln(k)-k*np.log(s);sf=gammaincc(k,c/s)
  if m=='weibull':a=np.log(k/s)+(k-1)*np.log(x/s)-(x/s)**k;return a.sum()-sum((c/s)**k)
  if m=='lognormal':
   loc,ls=q;v=np.exp(ls);return (-.5*((np.log(x)-loc)/v)**2-np.log(x)-ls-.5*np.log(2*np.pi)).sum()+log_ndtr(-(np.log(c)-loc)/v).sum()
  if m=='ggamma':
   v=np.exp(q[2]);z=(x/s)**v;a=np.log(v)-gammaln(k)+k*v*np.log(x/s)-z-np.log(x);sf=gammaincc(k,(c/s)**v)
  return a.sum()+np.log(np.maximum(sf,1e-300)).sum()
 dim=3 if m=='ggamma' else 2
 res=[minimize(lambda q:-calc(q),[a,np.log(np.median(x)),0][:dim] if m!='lognormal' else [np.log(np.median(x)),.5],method='L-BFGS-B',bounds=[(-7,12)]*dim,options={'ftol':1e-13}) for a in [-.5,1]]
 return min(res,key=lambda z:z.fun)
