"""Catalogue analyses: observation rules, search bounds and external models.

    python run_catalogue_checks.py gaps.csv results.csv

gaps.csv has one row per waiting time and three columns:
    province     name
    gap_seconds  waiting time in whole seconds as recorded (0 and 1 included)
    event        1 = completed gap, 0 = closing (right-censored) gap
Needs numpy, scipy and pandas. The pooled fit takes a few minutes.

Observation rules
    reference    gaps of 0 or 1 s dropped, plain likelihood (reference rule of the paper)
    conditional  same data, each contribution divided by S(1 s)
    interval     0 s -> F(1 s), 1 s -> F(2 s)              (rounding rule of the paper)
    phase        0 s and 1 s get their probabilities when both timestamps are truncated to whole
                 seconds and the first event falls uniformly within its second:
                 P0 = int_0^1 F(t)dt,  P1 = int_1^2 F(t)dt - int_0^1 F(t)dt  (t in seconds)
Each rule is fitted within the original and the widened bounds. u0 = 1 minute, time in minutes.
"""
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, gammainc, gammaincc
BO=np.array([[-4,5],[-9,9],[-4,3.5],[-6,3],[-7,3.5]],float)
BW=np.array([[-6,7],[-12,12],[-7,5],[-9,6],[-10,5]],float)
FREE={'LB':[0,1],'GSLB':[0,1,2],'PLB':[0,1,3],'PGLB':[0,1,2,3],'FPGLB':[0,1,2,3,4]}   # kappa=1, nu=2, tau=1 when fixed
gx,gw=np.polynomial.legendre.leggauss(40); gx=(gx+1)/2; gw=gw/2
def par(e): return np.exp(e[0]),1/(1+np.exp(-e[1])),1/(1+np.exp(e[1])),np.exp(e[2]),1+np.exp(e[3]),np.exp(e[4])
def cdf(tmin,e,upper=False):
    s,d,c,k,nu,t=par(e); z=(np.log1p(tmin)/s)**nu; f=gammaincc if upper else gammainc
    return c*f(k,z)+d*f(k+t,z)
def loglik(e,D,rule):
    s,d,c,k,nu,t=par(e); ly=D['ly']; lz=nu*(ly-e[0])
    a=-np.logaddexp(0,e[1])-gammaln(k)+k*lz; b=-np.logaddexp(0,-e[1])-gammaln(k+t)+(k+t)*lz
    L=np.sum(np.logaddexp(a,b)-np.exp(np.minimum(lz,700)))+len(ly)*np.log(nu)-D['jac']
    if len(D['c']): L+=np.sum(np.log(np.maximum(cdf(D['c'],e,True),1e-300)))
    if rule=='conditional': L-=(len(ly)+len(D['c']))*np.log(max(cdf(1/60,e,True),1e-300))
    if rule=='interval':
        L+=D['n0']*np.log(max(cdf(1/60,e),1e-300))+D['n1']*np.log(max(cdf(2/60,e),1e-300))
    if rule=='phase':
        # substitution t=u^8 resolves F near zero when nu*kappa is small
        i0=np.sum(gw*8*gx**7*cdf(gx**8/60,e)); i1=np.sum(gw*cdf((1+gx)/60,e))
        L+=D['n0']*np.log(max(i0,1e-300))+D['n1']*np.log(max(i1-i0,1e-300))
    return L if np.isfinite(L) else -1e12
def fit(D,rule,model,B,extra,seed=1):
    fr=FREE[model]; full=lambda v:(lambda e:(e.__setitem__(fr,v),e)[1])(np.zeros(5))
    f=lambda v:-loglik(full(v),D,rule)
    def g(v):
        o=np.empty(len(v))
        for j in range(len(v)):
            a=v.copy();b=v.copy();a[j]+=1e-5;b[j]-=1e-5;o[j]=(f(a)-f(b))/2e-5
        return o
    rng=np.random.default_rng(seed); y=np.exp(D['ly']); m=y.max(); base=np.array([np.log(np.quantile(y,.6)),0,0,0.,0])
    S=[base]+[base+rng.normal(size=5)*np.array([.5,1,.7,.7,1]) for _ in range(7)]
    nu=1+np.exp(B[3,1])*.99; S+=[np.array([np.log(m),np.log(d/(1-d)),-np.log(nu),B[3,1]-.01,0]) for d in (.02,.1)]+extra
    best=None
    for s in S:
        x=np.clip(s[fr],B[fr,0]+1e-3,B[fr,1]-1e-3)
        r=minimize(f,x,jac=g,method='L-BFGS-B',bounds=B[fr],options=dict(maxiter=800,ftol=1e-12,gtol=1e-6))
        if best is None or r.fun<best.fun: best=r
    e=full(best.x); at=np.minimum(best.x-B[fr,0],B[fr,1]-best.x)<1e-5
    return e,-best.fun,','.join(np.array(['sigma','delta','kappa','nu','tau'])[np.array(fr)[at]])
def prepare(g):
    x=g[g.event==1].gap_seconds.to_numpy(float); c=g[g.event==0].gap_seconds.to_numpy(float)/60; r=x[x>1]/60; ly=np.log(np.log1p(r))
    # density of t in minutes = f_Y(y)/(1+t); f_Y carries 1/y
    return dict(ly=ly,jac=np.sum(ly)+np.sum(np.log1p(r)),c=c,n0=int((x==0).sum()),n1=int((x==1).sum()),m=r.max())
def select(b):                      # fewest parameters within 2 BIC units of the lowest BIC; ties by lower BIC
    lo=min(b.values()); ok=[m for m in b if b[m]-lo<=2]; k=min(len(FREE[m]) for m in ok); return min((m for m in ok if len(FREE[m])==k),key=b.get)
def main(inp,out):
    d=pd.read_csv(inp); rows=[]
    for name,g in [('Pooled',d)]+list(d.groupby('province')):
        D=prepare(g)
        for rule in ('reference','conditional','interval','phase'):
            n=len(D['ly'])+len(D['c'])+((D['n0']+D['n1']) if rule in('interval','phase') else 0)
            keep={m:[] for m in FREE}; q=np.quantile(np.exp(D['ly']),np.arange(1,100)/100); F0={}
            for bn,B in (('original',BO),('widened',BW)):
                bic={}; R=[]
                for m in FREE:
                    e,l,at=fit(D,rule,m,B,keep[m]); keep[m].append(e.copy()); bic[m]=-2*l+len(FREE[m])*np.log(n); s,dl,_,k,nu,t=par(e)
                    Fq=cdf(np.expm1(q),e); F0.setdefault(m,Fq)
                    R.append(dict(series=name,rule=rule,bounds=bn,model=m,n=n,loglik=l,BIC=bic[m],sigma=s,delta=dl,kappa=k,nu=nu,tau=t,endpoint_index=nu*k,at_bound=at,max_cdf_change=np.abs(Fq-F0[m]).max(),closing_gaps_below_longest=bool(np.all(D['c']<=D['m']))))
                sel=select(bic)
                for x in R: x['selected_nested']=sel
                rows+=R
            print(name,rule,'done',flush=True)
    pd.DataFrame(rows).to_csv(out,index=False)
if __name__=='__main__': main(sys.argv[1],sys.argv[2])
