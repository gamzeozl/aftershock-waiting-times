from core import *
from scipy.optimize import brentq
def sample(m,n,q,rng):
 v,k,d,t,alpha=(2.4,1.1,.5,1,.06) if m=='PGLB' else (2.6,.75,.55,2.5,.05)
 s=alpha**(-1/v);z=rng.gamma(k+t*(rng.random(n)<d));x=np.expm1(s*z**(1/v))
 cap=np.inf if q==0 else np.expm1(s*brentq(lambda z:(1-d)*gammainc(k,z)+d*gammainc(k+t,z)-(1-q),1e-10,30)**(1/v))
 return x[x<=cap],np.full(sum(x>cap),cap),[s,d,k,v,t,alpha]
def sim(job):
 m,n,q,i=job; rng=np.random.default_rng(13515+i+10000*n+int(1e6*q)+(m=='FPGLB')*123456)
 x,c,truth=sample(m,n,q,rng)
 # Simulated uncensored values are exact irrespective of their magnitude.
 f=simlik(x,c,m)
 r,rr=fit(f,m,nstart=2);bd=np.array([bounds[j] for j in ids[m]])
 grad=np.max(abs(approx_derivative(lambda z:np.array([f(z)]),r.x).ravel()))
 edge=np.min(np.minimum(r.x-bd[:,0],bd[:,1]-r.x));s,d,k,v,t,g=natural(r.x,m)
 out=dict(model=m,n=n,censor=q,rep=i,success=r.success,score=grad,edge=edge,strict=bool(r.success and grad<.005 and edge>1e-5),spread=abs(rr[0].fun-rr[1].fun))
 for nm,est,tr in zip(['sigma','delta','kappa','nu','tau','alpha'],[s,d,k,v,t,s**-v],truth):out[nm]=est;out['true_'+nm]=tr
 return out
def simlik(x,c,m):
 # obs() has a catalogue-only 1-second filter; disable for a continuous simulation.
 return obs(x,c,m,minsec=-1)
if __name__=='__main__':
 import csv
 jobs=[(m,n,q,i) for i in range(60) for m in ['PGLB','FPGLB'] for n in [30,50,100] for q in [0,.4]]
 with Pool(4) as pool,open(O/'small_sample.csv','w') as fp:
  w=None
  for row in pool.imap_unordered(sim,jobs):
   if w is None:w=csv.DictWriter(fp,fieldnames=row);w.writeheader()
   w.writerow(row);fp.flush()
