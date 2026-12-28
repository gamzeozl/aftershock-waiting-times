"""Independent scrambled Sobol integrations of the finite-sample posterior."""
from simulation import *
from scipy.stats import qmc,norm
from scipy.special import logsumexp
from checks import hess
names=['sigma','delta','kappa','nu','tau']
def run(job, power=15):
 q,i=job;seed=6341+51000+100+i*100+int(q/.4)*100000
 x,c,truth=sample('FPGLB',50,q,np.random.default_rng(seed));y=np.log1p(x);lw=np.log(y)
 parts=[];ess=[]
 for j in range(4):
  a=norm.ppf(qmc.Sobol(5,scramble=True,seed=seed+431*j+1).random_base2(power))*[1,1.5,1,1,1]+[1.2,0,0,0,0]
  s,d,k,v,t=np.exp(a[:,0]),expit(a[:,1]),np.exp(a[:,2]),1+np.exp(a[:,3]),np.exp(a[:,4])
  # Work in chunks to limit memory. Constants common to particles cancel.
  ll=[]
  for ss,dd,kk,vv,tt in zip(*[np.array_split(ar,2**(power-10)) for ar in (s,d,k,v,t)]):
   zlog=vv[:,None]*(lw-np.log(ss[:,None]));h=np.log(dd)-np.log1p(-dd)+gammaln(kk)-gammaln(kk+tt)
   l=(kk[:,None]*zlog-np.exp(zlog)+np.logaddexp(0,h[:,None]+tt[:,None]*zlog)).sum(axis=1)+len(x)*(np.log(vv)+np.log1p(-dd)-gammaln(kk))
   if len(c):
    z=(np.log1p(c[0])/ss)**vv;l+=len(c)*np.log((1-dd)*gammaincc(kk,z)+dd*gammaincc(kk+tt,z))
   ll.extend(l)
  ll=np.array(ll);w=np.exp(ll-logsumexp(ll));ess.append(1/sum(w*w))
  pp=[]
  for val in (s,d,k,v,t):
   order=np.argsort(val);low,hi=np.interp([.025,.975],np.cumsum(w[order]),val[order]);pp.append([w@val,low,hi])
  parts.append(pp)
 if min(ess)<120 and power<19:return run(job,power+2)
 parts=np.array(parts);mu=parts.mean(axis=0);f=simlik(x,c,'FPGLB');r,_=fit(f,'FPGLB');s,d,k,v,t,g=natural(r.x,'FPGLB')
 H=hess(f,r.x);wok=np.linalg.eigvalsh(H).min()>0 and np.linalg.cond(H)<1e9
 se=np.sqrt(np.diag(np.linalg.inv(H))) if wok else np.full(5,np.nan)
 lo=natural(r.x-1.96*se,'FPGLB');hi=natural(r.x+1.96*se,'FPGLB')
 return [dict(q=q,rep=i,power=power,parameter=name,truth=truth[j],post_mean=mu[j,0],lo=mu[j,1],hi=mu[j,2],mcse_mean=parts[:,j,0].std(ddof=1)/2,ess_min=min(ess),MLE=[s,d,k,v,t][j],wald_lo=lo[j],wald_hi=hi[j]) for j,name in enumerate(names)]
if __name__=='__main__':
 import csv
 with Pool(6) as pool,open(O/'bayes_simulation.csv','w') as fp:
  w=None
  for rows in pool.imap_unordered(run,[(q,i) for i in range(100) for q in [0,.4]]):
   if w is None:w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader()
   w.writerows(rows);fp.flush()
