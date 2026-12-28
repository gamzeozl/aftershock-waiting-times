from simulation import *
from scipy.stats import rankdata,norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def diagnostics(a):
 # Independent population representatives; split rank and folded R-hat.
 a=np.concatenate([a[:,:a.shape[1]//2],a[:,-(a.shape[1]//2):]],axis=0)
 def calc(x):
  m,n=x.shape;w=np.var(x,axis=1,ddof=1).mean();vp=(n-1)/n*w+np.var(x.mean(1),ddof=1)
  if w<=0:return np.inf,1
  y=x-x.mean(1)[:,None];ac=np.fft.irfft(abs(np.fft.rfft(y,n=2*n))**2)[:,:n].mean(0)/n
  rho=1-(w-ac)/vp;pair=rho[:2*(n//2)].reshape(-1,2).sum(1);ix=np.where(pair<0)[0];pair=pair[:ix[0] if ix.size else len(pair)];ess=m*n/max(1,2*np.minimum.accumulate(pair).sum()-1)
  return np.sqrt(vp/w),ess
 def rank(x):return norm.ppf((rankdata(x).reshape(x.shape)-.375)/(x.size+.25))
 r,e=calc(rank(a));rf,_=calc(rank(abs(a-np.median(a))))
 return max(r,rf),e,min(calc((a<=v).astype(float))[1] for v in np.quantile(a,[.05,.95]))
def chain(job):
 name,m,x,c,fac,seed,steps,warm,sim=job
 f=simlik(x,c,m) if sim else obs(x,c,m)
 rng=np.random.default_rng(seed);dim=len(ids[m]);nwalk=12
 mean=np.array([1.2,0,0,0,0,0])[ids[m]];sd=np.array([1,1.5,1,1,1,1])[ids[m]]*fac
 def target(q):
  if np.max(abs(q))>25:return -np.inf
  v=f(q)-.5*np.sum(((q-mean)/sd)**2);return v if np.isfinite(v) else -np.inf
 res=minimize(lambda y:-target(y),initial(m,name),method='L-BFGS-B',bounds=[bounds[j] for j in ids[m]])
 pop=res.x+rng.normal(size=(nwalk,dim))*.24;lp=np.array([target(z) for z in pop]);keep=[]
 for it in range(warm+steps):
  for half in [0,1]:
   active=np.arange(half,nwalk,2); pool=np.arange(1-half,nwalk,2);a=rng.integers(len(pool),size=len(active));b=(a+rng.integers(1,len(pool),size=len(active)))%len(pool)
   scale=rng.choice([.45,2.38/np.sqrt(2*dim),1.0]); delta=scale*(pop[pool[a]]-pop[pool[b]])+rng.normal(size=(len(active),dim))*.007
   prop=pop[active]+delta;val=np.array([target(z) for z in prop]);ok=np.log(rng.random(len(active)))<val-lp[active];pop[active[ok]]=prop[ok];lp[active[ok]]=val[ok]
  if it>=warm and it%2==0:keep.append(pop.copy())
 return np.asarray(keep)
def study(case):
 name,m,fac,rep,scenario=case;sim=rep>=0;seed=6341+(0 if name=='Malatya' else 51000)+round(100*fac)+max(0,rep)*100+scenario*100000
 if sim:
  x,c,truth=sample(m,50,scenario*.4,np.random.default_rng(seed));steps,warm=600,400
 else:
  x,c=data(name);truth=[np.nan]*6;steps,warm=2200,1200
 arr=np.array([chain((name,m,x,c,fac,seed+7919*i,steps,warm,sim)) for i in range(4)])
 out=[]
 for j,par in enumerate(['sigma','delta','kappa','nu','tau'][:arr.shape[-1]]):
  vals=arr[:,:,:,j];vals=expit(vals) if j==1 else np.exp(vals)+(j==3)
  # Diagnostics use walker 0 of each independent ensemble (never walkers in one ensemble as independent chains).
  trace=vals[:,:,0];rh,bulk,tail=diagnostics(trace);lo,hi=np.quantile(vals,[.025,.975]);mu=vals.mean()
  out.append(dict(case=name,model=m,prior_factor=fac,rep=rep,q=scenario*.4,parameter=par,truth=truth[j],mean=mu,lo=lo,hi=hi,Rhat=rh,bulkESS=bulk,tailESS=tail))
  if not sim:
   fn=O/f'trace_{name}_{fac}_{par}.png';fig,ax=plt.subplots(figsize=(5,2));ax.plot(trace.T,alpha=.7,lw=.45);ax.set(xlabel='Retained draw (every second sweep)',ylabel=par);fig.tight_layout();fig.savefig(fn,dpi=95);plt.close(fig)
 return out
if __name__=='__main__':
 import csv
 jobs=[('Malatya','FPGLB',fac,-1,0) for fac in [1,.7,1.5]]+[('simulation','FPGLB',1,i,q) for i in range(24) for q in [0,1]]
 with Pool(7) as pool,open(O/'posterior.csv','w') as fp:
  w=None
  for rows in pool.imap_unordered(study,jobs):
   if w is None:w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader()
   w.writerows(rows);fp.flush()
