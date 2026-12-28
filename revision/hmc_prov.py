"""Replica-exchange Hamiltonian Monte Carlo for the primary Malatya prior."""
import os
from posterior import diagnostics
MODE=os.getenv("HMC_PRIOR","baseline")
PROV=os.getenv("HMC_PROV","Malatya")
SWEEPS=os.getenv("HMC_SWEEPS")
INTERVAL=os.getenv("HMC_INTERVAL")=="1"
from checks import *
from scipy.special import digamma
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def run(rep):
 x0,c=data(PROV); x=x0[x0>1.00000001/60];hi=x0[x0<=1.00000001/60]+1/60 if INTERVAL else np.array([]);wh=np.log(np.log1p(hi));w=np.log(np.log1p(x));wc=np.log(np.log1p(c));N=len(w)
 f=obs(x0,c,'FPGLB',1,INTERVAL);prior=np.array([1.2,0,0,0,0]);sd=np.array([1,1.5,1,1,1])
 if MODE=="tight":sd*=.7
 if MODE=="wide":sd*=1.5
 def priorlog(q):
  return priorfg(q)[0]
 def priorfg(q):
  if MODE!="original":return -.5*np.sum(((q-prior)/sd)**2),-(q-prior)/sd**2
  v=1+np.exp(q[3]);p=q.copy();p[0]=-v*q[0];ss=np.array([2.5,1.5,1,1,1]);grad=-p/ss**2;g=grad.copy();g[0]=-v*grad[0];g[3]+=-(v-1)*q[0]*grad[0]+(v-1)/v
  return -.5*np.sum((p/ss)**2)+np.log(v),g
 def vg(q,beta):
  if np.max(abs(q))>14:return -np.inf,np.zeros(5)
  s,d,k,v,t,_=natural(q,'FPGLB');slog=q[0];lz=v*(w-slog);z=np.exp(lz);h=q[1]+gammaln(k)-gammaln(k+t)+t*lz;weight=expit(h)
  val=(k*lz-z+np.logaddexp(0,h)).sum()+N*(np.log(v)+np.log1p(-d)-gammaln(k))
  az=k+t*weight-z
  grad=np.array([-v*az.sum(),weight.sum()-N*d,k*(lz.sum()-N*digamma(k)+weight.sum()*(digamma(k)-digamma(k+t))), (v-1)*(N/v+np.dot(az,w-slog)), t*np.dot(weight,lz-digamma(k+t))])
  def surv(a):
   ss,dd,kk,vv,tt,_=natural(a,'FPGLB');zz=np.exp(vv*(wc-a[0]))
   out=np.log(np.maximum((1-dd)*gammaincc(kk,zz)+dd*gammaincc(kk+tt,zz),1e-300)).sum()
   if len(wh):
    zh=np.exp(vv*(wh-a[0]));out+=np.log(np.maximum((1-dd)*gammainc(kk,zh)+dd*gammainc(kk+tt,zh),1e-300)).sum()
   return out
  val+=surv(q); eps=1e-5
  for i in range(5):
   e=np.zeros(5);e[i]=eps;grad[i]+=(surv(q+e)-surv(q-e))/(2*eps)
  lp,gp=priorfg(q);return beta*val+lp,beta*grad+gp
 rng=np.random.default_rng(9617+rep);betas=[1,.55,.25,.08,.015];mass=[];points=[];stats=[];steps=np.full(len(betas),.45)
 for beta in betas:
  z=minimize(lambda q:-vg(q,beta)[0],initial('FPGLB',PROV),method='L-BFGS-B',bounds=bounds[:5]).x
  H=hess(lambda q:vg(q,beta)[0],z);e,V=np.linalg.eigh(H);M=(V*np.clip(e,.5,1e6))@V.T
  mass.append((np.linalg.cholesky(M),np.linalg.inv(M)));points.append(z+rng.normal(size=5)*.03);stats.append(vg(points[-1],beta))
 # Compare analytic gradient with finite differences at the launch before running chains.
 v,g=vg(points[0],1);num=approx_derivative(lambda y:np.array([vg(y,1)[0]]),points[0]).ravel()
 assert max(abs(g-num))<.02
 draws=[];accepted=np.zeros(len(betas));swaps=np.zeros(len(betas)-1)
 total,warm=(6500,1500) if MODE=="wide" else (2000,600)
 if SWEEPS: total,warm=map(int,SWEEPS.split(","))
 for it in range(total):
  for j,beta in enumerate(betas):
   q=points[j].copy();v,g=stats[j];Ch,inv=mass[j];p=Ch@rng.normal(size=5);k0=p@inv@p/2;dt=steps[j]*rng.uniform(.8,1.2);p+=dt*g/2
   for h in range(rng.integers(3,12)):
    q=q+dt*(inv@p);vn,gn=vg(q,beta)
    if not np.isfinite(vn) or not np.isfinite(gn).all():break
    p+=dt*gn
   if np.isfinite(vn) and np.isfinite(gn).all():
    p-=dt*gn/2;prob=min(1,np.exp(min(0.,vn-v+k0-p@inv@p/2)))
   else:prob=0
   if rng.random()<prob:points[j]=q;stats[j]=(vn,gn);accepted[j]+=1
   if it<warm:steps[j]=np.clip(steps[j]*np.exp((prob-.75)*.15/(1+it/40)**.55),.006,1.5)
  for j in range(it%2,len(betas)-1,2):
   k=j+1;lj=(stats[j][0]-priorlog(points[j]))/betas[j];lk=(stats[k][0]-priorlog(points[k]))/betas[k]
   if np.log(rng.random())<(betas[j]-betas[k])*(lk-lj):
    points[j],points[k]=points[k],points[j];stats[j]=vg(points[j],betas[j]);stats[k]=vg(points[k],betas[k]);swaps[j]+=1
  if it>=warm:draws.append(natural(points[0],'FPGLB')[:5])
 return np.array(draws),accepted/total,swaps/(total/2)
if __name__=='__main__':
 with Pool(int(os.getenv('HMC_POOL','4'))) as p:r=p.map(run,range(4))
 A=np.array([x[0] for x in r]);np.savez_compressed(O/(PROV+('_interval' if INTERVAL else '')+'_tempered_HMC_draws'+('' if MODE=='baseline' else '_'+MODE)+'.npz'),draws=A,acceptance=[x[1] for x in r],swaps=[x[2] for x in r])
 rows=[];fig,axes=plt.subplots(5,1,figsize=(7,7),sharex=True)
 for j,name in enumerate(['sigma','delta','kappa','nu','tau']):
  a=A[:,:,j];axes[j].plot(a.T,lw=.4,alpha=.7);axes[j].set_ylabel(name);rows.append([name,a.mean(),np.median(a),*np.quantile(a,[.025,.975]),*diagnostics(a)])
 axes[-1].set_xlabel('Post-warm-up sweep');fig.tight_layout();fig.savefig(O/(PROV+('_interval' if INTERVAL else '')+'_HMC_trace'+('' if MODE=='baseline' else '_'+MODE)+'.pdf'));plt.close(fig)
 pd.DataFrame(rows,columns=['parameter','mean','median','lower','upper','rhat','bulk','tail']).to_csv(O/(PROV+('_interval' if INTERVAL else '')+'_HMC_diagnostics'+('' if MODE=='baseline' else '_'+MODE)+'.csv'),index=False)
