from simulation import *
from scipy.integrate import quad
from scipy.special import gammaincinv
from scipy.stats import chi2
from scipy.optimize import brentq
def hess(f,q):
 J=lambda z:approx_derivative(lambda v:np.array([-f(v)]),z,abs_step=2e-5).ravel()
 h=approx_derivative(J,q,abs_step=2e-4);return (h+h.T)/2
def assess(prov):
 sm=pd.read_csv('tables/bic_selected_models.csv');m=sm.query("analysis=='terminal_right_censored' and province==@prov").iloc[0].model
 x,c=data(prov);f=obs(x,c,m);res,_=fit(f,m,initial(m,prov));q=res.x
 def tosig(y):
  z=y.copy();z[0]=-y[0]/(1+np.exp(y[ids[m].index(3)]) if 3 in ids[m] else 2);return z
 def fa(y):return f(tosig(y))
 al=q.copy();al[0]=-q[0]*natural(q,m)[3]
 H=hess(f,q);Ha=hess(fa,al);J=approx_derivative(lambda t:f(t,True),q);n=len(J);L=int(np.floor(4*(n/100)**(2/9)))
 meat=J.T@J
 for lag in range(1,L+1):
  a=J[lag:].T@J[:-lag];meat+=(1-lag/(1+L))*(a+a.T)
 ok=np.linalg.eigvalsh(H).min()>0 and np.linalg.cond(H)<1e10
 cov=np.linalg.inv(H) if ok else H*np.nan
 jac=approx_derivative(lambda v:np.array(natural(v,m))[ids[m]],q)
 se=np.sqrt(np.diag(jac@cov@jac.T));rob=np.sqrt(np.diag(jac@cov@meat@cov@jac.T))
 prof=[]
 for delta in np.r_[.005,np.arange(.05,1,.05),.995]:
  def insert(y):return np.insert(y,1,logit(delta))
  opts=[minimize(lambda y:-f(insert(y)),np.delete(s,1),bounds=[bounds[j] for j in ids[m] if j!=1],method='L-BFGS-B',options={'ftol':1e-12}) for s in [q,initial(m,'none')]]
  prof.append([prov,m,delta,min(z.fun for z in opts)])
 best=min([res.fun]+[a[-1] for a in prof])
 return [[prov,m,n,L,k,est,s,h,np.linalg.cond(H),np.linalg.cond(Ha),np.linalg.eigvalsh(H).min()] for k,est,s,h in zip(np.array(['sigma','delta','kappa','nu','tau','g'])[ids[m]],np.array(natural(q,m))[ids[m]],se,rob)],[[*a[:3],2*(a[-1]-best)] for a in prof]
def analytic():
 rows=[]
 for d,k,v,t in [(.001,.7,2.2,2),(.999,.7,2.2,2),(.6,.7,2.2,.001),(.5,.3,1.6,3),(.4,2,4,.2),(.25,.8,2.2,.4),(.55,1.2,2.8,1),(.75,.6,1.7,3)]:
  def g(z):return (1-d)*np.exp((k-1)*np.log(z)-z-gammaln(k))+d*np.exp((k+t-1)*np.log(z)-z-gammaln(k+t))
  def F(z):return (1-d)*gammainc(k,z)+d*gammainc(k+t,z)
  # integrate density on log latent scale; check mean independently by mixing component integrals.
  sig=2
  norm=quad(lambda y:g(np.exp(y))*np.exp(y),-120,7,epsabs=1e-11)[0]
  mu=quad(lambda y:g(np.exp(y))*np.exp(y+sig*np.exp(y/v)),-120,7)[0]
  mus=[quad(lambda y:np.exp(shape*y-np.exp(y)-gammaln(shape)+sig*np.exp(y/v)),-120,7)[0] for shape in [k,k+t]]
  errs=[]
  for p in [.001,.1,.5,.9,.999]:
   lz=brentq(lambda y:F(np.exp(y))-p,-120,7);x=np.exp(sig*np.exp(lz/v));errs.append(abs(F((np.log(x)/sig)**v)-p))
  for z0,z1 in [(1e-4,20),(1e-8,80),(1e-12,200)]:
   low=(1-d)*np.exp(k*np.log(z0)-gammaln(k+1));tail=d*np.exp((k+t-1)*np.log(z1)-z1-gammaln(k+t));surv=(1-d)*gammaincc(k,z1)+d*gammaincc(k+t,z1)
   rows.append([d,k,v,t,z0,z1,abs(low/F(z0)-1),abs(tail/surv-1),norm,max(errs),mu,abs(mu-((1-d)*mus[0]+d*mus[1]))])
 pd.DataFrame(rows,columns=['delta','kappa','nu','tau','z_low','z_high','cdf_relerr','surv_relerr','integral','max_inverse_error','mean','mean_difference']).to_csv(O/'boundary.csv',index=False)
if __name__=='__main__':
 analytic()
 with Pool(4) as p:q=p.map(assess,term.province.tolist())
 pd.DataFrame(sum([a for a,b in q],[]),columns=['province','model','n','lag','parameter','estimate','iid_se','HAC_se','cond_sigma','cond_alpha','min_eigen']).to_csv(O/'hac.csv',index=False)
 pd.DataFrame(sum([b for a,b in q],[]),columns=['province','model','delta','LR']).to_csv(O/'profiles.csv',index=False)
