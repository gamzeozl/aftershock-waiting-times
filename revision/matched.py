from simulation import *
from checks import hess
def one(job):
 m,n,q,rep=job
 x,c,truth=sample(m,n,q,np.random.default_rng(739986+n+rep*31+int(q*5000)+(m=='FPGLB')*401))
 f=simlik(x,c,m);r,ss=fit(f,m,nstart=2);bd=[bounds[j] for j in ids[m]]
 def convert(y):
  z=y.copy();z[0]=-y[0]/(1+np.exp(y[3]));return z
 def alpha(z):
  y=z.copy();y[0]=-z[0]*(1+np.exp(z[3]));return y
 def obj(y):
  z=convert(y)
  # Same feasible set; a quadratic penalty outside log-sigma limits.
  return -f(z)+1e6*(max(0,bd[0][0]-z[0])**2+max(0,z[0]-bd[0][1])**2)
 starts=[initial(m,'none'),np.array([1.1,-1,-.2,.6,.7])[:len(bd)]]
 ars=[minimize(obj,alpha(y),bounds=[(-160,160)]+bd[1:],method='L-BFGS-B',options={'ftol':1e-12,'maxiter':500}) for y in starts]
 ra=min(ars,key=lambda r:r.fun);v=natural(r.x,m)
 return dict(model=m,n=n,censor=q,rep=rep,sigma_est=v[0],alpha_derived=v[0]**(-v[3]),alpha_fit=natural(convert(ra.x),m)[0]**(-natural(convert(ra.x),m)[3]),true_sigma=truth[0],true_alpha=truth[-1],score_sigma=np.max(abs(approx_derivative(lambda z:np.array([f(z)]),r.x))),score_alpha=np.max(abs(approx_derivative(lambda y:np.array([f(convert(y))]),ra.x))),success_sigma=r.success,success_alpha=ra.success,edge_sigma=min(min(y-l,h-y) for y,(l,h) in zip(r.x,bd)),start_gap=abs(ss[0].fun-ss[1].fun),alpha_minus_sigma_ll=f(convert(ra.x))-f(r.x))
if __name__=='__main__':
 with Pool(4) as pool:pd.DataFrame(pool.map(one,[(m,n,q,i) for m in ['FPGLB','PGLB'] for n,q in [(50,.4),(250,.4),(1000,0)] for i in range(60)])).to_csv(O/'paired_coordinates.csv',index=False)
