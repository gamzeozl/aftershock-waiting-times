from core import *
def refine(p):
 x,c=data(p);x=x[x>1/60];lx,lc=np.log(x),np.log(c)
 def f(a):
  mu,ls,q=a;s=np.exp(ls);y=(lx-mu)/s;yc=(lc-mu)/s
  if abs(q)<1e-5:return (-.5*y*y-ls-lx-.5*np.log(2*np.pi)).sum()+log_ndtr(-yc).sum()
  k=q**-2;v=q*y
  cp=k*np.log(k)-gammaln(k)-k+np.log(abs(q)) if k<1e5 else -.5*np.log(2*np.pi)-1/(12*k)
  logd=cp-ls-lx+k*(v-np.expm1(v));zc=k*np.exp(q*yc)
  sf=gammaincc(k,zc) if q>0 else gammainc(k,zc)
  return logd.sum()+np.log(np.maximum(sf,1e-300)).sum()
 rows=[]
 for m in ['lognormal','ggamma']:
  fits=[]
  for a in ([0] if m=='lognormal' else [-1,-.2,.1,1]):
   ini=[lx.mean(),np.log(lx.std()),a]
   if m=='lognormal':res=minimize(lambda z:-f([*z,0]),ini[:2],method='Nelder-Mead',options={'xatol':1e-9,'fatol':1e-9})
   else:res=minimize(lambda z:-f(z),ini,method='Nelder-Mead',options={'maxiter':1000,'xatol':1e-8,'fatol':1e-8})
   fits.append(res)
  r=min(fits,key=lambda z:z.fun);rows.append([p,m,-r.fun,2*r.fun+len(r.x)*np.log(len(x)+len(c)),r.success,*r.x,*([] if m=='ggamma' else [0])])
 return rows
if __name__=='__main__':
 with Pool(4) as pool:rows=sum(pool.map(refine,['All',*term.province]),[])
 out=pd.DataFrame(rows,columns=['province','model','loglik','BIC','success','mu','logdisp','Q']);out.to_csv(O/'competitors.csv',index=False)
 e=pd.read_csv(O/'empirical.csv')
 for _,r in out.iterrows():
  mask=(e.province==r.province)&(e.condition=='reference')&(e.model==r.model)
  for k in ['loglik','BIC','success']:e.loc[mask,k]=r[k]
 e.to_csv(O/'empirical_final.csv',index=False)
