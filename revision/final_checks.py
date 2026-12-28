from checks import *
from scipy.special import gammainc,gammaincc,gammaln
b=pd.read_csv(O/'boundary.csv');res=[]
for _,r in b.iterrows():
 d,k,v,t=r.delta,r.kappa,r.nu,r.tau;s=2.;z=r.z_low
 w=s*z**(1/v);y=np.expm1(w);a=s**(-v);lp=k*np.log(a)+(v*k-1)*np.log(y)+np.log(v*(1-d))-gammaln(k)
 def vals(z):
  w=s*z**(1/v);mix=(1-d)*np.exp((k-1)*np.log(z)-z-gammaln(k))+d*np.exp((k+t-1)*np.log(z)-z-gammaln(k+t));jac=v*z/w*np.exp(-w);sf=(1-d)*gammaincc(k,z)+d*gammaincc(k+t,z);return mix*jac,sf,jac
 pdf,sf,jac=vals(z);F=(1-d)*gammainc(k,z)+d*gammainc(k+t,z)
 cdfrel=abs((1-d)*a**k*y**(v*k)/np.exp(gammaln(k+1))/F-1)
 f2,s2,j2=vals(r.z_high)
 res.append([cdfrel,abs(np.exp(lp)/pdf-1),abs(np.exp(lp)/(pdf/sf)-1),abs(j2/(f2/s2)-1)])
b[['x_cdf_error','x_density_error','x_hazard_error','tail_hazard_error']]=res;b.to_csv(O/'asymptotics.csv',index=False)
evs=pd.read_csv('data/afad_interevent_times_m25.csv')
keep=ev.sort_values(['analysisProvince','eventDate','id']).copy();keep['seconds']=keep.groupby('analysisProvince').eventDate.diff().dt.total_seconds()
assert np.array_equal(np.sort(keep.loc[keep.seconds>1,'seconds']),np.sort(evs.interval_seconds))
assert len(evs)==9355 and len(ev)==9403
# Profile confidence sets resolved on a finer local grid with warm starts and disconnected regions allowed.
def dense(pr):
 m='FPGLB' if pr=='Malatya' else 'PGLB'
 x,c=data(pr);f=obs(x,c,m);r,_=fit(f,m,initial(m,pr));best=r.fun
 grid=np.unique(np.r_[.0005,np.arange(.005,1,.01),expit(r.x[1]),.9995]);vals=np.full(len(grid),np.inf)
 for order in [range(len(grid)),reversed(range(len(grid)))]:
  prev=np.delete(r.x,1)
  for i in order:
   d=grid[i];a=logit(d)
   fits=[minimize(lambda y:-f(np.insert(y,1,a)),s,method='L-BFGS-B',bounds=[bounds[j] for j in ids[m] if j!=1],options={'ftol':1e-12}) for s in [prev,np.delete(r.x,1)]]
   opt=min(fits,key=lambda x:x.fun);prev=opt.x;vals[i]=min(vals[i],opt.fun)
 return pd.DataFrame({'province':pr,'delta':grid,'LR':2*(vals-min(best,min(vals)))})
if __name__=='__main__':
 with Pool(2) as pool:p=pd.concat(pool.map(dense,['Malatya','Osmaniye']))
 p.to_csv(O/'profile_detail.csv',index=False)
