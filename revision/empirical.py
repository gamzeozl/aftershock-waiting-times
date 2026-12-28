from core import *
def mc():
 rows=[]
 days=(ev.eventDate-start).dt.total_seconds()/86400
 for a,b in [(0,1),(1,7),(7,30),(30,365),(0,365)]:
  mags=ev.loc[(days>=a)&(days<b),'magnitude'].to_numpy();bins=np.round(np.arange(2.5,6,.1),1);mode=bins[np.argmax([sum(np.abs(mags-z)<.05) for z in bins])]
  for z in bins:
   t=mags[mags>=z-1e-8];n=len(t)
   if n<30:continue
   grid=np.arange(z,mags.max()+.05,.1);ob=np.array([sum(t>=x-1e-7) for x in grid]);beta=1/(t.mean()-z+.05);pred=n*np.exp(-beta*(grid-z));gof=100*(1-sum(abs(ob-pred))/sum(ob))
   rows.append([a,b,mode,z,n,gof])
 out=pd.DataFrame(rows,columns=['day0','day1','MAXC','threshold','n','GOF']);out.to_csv(O/'completeness.csv',index=False)
 return out
def task(job):
 province,condition,cut,a,b,u,short,m=job
 x,c=data(province,cut,a,b);n=sum(x>1/60)+len(c)+(sum(x<=1/60) if short else 0)
 if m in ids:
  f=obs(x,c,m,u,short,fast=False);res,_=fit(f,m,initial(m,province));sv,d,k,v,t,g=natural(res.x,m)
 else:
  res=ic(x[x>1/60],c,m);sv=d=k=v=t=g=np.nan
 return dict(province=province,condition=condition,M=cut,day0=a,day1=b,u=u,short=short,model=m,n=n,loglik=-res.fun,BIC=2*res.fun+len(res.x)*np.log(n),sigma=sv,delta=d,kappa=k,nu=v,tau=t,gamma=g,endpoint=k*v,success=res.success)
if __name__=='__main__':
 M=mc();print(M[M.GOF>=90].groupby('day0').first(),flush=True)
 jobs=[]
 for p in ['All',*term.province]:
  jobs.extend((p,'reference',2.5,0,None,1,False,m) for m in base+['ELB','EB','gamma','weibull','lognormal','ggamma'])
 for p in ['All','Kahramanmaraş','Malatya']:
  high=M.query('day0==0 and day1==1 and GOF>=90').threshold.min()
  cases=[('M3',3,0,None,1,False),('Mhigh',max(3.5,high) if np.isfinite(high) else 3.5,0,None,1,False),('early',2.5,0,7,1,False),('middle',2.5,7,30,1,False),('late',2.5,30,None,1,False),('u0.5',2.5,0,None,.5,False),('u5',2.5,0,None,5,False),('interval',2.5,0,None,1,True)]
  jobs.extend((p,*cond,m) for cond in cases for m in base)
 # Save each row immediately so long fits cannot obscure completed cells.
 import csv
 with Pool(5) as pool,open(O/'empirical.csv','w') as fp:
  w=None
  for row in pool.imap_unordered(task,jobs):
   if w is None:w=csv.DictWriter(fp,fieldnames=row);w.writeheader()
   w.writerow(row);fp.flush()
