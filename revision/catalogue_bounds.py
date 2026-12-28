
import sys,os,numpy as np,pandas as pd; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
import run_catalogue_checks as R; from multiprocessing import Pool
K=os.path.dirname(H)+'/'; ev=pd.read_csv(K+'data/afad_2023_11il_m25.csv',parse_dates=['eventDate']); term=pd.read_csv(K+'tables/terminal_right_censoring.csv').province.tolist()
end=pd.Timestamp('2024-02-06 01:17:32'); start=end-pd.DateOffset(years=1); co=pd.read_csv(K+'revision/out/completeness.csv')
BC=np.array([[-4,5],[-9,9],[-4,4],[-4,3.3],[-4,3]],float); BS=dict(code=BC,H=R.BO,wide=R.BW)
def gaps(prov,tv):
    d=(ev.eventDate-start).dt.total_seconds()/86400; cut=np.full(len(ev),2.5)
    if tv:
        for a,b in((0,1),(1,7),(7,30),(30,365)): cut[(d>=a)&(d<b)]=co.query('day0==@a and day1==@b and GOF>=90').threshold.min()
    g=ev[(ev.eventDate>=start)&(ev.eventDate<end)&(ev.magnitude>=cut-1e-9)&ev.analysisProvince.isin(term)]
    if prov!='All': g=g[g.analysisProvince==prov]
    o=[]
    for _,h in g.groupby('analysisProvince'):
        t=h.eventDate.sort_values(); o+=[(x,1) for x in t.diff().dt.total_seconds().dropna()]+[((end-t.iloc[-1]).total_seconds(),0)]
    return pd.DataFrame(o,columns=['gap_seconds','event'])
def one(a):
    prov,des=a; D=R.prepare(gaps(prov,des=='complete')); rule='reference' if des=='reference' else 'interval'; n=len(D['ly'])+len(D['c'])+(D['n0']+D['n1'] if rule=='interval' else 0)
    keep={m:[] for m in R.FREE}; q=np.quantile(np.exp(D['ly']),np.arange(1,100)/100); G=np.concatenate([np.expm1(q)]); F0={}; out=[]
    for bn in ('code','H','wide'):
        bic={}; rr=[]
        for m in R.FREE:
            e,l,at=R.fit(D,rule,m,BS[bn],keep[m]); keep[m].append(e.copy()); bic[m]=-2*l+len(R.FREE[m])*np.log(n); s,dl,_,k,nu,t=R.par(e); F=R.cdf(G,e); F0.setdefault(m,F)
            rr.append(dict(series=prov,design=des,bounds=bn,model=m,n=n,loglik=l,BIC=bic[m],sigma=s,delta=dl,kappa=k,nu=nu,tau=t,nuk=nu*k,at=at,dF=np.abs(F-F0[m]).max(),cmax=D['c'].max() if len(D['c']) else np.nan,xmax=(np.exp(D['ly'].max())),below=bool(np.all(np.log1p(D['c'])<np.exp(D['ly'].max())))))
        sel=R.select(bic); [x.update(MN=sel) for x in rr]; out+=rr
    return out
if __name__=='__main__':
    J=[(p,d) for p in ['All','Kahramanmaraş','Malatya','Hatay','Adıyaman']+[t for t in term if t not in('Kahramanmaraş','Malatya','Hatay','Adıyaman')] for d in ('reference','rounding','complete')]
    with Pool(2) as p: r=sum(p.map(one,J,chunksize=1),[])
    pd.DataFrame(r).to_csv(K+'revision/out/catalogue_bounds_check.csv',index=False)
