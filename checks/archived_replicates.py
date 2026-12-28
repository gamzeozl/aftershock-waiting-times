
import sys,os,json,numpy as np; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); sys.path.insert(1,H+'/../simulation')
import fpm, fpglb as F, mlsim, cri; from scipy.stats import qmc,norm; from multiprocessing import Pool
SD=np.array([1,1.5,1,1,1.]); M0=np.array([1.2,0,0,0,0.])
TA=dict(sigma=F.alpha_to_sigma(.05,2.6),delta=.55,kappa=.75,nu=2.6,tau=2.5); TB=dict(sigma=float(np.exp(.2)),delta=.2,kappa=1.5,nu=1.8,tau=5.)
MC=M0+np.sign(M0-F.working(**TA))*SD; DS={'A':(TA,M0,'A'),'B':(TB,M0,'B'),'C':(TA,MC,'A')}
QC={(k,.4):F.quantile(.6,**DS[k][0])[0] for k in 'AB'}
def LL(E,ly,lc,nC): o=np.empty(len(E)); fpm.L.llmany(np.ascontiguousarray(E),len(E),ly,len(ly),lc,nC,o); return o
def bay(a):
    d,c,r=a; th,m,ds=DS[d]; rng=np.random.default_rng([ord(ds),int(c*100),r]); cp=QC[ds,.4] if c else None
    x,cs=F.simulate(rng,50,**th,cens_point=cp); ly=np.log(np.log(x[~cs])); nC=int(cs.sum()); lc=float(np.log(np.log(cp))) if c else 0.
    r2=np.random.default_rng([ord(d),7,int(c*100),r]); S=[];es=[]
    for k in range(4):
        mm=15
        while True:
            u=qmc.Sobol(d=5,scramble=True,seed=r2.integers(2**63)).random_base2(mm); E=m+SD*norm.ppf(np.clip(u,1e-12,1-1e-12)); e,res,w=cri.summ(E,LL(E,ly,lc,nC))
            if e>=120 or mm>=19: break
            mm+=1
        S.append(res); es.append(e)
    mu=w@E; V=np.cov(E.T,aweights=w)+1e-4*np.eye(5); g=np.random.default_rng([5,ord(d),int(c*100),r]); T=[];et=[]
    for k in range(9):
        N=2**14 if k<5 else 2**16; X=g.normal(size=(N,5))/np.sqrt(g.chisquare(5,N)/5)[:,None]; E=np.clip(mu+X@np.linalg.cholesky(1.5*V).T,-50,50)
        l=LL(E,ly,lc,nC)-.5*(((E-m)/SD)**2).sum(1)+5*np.log1p((X**2).sum(1)/5); l[~np.isfinite(l)]=-1e300; e,res,w=cri.summ(E,l)
        if k<5: mu=w@E; V=np.cov(E.T,aweights=w)+1e-6*np.eye(5)
        else: T.append(res); et.append(e)
    S=np.array(S);T=np.array(T); return [ord(d),int(c*100),r,min(es),min(et),S[:,0].mean(),S[:,1].mean(),S[:,1].std(ddof=1),T[:,0].mean(),T[:,1].mean(),T[:,1].std(ddof=1)]
TR={'PGLB':(.06,.5,1.1,2.4,1.),'FPGLB':(.05,.55,.75,2.6,2.5)}
THS={m:dict(sigma=F.alpha_to_sigma(a,nu),delta=d,kappa=k,nu=nu,tau=t) for m,(a,d,k,nu,t) in TR.items()}
CP={m:F.quantile(.6,**THS[m])[0] for m in TR}; Q0={m:np.log(F.quantile(np.arange(1,100)/100,**THS[m])) for m in TR}
ARC=None
def ini():
    global ARC; ARC={(r['model'],r['n'],r['cens'],r['rep']):r for r in json.load(open(H+'/../simulation/small_results.json'))}
def wid(a):
    m,n,c,r=a; th=THS[m]; rng=np.random.default_rng([1 if m=='FPGLB' else 2,n,int(c*100),r]); x,cs=F.simulate(rng,n,**th,cens_point=CP[m] if c else None)
    ly=np.log(np.log(x[~cs])); nC=int(cs.sum()); lc=float(np.log(np.log(CP[m]))) if c else 0.; R=ARC[a]; p=4 if m=='PGLB' else 5
    e0=F.working(R['sigma'],min(max(R['delta'],1e-6),1-1e-6),R['kappa'],R['nu'],R['tau']); l0=fpm.L.ll(e0,ly,len(ly),lc,nC); M=ly.max(); prev=[e0]; o=[p,n,int(c*100),r,l0,float(R['strict'])]
    for B in (mlsim.B0,mlsim.B1):
        nu=1+np.exp(B[3,1])*.99; X=[np.array([M,np.log(q/(1-q)),-np.log(nu),B[3,1]-.01,0.]) for q in (.02,.1)]
        e,l,st,db,sc=mlsim.fit(ly,lc,nC,p,B,np.random.default_rng([7,p,n,int(c*100),r]),X+prev); prev.append(e.copy()); t=fpm.nat(e)
        o+=[l,st,db[3]<=1e-5 and e[3]<0,db[3]<=1e-5 and e[3]>0,t[0],t[1],np.abs(fpm.cdfY(Q0[m],*t)-np.arange(1,100)/100).max()]
    return o
if __name__=='__main__':
    with Pool(2) as p: np.save(H+'/arch_bay.npy',np.array(p.map(bay,[(d,c,r) for d in 'ABC' for c in(0.,.4) for r in range(200)],chunksize=4)))
    with Pool(2,initializer=ini) as p: np.save(H+'/arch_wid.npy',np.array(p.map(wid,[(m,n,c,r) for m in TR for n in(30,50,100) for c in(0.,.4) for r in range(500)],chunksize=20),float))
